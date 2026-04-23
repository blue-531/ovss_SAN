#!/usr/bin/env python3
"""Port of v11 D-DPO preference adaptation to SAN.

Mirrors `CAT-Seg/tools/few_shot_adapt_v11.py` but swaps the CAT-Seg
aggregator backbone for SAN's MaskFormer-style (CLIP + side-adapter +
rec_head). Core v11 ideas preserved:

  * 14 ViLD templates as the candidate source (no MC-dropout port — Exp 1
    SAN run is ViLD-only per research decision 2026-04-24).
  * Confusion-box + max-disagreement pair selection from K ref softmaxes.
  * Winner/loser by box-local IoU (GT-simulated oracle).
  * Region-masked Dense DPO loss.
  * Outside-box Lovász-Softmax preservation against the K-template
    ensemble pseudo-label.
  * Vision-path LoRA: injected on `clip_rec_head.resblocks[-4:]` Q/V.

Differences from CAT-Seg v11 (SAN-specific):

  * SAN outputs per-pixel per-class score via
    `einsum(softmax(mask_logits)[:-1], sigmoid(mask_preds))`. This is
    already in [0,1], so the log-prob formula drops the extra sigmoid
    that v11 applies.
  * Evaluation uses SAN's native ensemble (template mean) via
    `ov_classifier.get_classifier_by_vocabulary` — matches SAN paper.
  * K-forward shares a single CLIP image encode; only rec_head + classifier
    vary per template.
"""
import argparse
import json
import math
import os
import sys
import time
from typing import List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from detectron2.checkpoint import DetectionCheckpointer
from detectron2.config import get_cfg
from detectron2.data import DatasetCatalog, MetadataCatalog
from detectron2.data.detection_utils import read_image
from detectron2.modeling import build_model
import detectron2.data.transforms as T

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))   # SAN/
sys.path.insert(0, _HERE)                    # SAN/tools/

from san.config import add_san_config
from san.data.datasets.mess_registry import BY_NAME as MESS_REGISTRY, get as get_spec
from san.model.clip_utils import get_predefined_templates
import san  # registers datasets

from mhattn_lora import (
    inject_qv_lora,
    set_lora_enabled,
    count_lora_params,
)
from san_template_utils import (
    compute_per_template_classifiers,
    compute_ensemble_classifier,
)
from san_forward import san_forward_with_classifier, encode_image_features


# ─── Lovász-Softmax (v11 port) ───────────────────────────────────────────────
def _lovasz_grad(gt_sorted):
    p = gt_sorted.numel()
    gts = gt_sorted.sum()
    intersection = gts - gt_sorted.float().cumsum(0)
    union = gts + (1.0 - gt_sorted).float().cumsum(0)
    jaccard = 1.0 - intersection / union
    if p > 1:
        jaccard[1:p] = jaccard[1:p] - jaccard[0:p-1]
    return jaccard


def lovasz_softmax_flat(probs, labels, classes="present"):
    if probs.numel() == 0:
        return probs.sum() * 0.0
    C = probs.size(1)
    losses = []
    for c in range(C):
        fg = (labels == c).float()
        if classes == "present" and fg.sum().item() == 0:
            continue
        class_pred = probs[:, c]
        errors = (fg - class_pred).abs()
        errors_sorted, perm = torch.sort(errors, dim=0, descending=True)
        fg_sorted = fg[perm]
        grad = _lovasz_grad(fg_sorted)
        losses.append(torch.dot(errors_sorted, grad.detach()))
    if not losses:
        return probs.sum() * 0.0
    return torch.stack(losses).mean()


# ─── Confusion box (v11 port) ────────────────────────────────────────────────
def _entropy_confusion_mask(probs_stack, q=0.95):
    """probs_stack: [K, C, H, W]. Returns mask [H, W] bool + aux dict."""
    mean_p = probs_stack.mean(dim=0)                    # [C, H, W]
    H_total = -(mean_p * torch.log(mean_p + 1e-8)).sum(dim=0)
    thr = torch.quantile(H_total.flatten(), q).item()
    mask = H_total > thr
    aux = {"entropy_q": q, "entropy_thr": round(float(thr), 4),
           "mean_entropy": round(float(H_total.mean().item()), 4)}
    return mask, aux


def _largest_cc_bbox(mask, min_ratio=0.02, max_ratio=0.50, pad=2):
    from scipy.ndimage import label as cc_label
    H, W = mask.shape
    total = H * W
    n_masked = int(mask.sum().item())
    masked_ratio = n_masked / total
    info = {"masked_ratio": round(masked_ratio, 4), "status": "ok",
            "box_area_ratio": 0.0}
    if masked_ratio < min_ratio:
        info["status"] = f"sparse_{masked_ratio:.4f}"
        return None, info
    labeled, n_cc = cc_label(mask.cpu().numpy(), np.ones((3, 3), dtype=int))
    if n_cc == 0:
        info["status"] = "no_cc"
        return None, info
    sizes = np.bincount(labeled.ravel()); sizes[0] = 0
    largest_id = int(sizes.argmax())
    cc_mask = (labeled == largest_id)
    ys, xs = np.where(cc_mask)
    y0 = max(0, int(ys.min()) - pad)
    y1 = min(H, int(ys.max()) + 1 + pad)
    x0 = max(0, int(xs.min()) - pad)
    x1 = min(W, int(xs.max()) + 1 + pad)
    box_ratio = (y1 - y0) * (x1 - x0) / total
    info["box_area_ratio"] = round(box_ratio, 4)
    if box_ratio < min_ratio:
        info["status"] = f"box_small_{box_ratio:.4f}"
        return None, info
    if box_ratio > max_ratio:
        info["status"] = f"box_large_{box_ratio:.4f}"
        return None, info
    return (y0, x0, y1, x1), info


def find_confusion_box(probs_stack, min_ratio=0.02, max_ratio=0.50, pad=2, q=0.95):
    mask, aux = _entropy_confusion_mask(probs_stack, q=q)
    bbox, info = _largest_cc_bbox(mask, min_ratio, max_ratio, pad)
    info.update(aux)
    return bbox, info, mask


# ─── IoU helpers ─────────────────────────────────────────────────────────────
def compute_iou_per_class(pred, gt, num_classes, ignore_label=255):
    """Returns per-class IoU as [C] numpy array."""
    valid = gt != ignore_label
    pred_v = pred[valid]; gt_v = gt[valid]
    per_cls = np.zeros(num_classes)
    for c in range(num_classes):
        pc = pred_v == c; gc = gt_v == c
        inter = int((pc & gc).sum()); union = int((pc | gc).sum())
        per_cls[c] = inter / max(union, 1)
    return per_cls


def compute_iou_box_local(pred_fullres, gt, region_mask_lowres, num_classes,
                          coi_classes, ignore_label=255):
    """Box-local mIoU averaged over CoI classes PRESENT in the box GT."""
    h, w = gt.shape
    mask = F.interpolate(
        region_mask_lowres[None, None].float(), size=(h, w), mode="nearest"
    )[0, 0].bool().cpu().numpy()
    valid = (gt != ignore_label) & mask
    n_box = int(valid.sum())
    if n_box == 0:
        return 0.0, [], n_box
    pred_v = pred_fullres[valid]; gt_v = gt[valid]
    coi_set = set(int(c) for c in coi_classes)
    per_cls = np.zeros(num_classes); present = []
    for c in range(num_classes):
        gc = (gt_v == c)
        if not gc.any():
            continue
        pc = (pred_v == c)
        inter = int((pc & gc).sum()); union = int((pc | gc).sum())
        per_cls[c] = inter / max(union, 1)
        if c in coi_set:
            present.append(c)
    if not present:
        return 0.0, [], n_box
    return float(np.mean([per_cls[c] for c in present])), present, n_box


# ─── DPO loss (SAN-adapted) ──────────────────────────────────────────────────
def log_prob_dense_region_san(probs, mask):
    """SAN's sem_seg is already in [0,1] (softmax×sigmoid). No extra sigmoid.

    Args:
        probs: [C, H, W] per-pixel per-class score.
        mask: [H, W] bool box region.
    """
    max_probs, _ = probs.max(dim=0)
    return torch.log(max_probs.clamp_min(1e-8))[mask].mean()


def dense_dpo_loss_san(probs_w_theta, probs_l_theta, probs_w_ref, probs_l_ref,
                       beta, region_mask):
    """region_mask: [1, H, W] or [H, W] bool. probs_*: [C, H, W] (or [1,C,H,W])."""
    if region_mask.dim() == 3:
        region_mask = region_mask[0]
    def fn(p):
        if p.dim() == 4:
            p = p[0]
        return log_prob_dense_region_san(p, region_mask)
    ratio_w = fn(probs_w_theta) - fn(probs_w_ref)
    ratio_l = fn(probs_l_theta) - fn(probs_l_ref)
    return -F.logsigmoid(beta * (ratio_w - ratio_l))


# ─── Evaluation (SAN native — template ensemble, paper convention) ───────────
@torch.no_grad()
def evaluate_val(model, val_dicts, class_names, num_classes, aug,
                 ignore_label=255):
    """SAN's eval: let the native forward path use ov_classifier's ensemble
    over all 14 ViLD templates. Matches SAN paper.
    """
    total_inter = np.zeros(num_classes, dtype=np.int64)
    total_union = np.zeros(num_classes, dtype=np.int64)
    for d in val_dicts:
        image = read_image(d["file_name"], format="BGR")
        gt = np.array(Image.open(d["sem_seg_file_name"]))
        h, w = gt.shape
        # Resize short-edge to SAN's MIN_SIZE_TEST (default 640) so that very
        # large images (e.g. some FoodSeg103 frames >3000px) don't blow the
        # quadratic attention in rec_head.
        image = aug.get_transform(image).apply_image(image)
        image_t = torch.as_tensor(image.astype("float32").transpose(2, 0, 1))
        out = model([{"image": image_t, "height": h, "width": w,
                      "vocabulary": class_names}])
        pred = out[0]["sem_seg"].argmax(dim=0).cpu().numpy()

        valid = gt != ignore_label
        pred_v = pred[valid]; gt_v = gt[valid]
        for c in range(num_classes):
            pc = pred_v == c; gc = gt_v == c
            total_inter[c] += int((pc & gc).sum())
            total_union[c] += int((pc | gc).sum())
    per_cls = total_inter / np.maximum(total_union, 1)
    return float(per_cls.mean()) * 100, per_cls * 100


# ─── Config ──────────────────────────────────────────────────────────────────
def setup_cfg(args):
    cfg = get_cfg()
    add_san_config(cfg)
    cfg.merge_from_file(args.config)
    cfg.MODEL.WEIGHTS = args.weights
    cfg.freeze()
    return cfg


# ─── Main ────────────────────────────────────────────────────────────────────
def main():
    p = argparse.ArgumentParser()
    # Dataset
    p.add_argument("--dataset", required=True,
                   help="MESS dataset name (e.g. paxray_lungs).")
    p.add_argument("--val-dataset", default=None,
                   help="Override eval register name.")
    # Training budget
    p.add_argument("--n-shots", type=int, default=64)
    p.add_argument("--eval-interval", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    # Model
    p.add_argument("--config", default="configs/san_clip_vit_large_res4_coco.yaml")
    p.add_argument("--weights", default="checkpoints/san_vit_large_14.pth")
    # LoRA
    p.add_argument("--lora-rank", type=int, default=4)
    p.add_argument("--lora-alpha", type=float, default=1.0)
    p.add_argument("--lora-layers", type=int, default=4,
                   help="How many rec_head blocks (from the end) to wrap.")
    p.add_argument("--lora-lr", type=float, default=1e-3)
    # DPO
    p.add_argument("--beta", type=float, default=0.1)
    # Preservation (Lovász only — v11 L canonical)
    p.add_argument("--preserve-weight", type=float, default=0.1)
    p.add_argument("--preserve-target", default="loser",
                   choices=["winner", "loser"])
    p.add_argument("--preserve-confidence", type=float, default=0.8)
    # Confusion box
    p.add_argument("--conf-q", type=float, default=0.95)
    p.add_argument("--box-min-area", type=float, default=0.02)
    p.add_argument("--box-max-area", type=float, default=0.50)
    p.add_argument("--box-pad", type=int, default=4)
    p.add_argument("--winner-iou-threshold", type=float, default=0.0)
    # Output
    p.add_argument("--output-dir", required=True)
    args = p.parse_args()

    # Resolve defaults.
    spec = get_spec(args.dataset)
    if args.val_dataset is None:
        args.val_dataset = spec.eval_register_name
    train_dataset = spec.train_register_name

    os.makedirs(args.output_dir, exist_ok=True)
    torch.manual_seed(args.seed); np.random.seed(args.seed)

    # ── Model ──────────────────────────────────────────────────────────────
    cfg = setup_cfg(args)
    print(f"Building SAN ({cfg.MODEL.META_ARCHITECTURE})...")
    model = build_model(cfg); model.eval()
    DetectionCheckpointer(model).load(cfg.MODEL.WEIGHTS)
    for pp in model.parameters():
        pp.requires_grad = False

    # ── LoRA ───────────────────────────────────────────────────────────────
    lora_params, parametrizations = inject_qv_lora(
        model, rank=args.lora_rank, alpha=args.lora_alpha,
        block_indices=list(range(len(model.clip_rec_head.resblocks) - args.lora_layers,
                                  len(model.clip_rec_head.resblocks))),
    )
    n_lora = count_lora_params(parametrizations)
    print(f"LoRA: rank={args.lora_rank}, layers={args.lora_layers} "
          f"(on rec_head), params={n_lora}")

    # ── Per-template classifiers (K=14, v11 canonical) ────────────────────
    val_dicts = DatasetCatalog.get(args.val_dataset)
    val_meta = MetadataCatalog.get(args.val_dataset)
    class_names = list(val_meta.stuff_classes)
    num_classes = len(class_names)
    coi_classes = list(range(num_classes))  # v11 uniform-class convention

    train_dicts = DatasetCatalog.get(train_dataset)

    # Image resize to SAN's INPUT sizes (MIN_SIZE_TEST=640, MAX_SIZE_TEST=2560
    # for the released checkpoint). Prevents rec_head OOM on very-large images.
    aug = T.ResizeShortestEdge([cfg.INPUT.MIN_SIZE_TEST] * 2,
                               cfg.INPUT.MAX_SIZE_TEST)

    templates = get_predefined_templates("vild")
    K = len(templates)
    print(f"Dataset: {args.dataset}  (C={num_classes})")
    print(f"Train pool: {len(train_dicts)}, Val: {len(val_dicts)}")

    print(f"Precomputing per-template classifiers (K={K})...")
    per_template_classifier = compute_per_template_classifiers(
        model.ov_classifier, class_names, templates
    )  # [K, C+1, ndim]
    print(f"  per-template classifier shape: {list(per_template_classifier.shape)}")

    # ── Support sample selection ──────────────────────────────────────────
    support_rng = np.random.RandomState(args.seed)
    support_indices = support_rng.choice(
        len(train_dicts), size=min(args.n_shots, len(train_dicts)), replace=False
    )
    support_dicts = [train_dicts[i] for i in support_indices]
    n_shots_eff = len(support_dicts)
    print(f"Support: {n_shots_eff} shots (seed={args.seed})")

    # ── Optimizer ──────────────────────────────────────────────────────────
    optimizer = torch.optim.AdamW(
        [{"params": lora_params, "lr": args.lora_lr}],
        weight_decay=args.weight_decay,
    )

    # ── Baseline evaluation (SAN native, LoRA disabled) ────────────────────
    print("\nEvaluating baseline (LoRA disabled)...")
    set_lora_enabled(parametrizations, False)
    base_miou, base_per_cls = evaluate_val(model, val_dicts, class_names, num_classes, aug)
    set_lora_enabled(parametrizations, True)
    cls_str = " | ".join(f"{class_names[c]}={base_per_cls[c]:.1f}"
                         for c in range(min(num_classes, 6)))
    print(f"Baseline mIoU: {base_miou:.2f}  ({cls_str}{'...' if num_classes > 6 else ''})")

    results = [{"shot": 0, "val_miou": round(float(base_miou), 2),
                "per_class_iou": [round(float(x), 2) for x in base_per_cls],
                "loss": None}]

    # ── Training loop ──────────────────────────────────────────────────────
    print(f"\n{'='*70}\n  SAN-v11 D-DPO: {n_shots_eff} shots, "
          f"β={args.beta}, lr={args.lora_lr}\n{'='*70}")

    accum_count = 0
    pair_rng = np.random.RandomState(args.seed)
    template_indices = np.arange(K)

    for i, d in enumerate(support_dicts):
        t0 = time.time()
        image = read_image(d["file_name"], format="BGR")
        gt = np.array(Image.open(d["sem_seg_file_name"]))
        h_gt, w_gt = gt.shape
        # Resize image (keep gt at original res — SAN will internally interpolate preds).
        image = aug.get_transform(image).apply_image(image)
        image_t = torch.as_tensor(image.astype("float32").transpose(2, 0, 1))

        # 1) Encode image ONCE (no grad, LoRA enabled — LoRA on rec_head
        #    doesn't touch clip_visual_extractor).
        clip_feats, images = encode_image_features(model, image_t)
        H_pad, W_pad = images.tensor.shape[-2:]

        # 2) K-way REF forward: LoRA disabled, per-template classifier.
        set_lora_enabled(parametrizations, False)
        all_probs_fullres = {}          # [K] dict of [C, H_gt, W_gt]
        all_preds_fullres = {}          # [K] dict of [H_gt, W_gt] argmax
        all_probs_lowres = {}           # for confusion box (at H_pad, W_pad)
        all_ious = {}                   # full-image IoU per template

        with torch.no_grad():
            for k in range(K):
                classifier_k = per_template_classifier[k].to(model.device)
                out = san_forward_with_classifier(
                    model, image_t, classifier_k,
                    orig_height=h_gt, orig_width=w_gt,
                    cached_clip_features=clip_feats, cached_images=images,
                    with_grad=False,
                )
                probs_fullres = out["sem_seg"]  # [C, h_gt, w_gt]
                pred = probs_fullres.argmax(dim=0).cpu().numpy()
                per_cls = compute_iou_per_class(pred, gt, num_classes)
                all_ious[k] = float(per_cls[list(coi_classes)].mean())
                all_probs_fullres[k] = probs_fullres
                all_preds_fullres[k] = pred
                # Low-res version for confusion box.
                # Downsample per-pixel probs to pad resolution.
                all_probs_lowres[k] = F.interpolate(
                    probs_fullres[None], size=(H_pad, W_pad),
                    mode="bilinear", align_corners=False,
                )[0]  # [C, H_pad, W_pad]

        # 3) Confusion box (at low-res = model-input resolution).
        probs_stack = torch.stack([all_probs_lowres[k] for k in template_indices], dim=0)
        # probs_stack: [K, C, H_pad, W_pad]
        bbox, info, _mask_lowres = find_confusion_box(
            probs_stack, min_ratio=args.box_min_area, max_ratio=args.box_max_area,
            pad=args.box_pad, q=args.conf_q,
        )

        skipped = False; skip_reason = None
        winner_k = loser_k = shown_a = shown_b = None
        winner_iou_val = loser_iou_val = None
        loss_val = None; loss_preserve_val = 0.0; preserve_n_pix = 0
        box_area_ratio = info.get("box_area_ratio", 0.0)

        if bbox is None:
            skipped = True; skip_reason = info["status"]
        else:
            y0, x0, y1, x1 = bbox
            # region_mask at low-res (for training), and at full-res (for ranking).
            region_mask_lowres = torch.zeros(H_pad, W_pad, dtype=torch.bool,
                                              device=model.device)
            region_mask_lowres[y0:y1, x0:x1] = True

            # Precompute box-local IoU per template (ranking space).
            ious_box = {}
            for k in template_indices:
                iou, _, _ = compute_iou_box_local(
                    all_preds_fullres[k], gt, region_mask_lowres,
                    num_classes, coi_classes,
                )
                ious_box[int(k)] = iou

            # Pair selection: argmax disagreement pixels within the box.
            preds_lowres = {k: all_probs_lowres[k].argmax(dim=0) for k in template_indices}
            best_pair, best_d = None, -1
            for a in range(K):
                for b in range(a + 1, K):
                    d_in = int(((preds_lowres[a] != preds_lowres[b]) & region_mask_lowres).sum().item())
                    if d_in > best_d:
                        best_d, best_pair = d_in, (int(a), int(b))
            shown_a, shown_b = best_pair

            if ious_box[shown_a] >= ious_box[shown_b]:
                winner_k, loser_k = shown_a, shown_b
            else:
                winner_k, loser_k = shown_b, shown_a
            winner_iou_val = ious_box[winner_k]
            loser_iou_val = ious_box[loser_k]

            if winner_iou_val == loser_iou_val:
                skipped = True; skip_reason = "tie_iou"
            elif (args.winner_iou_threshold > 0
                  and winner_iou_val < args.winner_iou_threshold):
                skipped = True; skip_reason = "weak_winner"

        if not skipped:
            # 4) Ref forwards (winner/loser) — LoRA disabled.
            set_lora_enabled(parametrizations, False)
            with torch.no_grad():
                ref_w = san_forward_with_classifier(
                    model, image_t,
                    per_template_classifier[winner_k].to(model.device),
                    orig_height=H_pad, orig_width=W_pad,
                    cached_clip_features=clip_feats, cached_images=images,
                    with_grad=False,
                )["sem_seg"]   # [C, H_pad, W_pad]
                ref_l = san_forward_with_classifier(
                    model, image_t,
                    per_template_classifier[loser_k].to(model.device),
                    orig_height=H_pad, orig_width=W_pad,
                    cached_clip_features=clip_feats, cached_images=images,
                    with_grad=False,
                )["sem_seg"]

            # 5) Theta forwards (winner/loser) — LoRA enabled, with grad.
            set_lora_enabled(parametrizations, True)
            theta_w = san_forward_with_classifier(
                model, image_t,
                per_template_classifier[winner_k].to(model.device),
                orig_height=H_pad, orig_width=W_pad,
                cached_clip_features=clip_feats, cached_images=images,
                with_grad=True,
            )["sem_seg"]
            theta_l = san_forward_with_classifier(
                model, image_t,
                per_template_classifier[loser_k].to(model.device),
                orig_height=H_pad, orig_width=W_pad,
                cached_clip_features=clip_feats, cached_images=images,
                with_grad=True,
            )["sem_seg"]

            # 6) DPO loss (region-masked).
            loss_dpo = dense_dpo_loss_san(
                theta_w, theta_l, ref_w, ref_l,
                beta=args.beta, region_mask=region_mask_lowres,
            )
            loss = loss_dpo

            # 7) Preservation: Lovász-Softmax on outside-box high-conf region.
            if args.preserve_weight > 0:
                # Teacher: ensemble (mean over K ref probs at lowres).
                p_ref_mean = torch.stack(
                    [all_probs_lowres[k] for k in template_indices], dim=0
                ).mean(dim=0)                            # [C, H_pad, W_pad]
                max_prob, pseudo_label = p_ref_mean.max(dim=0)
                conf_mask = max_prob > args.preserve_confidence
                outside_mask = (~region_mask_lowres) & conf_mask
                preserve_n_pix = int(outside_mask.sum().item())
                if preserve_n_pix > 0:
                    student = theta_w if args.preserve_target == "winner" else theta_l
                    # student: [C, H_pad, W_pad]
                    student_flat = student.permute(1, 2, 0).reshape(-1, num_classes)
                    target_flat = pseudo_label.reshape(-1)
                    mask_flat = outside_mask.reshape(-1)
                    student_sel = student_flat[mask_flat]
                    target_sel = target_flat[mask_flat]
                    # SAN's sem_seg already in [0,1]; skip softmax.
                    loss_preserve = lovasz_softmax_flat(
                        student_sel, target_sel, classes="present"
                    )
                    loss_preserve_val = float(loss_preserve.item())
                    loss = loss + args.preserve_weight * loss_preserve

            loss_val = float(loss.item())
            (loss / args.batch_size).backward()
            accum_count += 1

            is_last = (i + 1 == n_shots_eff)
            if accum_count >= args.batch_size or is_last:
                optimizer.step()
                optimizer.zero_grad()
                accum_count = 0

        # 8) Eval — shot-indexed cadence (fires on final shot regardless).
        is_final = (i + 1 == n_shots_eff)
        should_eval = is_final or (args.eval_interval > 0
                                   and (i + 1) % args.eval_interval == 0)
        if should_eval:
            # LoRA must be on for θ evaluation.
            set_lora_enabled(parametrizations, True)
            val_miou, per_cls = evaluate_val(
                model, val_dicts, class_names, num_classes, aug
            )
            cls_str = " | ".join(
                f"{class_names[c]}={per_cls[c]:.1f}" for c in range(min(num_classes, 4))
            )
        else:
            val_miou = results[-1]["val_miou"]
            per_cls = np.array(results[-1]["per_class_iou"])
            cls_str = "(eval skipped)"

        dt = time.time() - t0
        if skipped:
            detail = skip_reason
            if winner_iou_val is not None:
                detail += f" w={winner_k}({winner_iou_val:.3f}) l={loser_k}({loser_iou_val:.3f})"
            print(f"Shot {i+1}/{n_shots_eff}: SKIP[{detail}]  "
                  f"mIoU={val_miou:.2f}  ({dt:.0f}s)")
        else:
            box_str = f"  box={box_area_ratio:.3f}" if box_area_ratio else ""
            print(f"Shot {i+1}/{n_shots_eff}: loss={loss_val:.4f}  "
                  f"w={winner_k}({winner_iou_val:.3f}) "
                  f"l={loser_k}({loser_iou_val:.3f})  "
                  f"mIoU={val_miou:.2f}{box_str}  {cls_str}  ({dt:.0f}s)")

        entry = {
            "shot": i + 1,
            "val_miou": round(float(val_miou), 2),
            "per_class_iou": [round(float(x), 2) for x in per_cls],
            "loss": round(float(loss_val), 4) if loss_val is not None else None,
        }
        if skipped:
            entry["skipped"] = True
            entry["skip_reason"] = skip_reason
        if winner_k is not None:
            entry["winner_k"] = int(winner_k); entry["loser_k"] = int(loser_k)
            entry["shown_pair"] = [int(shown_a), int(shown_b)]
            entry["winner_iou"] = round(float(winner_iou_val), 4)
            entry["loser_iou"] = round(float(loser_iou_val), 4)
        entry["box_area_ratio"] = round(box_area_ratio, 4) if box_area_ratio else 0.0
        if args.preserve_weight > 0:
            entry["loss_preserve"] = round(float(loss_preserve_val), 4)
            entry["preserve_n_pix"] = int(preserve_n_pix)
        results.append(entry)

        del clip_feats, images
        if not skipped:
            del theta_w, theta_l, ref_w, ref_l
        torch.cuda.empty_cache()

    # ── Save ────────────────────────────────────────────────────────────────
    peak = max(results, key=lambda x: x["val_miou"])
    final = results[-1]["val_miou"]
    lora_norm = sum(p.detach().norm().item() ** 2 for p in lora_params) ** 0.5

    out = {
        "args": vars(args),
        "lora_params": n_lora,
        "lora_norm": round(lora_norm, 6),
        "baseline_miou": round(base_miou, 4),
        "results": results,
    }
    tag = (f"san_v11_shots{n_shots_eff}_q{args.conf_q:g}_lr{args.lora_lr:g}"
           f"_lora-r{args.lora_rank}L{args.lora_layers}_seed{args.seed}"
           f"_pres-{args.preserve_target}-w{args.preserve_weight:g}-tau{args.preserve_confidence:g}")
    out_path = os.path.join(args.output_dir, f"{tag}.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)

    # Also save LoRA state.
    lora_state = {f"param_{i}": p.detach().cpu() for i, p in enumerate(lora_params)}
    torch.save(lora_state, os.path.join(args.output_dir, f"lora_{tag}.pt"))

    print(f"\n{'='*70}")
    print(f"  Baseline: {base_miou:.2f} → Peak: {peak['val_miou']:.2f}@shot{peak['shot']} "
          f"→ Final: {final:.2f} (Δ={final - base_miou:+.2f})")
    print(f"  Results: {out_path}")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
