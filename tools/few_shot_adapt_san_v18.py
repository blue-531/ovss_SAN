#!/usr/bin/env python3
"""Port of v18 D-DPO preference adaptation to SAN.

Extends `few_shot_adapt_san_v11.py` with the two v18 contributions from
CAT-Seg:

  * **Orthogonal text residual** (v18 signature). A shared (A, B, α)
    low-rank adapter applied to CLIP text classifier rows. The output is
    the component of `E @ A @ B` orthogonal to the class direction `E_c`,
    scaled by a tiny learnable α — i.e. δ is a correction, not a
    replacement.
  * **Class-weighted DPO reward** (v13 → v18 canonical). The region-
    masked log-prob is averaged within groups of the ensemble pseudo-
    label, with per-class weight `w_c = |B_c|^(1-γ)`. γ=0 recovers v11
    pixel-uniform; γ=1 is class-balanced.

SAN-specific notes:

  * The adapter operates on `per_template_classifier[k]` (shape
    `[C+1, ndim]`, rows L2-normalized). Output is also `[C+1, ndim]` and
    L2-normalized, so it plugs directly into `san_forward_with_classifier`.
  * Because SAN's `sem_seg` output is already in `[0, 1]` (softmax ×
    sigmoid), `log p` is computed directly — no extra sigmoid like
    CAT-Seg v18.
  * Forward policy mirrors SAN v11: K-way and DPO-ref paths run with
    LoRA off AND adapter off (reference state). Only the θ forward uses
    LoRA on + adapter on. Adapter is zero-initialized (B=0), so shot 0
    θ-forward equals ref-forward bit-exactly.
  * Eval: if adapter is off (`--text-lora-rank 0`), use SAN's native
    `model([...])` path (matches SAN paper ensemble eval). If adapter is
    on, switch to `san_forward_with_classifier` with
    `adapter(mean_k(per_template_classifier))` so the adapter is
    applied at eval too.

Canonical v18-SAN run (first pilot):
    conda run -n san python tools/few_shot_adapt_san_v18.py \\
        --dataset paxray_lungs --n-shots 64 --seed 42 \\
        --lora-rank 4 --lora-layers 4 --lora-lr 1e-3 \\
        --preserve-weight 0.1 --preserve-target loser --preserve-confidence 0.8 \\
        --preserve-loss lovasz \\
        --reward-mode class_weighted --reward-gamma 1.0 \\
        --text-lora-rank 4 --text-lora-lr 1e-3 \\
        --output-dir output/my_v18_san
"""
import argparse
import json
import math
import os
import sys
import time
from typing import List, Optional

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
from san_template_utils import compute_per_template_classifiers
from san_forward import san_forward_with_classifier, encode_image_features


# ─── OrthoTextAdapter (v18 signature, ported from CAT-Seg) ───────────────────

class OrthoTextAdapter(nn.Module):
    """Shared low-rank orthogonal residual on CLIP text classifier rows.

    For E ∈ R^{C,D}:
        raw   = (E @ A) @ B                        # A:[D,r], B:[r,D]
        E_hat = E / ||E||
        ortho = raw - <raw, E_hat> · E_hat
        E'    = normalize(E + α · ortho)

    Init: A ~ Kaiming, B = 0, α = alpha_init. With B=0 → raw=0 → ortho=0 →
    E' = normalize(E). I.e. bit-exact identity at step 0.

    Shared across all C rows AND all K templates — same (A, B, α) is
    applied wherever. Works on any `[..., D]` input.
    """

    def __init__(self, D: int, rank: int, alpha_init: float = 0.01):
        super().__init__()
        self.rank = rank
        self.A = nn.Parameter(torch.empty(D, rank))
        self.B = nn.Parameter(torch.zeros(rank, D))
        self.alpha = nn.Parameter(torch.tensor(float(alpha_init)))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def raw_residual(self, E: torch.Tensor) -> torch.Tensor:
        return (E @ self.A) @ self.B

    def forward(self, E: torch.Tensor, return_diag: bool = False):
        raw = self.raw_residual(E)
        E_hat = F.normalize(E, dim=-1)
        parallel = (raw * E_hat).sum(-1, keepdim=True) * E_hat
        ortho = raw - parallel
        E_out_raw = E + self.alpha * ortho
        E_out = F.normalize(E_out_raw, dim=-1)
        if return_diag:
            with torch.no_grad():
                raw_norm = float(raw.norm(dim=-1).mean().item())
                ortho_norm = float((self.alpha * ortho).norm(dim=-1).mean().item())
                cos_drift = float(
                    (E_hat * F.normalize(E_out_raw, dim=-1)).sum(-1).mean().item())
                diag = {"raw_norm": raw_norm, "ortho_norm": ortho_norm,
                        "cos_drift": cos_drift, "alpha": float(self.alpha.item())}
            return E_out, diag
        return E_out


def apply_text_adapter(classifier: torch.Tensor,
                       adapter: Optional[OrthoTextAdapter],
                       return_diag: bool = False):
    """Apply adapter if present, else return classifier unchanged.

    `classifier` is already L2-normalized (produced by
    `compute_per_template_classifiers`). Adapter output is also
    L2-normalized. If `adapter is None` we pass through — already normalized.
    """
    if adapter is None:
        if return_diag:
            return classifier, None
        return classifier
    return adapter(classifier, return_diag=return_diag)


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
    mean_p = probs_stack.mean(dim=0)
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


# ─── DPO loss (SAN-adapted, v13 class-weighted reward) ───────────────────────

def _logp_probs_san(probs):
    """probs: [C, H, W] (SAN's sem_seg, already in [0,1]).
    Returns [H, W] = log max_c probs. No extra sigmoid (CAT-Seg v18 path
    sigmoids logits; SAN's sem_seg is already probability-like)."""
    max_probs, _ = probs.max(dim=0)
    return torch.log(max_probs.clamp_min(1e-8))


def log_prob_dense_region_san(probs, mask, pseudo_label=None, gamma=0.0,
                              conf_mask=None):
    """Region-masked reward, optionally class-weighted by pseudo-label.

    probs:        [C, H, W]  SAN sem_seg (already in [0,1]).
    mask:         [H, W] bool (or [1,H,W]) — confusion-box region.
    pseudo_label: [H, W] int — ref ensemble argmax. None → v11 pixel mean.
    gamma:        0 = pixel-uniform (v11); 1 = class-balanced;
                  0.5 = inverse-sqrt. w_c = |B_c|^(1-γ).
    conf_mask:    [H, W] bool — pixels where pseudo-label is trusted.
                  Untrusted pixels fall back to uniform (v11) bucket.
    """
    if mask.dim() == 3:
        mask = mask[0]
    log_p = _logp_probs_san(probs)  # [H, W]

    if pseudo_label is None or gamma == 0.0:
        return log_p[mask].mean()

    if conf_mask is None:
        trust = mask
        untrust = None
    else:
        trust = mask & conf_mask
        untrust = mask & (~conf_mask)

    n_trust = int(trust.sum().item())
    if n_trust == 0:
        return log_p[mask].mean()

    lp_t = log_p[trust]
    y_t = pseudo_label[trust]

    classes = torch.unique(y_t)
    parts, weights = [], []
    for c in classes:
        sel = (y_t == c)
        n_c = int(sel.sum().item())
        if n_c == 0:
            continue
        w = float(n_c) ** (1.0 - gamma)
        parts.append(lp_t[sel].mean() * w)
        weights.append(w)
    r_trust = torch.stack(parts).sum() / sum(weights)

    if untrust is None:
        return r_trust
    n_untrust = int(untrust.sum().item())
    if n_untrust == 0:
        return r_trust
    r_untrust = log_p[untrust].mean()
    return (n_trust * r_trust + n_untrust * r_untrust) / (n_trust + n_untrust)


def dense_dpo_loss_san(probs_w_theta, probs_l_theta, probs_w_ref, probs_l_ref,
                       beta, region_mask, pseudo_label=None, gamma=0.0,
                       conf_mask=None):
    def fn(p):
        if p.dim() == 4:
            p = p[0]
        return log_prob_dense_region_san(p, region_mask, pseudo_label,
                                         gamma, conf_mask)
    ratio_w = fn(probs_w_theta) - fn(probs_w_ref)
    ratio_l = fn(probs_l_theta) - fn(probs_l_ref)
    return -F.logsigmoid(beta * (ratio_w - ratio_l))


def decompose_reward_per_class(probs, mask, pseudo_label, gamma=0.0,
                               conf_mask=None):
    """Diagnostic only (no grad). {c: {n_pix, logp_mean, weight}}."""
    with torch.no_grad():
        if mask.dim() == 3:
            mask = mask[0]
        log_p = _logp_probs_san(probs)
        trust = mask if conf_mask is None else (mask & conf_mask)
        if int(trust.sum().item()) == 0:
            return {}
        lp = log_p[trust]
        y = pseudo_label[trust]
        out = {}
        for c in torch.unique(y).tolist():
            sel = (y == c)
            n_c = int(sel.sum().item())
            if n_c == 0:
                continue
            w = float(n_c) ** (1.0 - gamma)
            out[int(c)] = {
                "n_pix": n_c,
                "logp_mean": round(float(lp[sel].mean().item()), 4),
                "weight": round(w, 4),
            }
        return out


# ─── Evaluation ──────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate_val_native(model, val_dicts, class_names, num_classes, aug,
                        ignore_label=255):
    """Native SAN eval via `model([...])`. Used when adapter is disabled
    (matches SAN paper convention — template-mean ensemble)."""
    total_inter = np.zeros(num_classes, dtype=np.int64)
    total_union = np.zeros(num_classes, dtype=np.int64)
    for d in val_dicts:
        image = read_image(d["file_name"], format="BGR")
        gt = np.array(Image.open(d["sem_seg_file_name"]))
        h, w = gt.shape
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


@torch.no_grad()
def evaluate_val_with_adapter(model, val_dicts, num_classes, aug,
                              per_template_classifier, text_adapter,
                              ignore_label=255):
    """Eval with adapter: compute `mean_k(per_template_classifier)`, pass
    through adapter, forward via `san_forward_with_classifier`.

    This matches SAN's native ensemble intent (template-mean classifier)
    while threading the adapter through. At shot 0 (B=0), the result is
    numerically identical to `F.normalize(mean_k(per_template_classifier))`.
    """
    # Ensemble = mean across K templates, then L2-normalize (matches what
    # SAN's `get_classifier_by_vocabulary` does internally).
    ensemble = per_template_classifier.mean(dim=0)                # [C+1, D]
    ensemble = F.normalize(ensemble, p=2, dim=-1)
    ensemble_adapted = apply_text_adapter(ensemble, text_adapter) # [C+1, D]
    ensemble_adapted = ensemble_adapted.to(model.device)

    total_inter = np.zeros(num_classes, dtype=np.int64)
    total_union = np.zeros(num_classes, dtype=np.int64)
    for d in val_dicts:
        image = read_image(d["file_name"], format="BGR")
        gt = np.array(Image.open(d["sem_seg_file_name"]))
        h, w = gt.shape
        image = aug.get_transform(image).apply_image(image)
        image_t = torch.as_tensor(image.astype("float32").transpose(2, 0, 1))
        out = san_forward_with_classifier(
            model, image_t, ensemble_adapted,
            orig_height=h, orig_width=w, with_grad=False,
        )
        pred = out["sem_seg"].argmax(dim=0).cpu().numpy()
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
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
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
    # Vision LoRA
    p.add_argument("--lora-rank", type=int, default=4)
    p.add_argument("--lora-alpha", type=float, default=1.0)
    p.add_argument("--lora-layers", type=int, default=4,
                   help="How many rec_head blocks (from the end) to wrap.")
    p.add_argument("--lora-lr", type=float, default=1e-3)
    # DPO
    p.add_argument("--beta", type=float, default=0.1)
    # Preservation
    p.add_argument("--preserve-weight", type=float, default=0.1)
    p.add_argument("--preserve-target", default="loser",
                   choices=["winner", "loser"])
    p.add_argument("--preserve-confidence", type=float, default=0.8)
    p.add_argument("--preserve-loss", default="lovasz",
                   choices=["ce", "lovasz", "hybrid"],
                   help="Preservation loss type. "
                        "'ce' = cross-entropy (on SAN probs, treated as "
                        "probabilities — uses nll_loss semantics via -log). "
                        "'lovasz' = Lovász-Softmax (v11 canonical). "
                        "'hybrid' = 0.5·CE + 0.5·Lovász.")
    # Confusion box
    p.add_argument("--conf-q", type=float, default=0.95)
    p.add_argument("--box-min-area", type=float, default=0.02)
    p.add_argument("--box-max-area", type=float, default=0.50)
    p.add_argument("--box-pad", type=int, default=4)
    p.add_argument("--winner-iou-threshold", type=float, default=0.0)
    # v13: class-weighted DPO reward
    p.add_argument("--reward-mode", default="uniform",
                   choices=["uniform", "class_weighted"])
    p.add_argument("--reward-gamma", type=float, default=0.0,
                   help="0 = pixel-uniform (v11). 0.5 = inv-sqrt. 1 = balanced.")
    p.add_argument("--reward-conf", type=float, default=0.0,
                   help="Confidence gating τ for class grouping. 0 disables.")
    # v18+: pseudo-label source (ensemble canonical)
    p.add_argument("--pseudo-source", default="ensemble",
                   choices=["ensemble", "winner", "loser"])
    # v18: orthogonal text residual adapter
    p.add_argument("--text-lora-rank", type=int, default=0,
                   help="Rank r of orthogonal residual adapter on classifier "
                        "rows. 0 = disabled (v11 bit-exact). Typical: 4, 8.")
    p.add_argument("--text-lora-lr", type=float, default=None,
                   help="Separate lr for A,B,α. Default = --lora-lr.")
    p.add_argument("--text-lora-alpha-init", type=float, default=0.01)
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

    # ── Vision LoRA ────────────────────────────────────────────────────────
    lora_params, parametrizations = inject_qv_lora(
        model, rank=args.lora_rank, alpha=args.lora_alpha,
        block_indices=list(range(len(model.clip_rec_head.resblocks) - args.lora_layers,
                                  len(model.clip_rec_head.resblocks))),
    )
    n_lora = count_lora_params(parametrizations)
    print(f"Vision LoRA: rank={args.lora_rank}, layers={args.lora_layers} "
          f"(on rec_head), params={n_lora}")

    # ── Per-template classifiers (K=14, v11 canonical) ────────────────────
    val_dicts = DatasetCatalog.get(args.val_dataset)
    val_meta = MetadataCatalog.get(args.val_dataset)
    class_names = list(val_meta.stuff_classes)
    num_classes = len(class_names)
    coi_classes = list(range(num_classes))

    train_dicts = DatasetCatalog.get(train_dataset)

    aug = T.ResizeShortestEdge([cfg.INPUT.MIN_SIZE_TEST] * 2,
                               cfg.INPUT.MAX_SIZE_TEST)

    templates = get_predefined_templates("vild")
    K = len(templates)
    print(f"Dataset: {args.dataset}  (C={num_classes})")
    print(f"Train pool: {len(train_dicts)}, Val: {len(val_dicts)}")

    print(f"Precomputing per-template classifiers (K={K})...")
    per_template_classifier = compute_per_template_classifiers(
        model.ov_classifier, class_names, templates
    )  # [K, C+1, ndim], on ov_classifier's device
    per_template_classifier = per_template_classifier.to(model.device)
    D_cls = per_template_classifier.shape[-1]
    print(f"  per-template classifier shape: {list(per_template_classifier.shape)}")

    # ── Text orthogonal residual adapter (v18) ──────────────────────────────
    use_text_adapter = args.text_lora_rank > 0
    text_adapter = None
    text_adapter_params = []
    if use_text_adapter:
        text_adapter = OrthoTextAdapter(
            D=D_cls, rank=args.text_lora_rank,
            alpha_init=args.text_lora_alpha_init,
        ).to(model.device)
        text_adapter_params = list(text_adapter.parameters())
        n_ta = sum(pp.numel() for pp in text_adapter_params)
        print(f"Text OrthoAdapter: rank={args.text_lora_rank}, "
              f"α_init={args.text_lora_alpha_init}, params={n_ta}")

    # ── Support selection ──────────────────────────────────────────────────
    support_rng = np.random.RandomState(args.seed)
    support_indices = support_rng.choice(
        len(train_dicts), size=min(args.n_shots, len(train_dicts)), replace=False
    )
    support_dicts = [train_dicts[i] for i in support_indices]
    n_shots_eff = len(support_dicts)
    print(f"Support: {n_shots_eff} shots (seed={args.seed})")

    # ── Optimizer ──────────────────────────────────────────────────────────
    opt_groups = [{"params": lora_params, "lr": args.lora_lr}]
    if text_adapter_params:
        tlr = args.text_lora_lr if args.text_lora_lr is not None else args.lora_lr
        opt_groups.append({"params": text_adapter_params, "lr": tlr})
    optimizer = torch.optim.AdamW(opt_groups, weight_decay=args.weight_decay)

    mode_parts = [f"VisionLoRA-r{args.lora_rank}L{args.lora_layers}({n_lora}p)"]
    if use_text_adapter:
        mode_parts.append(f"OrthoText-r{args.text_lora_rank}"
                          f"({sum(p.numel() for p in text_adapter_params)}p)")
    mode_str = " + ".join(mode_parts)

    # ── Baseline evaluation ────────────────────────────────────────────────
    print(f"\nMode: {mode_str}")
    print("Evaluating baseline (LoRA off, adapter off)...")
    set_lora_enabled(parametrizations, False)
    # At shot 0 B=0 so adapter=None and adapter=text_adapter produce same result;
    # we explicitly pass None here to anchor against the unmodified ref model.
    if use_text_adapter:
        base_miou, base_per_cls = evaluate_val_with_adapter(
            model, val_dicts, num_classes, aug,
            per_template_classifier, text_adapter=None,
        )
    else:
        base_miou, base_per_cls = evaluate_val_native(
            model, val_dicts, class_names, num_classes, aug)
    set_lora_enabled(parametrizations, True)
    cls_str = " | ".join(f"{class_names[c]}={base_per_cls[c]:.1f}"
                         for c in range(min(num_classes, 6)))
    print(f"Baseline mIoU: {base_miou:.2f}  ({cls_str}"
          f"{'...' if num_classes > 6 else ''})")

    results = [{"shot": 0, "val_miou": round(float(base_miou), 2),
                "per_class_iou": [round(float(x), 2) for x in base_per_cls],
                "loss": None}]

    # ── Training loop ──────────────────────────────────────────────────────
    print(f"\n{'='*70}\n  SAN-v18 D-DPO: {n_shots_eff} shots, "
          f"β={args.beta}, lora_lr={args.lora_lr}, "
          f"text_lora_rank={args.text_lora_rank}\n"
          f"  Mode: {mode_str}\n{'='*70}")

    accum_count = 0
    template_indices = np.arange(K)

    for i, d in enumerate(support_dicts):
        t0 = time.time()
        image = read_image(d["file_name"], format="BGR")
        gt = np.array(Image.open(d["sem_seg_file_name"]))
        h_gt, w_gt = gt.shape
        image = aug.get_transform(image).apply_image(image)
        image_t = torch.as_tensor(image.astype("float32").transpose(2, 0, 1))

        # 1) Encode image once (no grad, LoRA is on rec_head only).
        clip_feats, images = encode_image_features(model, image_t)
        H_pad, W_pad = images.tensor.shape[-2:]

        # 2) K-way REF forward: LoRA OFF, adapter OFF (ref state).
        set_lora_enabled(parametrizations, False)
        all_probs_fullres = {}
        all_preds_fullres = {}
        all_probs_lowres = {}
        all_ious = {}
        with torch.no_grad():
            for k in range(K):
                classifier_k = per_template_classifier[k]  # [C+1, D]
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
                all_probs_lowres[k] = F.interpolate(
                    probs_fullres[None], size=(H_pad, W_pad),
                    mode="bilinear", align_corners=False,
                )[0]

        # 3) Confusion box at low-res.
        probs_stack = torch.stack([all_probs_lowres[k] for k in template_indices], dim=0)
        bbox, info, _ = find_confusion_box(
            probs_stack, min_ratio=args.box_min_area, max_ratio=args.box_max_area,
            pad=args.box_pad, q=args.conf_q,
        )

        skipped = False; skip_reason = None
        winner_k = loser_k = shown_a = shown_b = None
        winner_iou_val = loser_iou_val = None
        winner_present_classes = None
        loss_val = None; loss_preserve_val = 0.0; preserve_n_pix = 0
        per_class_reward_dump = None
        pseudo_acc_in_box = None
        text_diag = None
        box_area_ratio = info.get("box_area_ratio", 0.0)

        if bbox is None:
            skipped = True; skip_reason = info["status"]
        else:
            y0, x0, y1, x1 = bbox
            region_mask_lowres = torch.zeros(H_pad, W_pad, dtype=torch.bool,
                                             device=model.device)
            region_mask_lowres[y0:y1, x0:x1] = True

            # Box-local IoU per template (ranking space).
            ious_box = {}
            ious_present = {}
            for k in template_indices:
                iou, present, _ = compute_iou_box_local(
                    all_preds_fullres[k], gt, region_mask_lowres,
                    num_classes, coi_classes,
                )
                ious_box[int(k)] = iou
                ious_present[int(k)] = present

            # Pair selection: max disagreement pixels within box.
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
            winner_present_classes = [int(c) for c in ious_present.get(winner_k, [])]

            if winner_iou_val == loser_iou_val:
                skipped = True; skip_reason = "tie_iou"
            elif (args.winner_iou_threshold > 0
                  and winner_iou_val < args.winner_iou_threshold):
                skipped = True; skip_reason = "weak_winner"

        if not skipped:
            # 4) Ref forwards (winner/loser) — LoRA OFF, adapter OFF.
            set_lora_enabled(parametrizations, False)
            with torch.no_grad():
                ref_w = san_forward_with_classifier(
                    model, image_t, per_template_classifier[winner_k],
                    orig_height=H_pad, orig_width=W_pad,
                    cached_clip_features=clip_feats, cached_images=images,
                    with_grad=False,
                )["sem_seg"]
                ref_l = san_forward_with_classifier(
                    model, image_t, per_template_classifier[loser_k],
                    orig_height=H_pad, orig_width=W_pad,
                    cached_clip_features=clip_feats, cached_images=images,
                    with_grad=False,
                )["sem_seg"]

            # 5) Theta forwards — LoRA ON, adapter ON, with grad.
            set_lora_enabled(parametrizations, True)
            if use_text_adapter:
                cls_w_adapted, text_diag = text_adapter(
                    per_template_classifier[winner_k], return_diag=True)
                cls_l_adapted = text_adapter(per_template_classifier[loser_k])
            else:
                cls_w_adapted = per_template_classifier[winner_k]
                cls_l_adapted = per_template_classifier[loser_k]

            theta_w = san_forward_with_classifier(
                model, image_t, cls_w_adapted,
                orig_height=H_pad, orig_width=W_pad,
                cached_clip_features=clip_feats, cached_images=images,
                with_grad=True,
            )["sem_seg"]
            theta_l = san_forward_with_classifier(
                model, image_t, cls_l_adapted,
                orig_height=H_pad, orig_width=W_pad,
                cached_clip_features=clip_feats, cached_images=images,
                with_grad=True,
            )["sem_seg"]

            # 6) Pseudo-label / max_prob (shared by reward + preserve).
            need_pseudo = (args.reward_mode == "class_weighted"
                           or args.preserve_weight > 0)
            p_ref_mean = max_prob = pseudo_label = None
            if need_pseudo:
                if args.pseudo_source == "winner":
                    p_ref_mean = all_probs_lowres[winner_k]
                elif args.pseudo_source == "loser":
                    p_ref_mean = all_probs_lowres[loser_k]
                else:  # ensemble
                    stack = torch.stack(
                        [all_probs_lowres[k] for k in template_indices], dim=0)
                    p_ref_mean = stack.mean(dim=0)
                    del stack
                max_prob, pseudo_label = p_ref_mean.max(dim=0)

            reward_conf_mask = None
            if (args.reward_mode == "class_weighted" and args.reward_conf > 0
                    and max_prob is not None):
                reward_conf_mask = max_prob > args.reward_conf

            # DPO loss.
            if args.reward_mode == "class_weighted":
                loss_dpo = dense_dpo_loss_san(
                    theta_w, theta_l, ref_w, ref_l,
                    beta=args.beta, region_mask=region_mask_lowres,
                    pseudo_label=pseudo_label, gamma=args.reward_gamma,
                    conf_mask=reward_conf_mask,
                )
            else:
                loss_dpo = dense_dpo_loss_san(
                    theta_w, theta_l, ref_w, ref_l,
                    beta=args.beta, region_mask=region_mask_lowres,
                )
            loss = loss_dpo

            # v13 diagnostic: per-class reward decomposition.
            if args.reward_mode == "class_weighted" and pseudo_label is not None:
                dec_w = decompose_reward_per_class(
                    theta_w.detach(), region_mask_lowres, pseudo_label,
                    gamma=args.reward_gamma, conf_mask=reward_conf_mask)
                dec_l = decompose_reward_per_class(
                    theta_l.detach(), region_mask_lowres, pseudo_label,
                    gamma=args.reward_gamma, conf_mask=reward_conf_mask)
                per_class_reward_dump = {
                    str(int(c)): {
                        "n_pix": dec_w[c]["n_pix"],
                        "w_logp": dec_w[c]["logp_mean"],
                        "l_logp": dec_l.get(c, {}).get("logp_mean"),
                        "weight": dec_w[c]["weight"],
                    }
                    for c in dec_w
                }
                # pseudo-label accuracy inside box (nearest-downsampled gt).
                with torch.no_grad():
                    gt_t = torch.as_tensor(gt, device=pseudo_label.device).long()
                    H_pl, W_pl = pseudo_label.shape
                    gt_lr = F.interpolate(
                        gt_t[None, None].float(), size=(H_pl, W_pl),
                        mode="nearest",
                    ).squeeze(0).squeeze(0).long()
                    valid = (gt_lr != 255) & region_mask_lowres
                    if int(valid.sum().item()) > 0:
                        pseudo_acc_in_box = round(float(
                            (pseudo_label[valid] == gt_lr[valid]).float().mean().item()
                        ), 4)

            # 7) Preservation on outside-box high-conf region.
            if args.preserve_weight > 0 and max_prob is not None:
                conf_mask = max_prob > args.preserve_confidence
                outside_mask = (~region_mask_lowres) & conf_mask
                preserve_n_pix = int(outside_mask.sum().item())
                if preserve_n_pix > 0:
                    student = theta_w if args.preserve_target == "winner" else theta_l
                    student_flat = student.permute(1, 2, 0).reshape(-1, num_classes)
                    target_flat = pseudo_label.reshape(-1)
                    mask_flat = outside_mask.reshape(-1)
                    student_sel = student_flat[mask_flat]  # [N, C] in [0,1]
                    target_sel = target_flat[mask_flat]

                    use_ce = args.preserve_loss in ("ce", "hybrid")
                    use_lov = args.preserve_loss in ("lovasz", "hybrid")

                    parts = []
                    if use_ce:
                        # SAN probs are in [0,1] already; CE = -log p_target.
                        log_p = torch.log(student_sel.clamp_min(1e-8))
                        loss_ce = F.nll_loss(log_p, target_sel)
                        parts.append(loss_ce)
                    if use_lov:
                        loss_lov = lovasz_softmax_flat(
                            student_sel, target_sel, classes="present")
                        parts.append(loss_lov)

                    if args.preserve_loss == "hybrid":
                        loss_preserve = 0.5 * parts[0] + 0.5 * parts[1]
                    else:
                        loss_preserve = parts[0]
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

        # 8) Eval (shot-indexed, always fires on final shot).
        is_final = (i + 1 == n_shots_eff)
        should_eval = is_final or (args.eval_interval > 0
                                   and (i + 1) % args.eval_interval == 0)
        if should_eval:
            set_lora_enabled(parametrizations, True)
            if use_text_adapter:
                val_miou, per_cls = evaluate_val_with_adapter(
                    model, val_dicts, num_classes, aug,
                    per_template_classifier, text_adapter,
                )
            else:
                val_miou, per_cls = evaluate_val_native(
                    model, val_dicts, class_names, num_classes, aug)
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
        if winner_present_classes is not None:
            entry["winner_present_classes"] = winner_present_classes
        entry["box_area_ratio"] = round(box_area_ratio, 4) if box_area_ratio else 0.0
        if args.preserve_weight > 0:
            entry["loss_preserve"] = round(float(loss_preserve_val), 4)
            entry["preserve_n_pix"] = int(preserve_n_pix)
        if per_class_reward_dump is not None:
            entry["per_class_reward"] = per_class_reward_dump
        if pseudo_acc_in_box is not None:
            entry["pseudo_acc_in_box"] = pseudo_acc_in_box
        if text_diag is not None:
            entry["text_raw_norm"] = f"{text_diag['raw_norm']:.6e}"
            entry["text_ortho_norm"] = f"{text_diag['ortho_norm']:.6e}"
            entry["text_cos_drift"] = round(text_diag["cos_drift"], 6)
            entry["text_alpha"] = f"{text_diag['alpha']:.6e}"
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
        "mode": mode_str,
        "lora_params": n_lora,
        "lora_norm": round(lora_norm, 6),
        "baseline_miou": round(base_miou, 4),
        "results": results,
    }
    if use_text_adapter:
        out["text_adapter"] = {
            "A_norm": round(float(text_adapter.A.detach().norm().item()), 6),
            "B_norm": round(float(text_adapter.B.detach().norm().item()), 6),
            "alpha_final": round(float(text_adapter.alpha.item()), 6),
        }

    parts = [f"san_v18_shots{n_shots_eff}", f"q{args.conf_q:g}",
             f"lr{args.lora_lr:g}",
             f"lora-r{args.lora_rank}L{args.lora_layers}",
             f"seed{args.seed}"]
    if args.preserve_weight > 0:
        parts.append(f"pres-{args.preserve_target}-w{args.preserve_weight:g}-"
                     f"tau{args.preserve_confidence:g}")
        if args.preserve_loss != "lovasz":
            parts.append(f"ploss-{args.preserve_loss}")
    if args.reward_mode == "class_weighted":
        rw_tag = f"rw-cw-g{args.reward_gamma:g}"
        if args.reward_conf > 0:
            rw_tag += f"-c{args.reward_conf:g}"
        parts.append(rw_tag)
    if use_text_adapter:
        parts.append(f"tlora-r{args.text_lora_rank}")
    if args.pseudo_source != "ensemble":
        parts.append(f"psrc-{args.pseudo_source}")
    tag = "_".join(parts)

    out_path = os.path.join(args.output_dir, f"{tag}.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)

    lora_state = {f"param_{i}": p.detach().cpu() for i, p in enumerate(lora_params)}
    torch.save(lora_state, os.path.join(args.output_dir, f"lora_{tag}.pt"))
    if use_text_adapter:
        ta_state = {
            "A": text_adapter.A.detach().cpu(),
            "B": text_adapter.B.detach().cpu(),
            "alpha": text_adapter.alpha.detach().cpu(),
        }
        torch.save(ta_state, os.path.join(args.output_dir, f"tlora_{tag}.pt"))

    print(f"\n{'='*70}")
    print(f"  Mode: {mode_str}")
    print(f"  Baseline: {base_miou:.2f} → Peak: {peak['val_miou']:.2f}@shot{peak['shot']} "
          f"→ Final: {final:.2f} (Δ={final - base_miou:+.2f})")
    print(f"  Results: {out_path}")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
