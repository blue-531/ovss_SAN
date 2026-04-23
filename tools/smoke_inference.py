#!/usr/bin/env python3
"""Smoke test: SAN vanilla inference on one MESS dataset val set.

Builds SAN model, loads the ViT-L/14 checkpoint, then runs forward on every
val image of the chosen MESS dataset using the model's default template
ensemble (the one set in the config, typically 'vild').

Reports per-class IoU and mIoU to sanity-check that:
  1. SAN model + MESS data pipeline integrate correctly.
  2. Baseline numbers look reasonable.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from detectron2.checkpoint import DetectionCheckpointer
from detectron2.config import get_cfg
from detectron2.data import DatasetCatalog, MetadataCatalog
from detectron2.data.detection_utils import read_image
from detectron2.modeling import build_model

from san.config import add_san_config
import san  # noqa: F401 — registers datasets


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="paxray_lungs")
    p.add_argument("--config", default="configs/san_clip_vit_large_res4_coco.yaml")
    p.add_argument("--weights", default="checkpoints/san_vit_large_14.pth")
    p.add_argument("--limit", type=int, default=None)
    args = p.parse_args()

    cfg = get_cfg()
    add_san_config(cfg)
    cfg.merge_from_file(args.config)
    cfg.MODEL.WEIGHTS = args.weights
    cfg.freeze()

    print(f"Building SAN (META_ARCH={cfg.MODEL.META_ARCHITECTURE})...")
    model = build_model(cfg)
    model.eval()
    for p_ in model.parameters():
        p_.requires_grad = False
    DetectionCheckpointer(model).load(cfg.MODEL.WEIGHTS)

    # Report template set + count
    templates = model.ov_classifier.templates
    print(f"Templates: {len(templates)} (first 3: {templates[:3]})")

    # Build dataset
    from san.data.datasets.mess_registry import get as get_spec
    spec = get_spec(args.dataset)
    ds_name = spec.eval_register_name
    val_dicts = DatasetCatalog.get(ds_name)
    meta = MetadataCatalog.get(ds_name)
    class_names = list(meta.stuff_classes)
    print(f"Dataset: {ds_name}  ({len(val_dicts)} images, {len(class_names)} classes)")
    if args.limit is not None:
        val_dicts = val_dicts[:args.limit]

    num_classes = len(class_names)
    ignore_label = 255
    total_inter = np.zeros(num_classes, dtype=np.int64)
    total_union = np.zeros(num_classes, dtype=np.int64)

    device = next(model.parameters()).device
    t0 = time.time()
    for i, d in enumerate(val_dicts):
        image = read_image(d["file_name"], format="BGR")  # SAN uses BGR
        gt = np.array(Image.open(d["sem_seg_file_name"]))
        h, w = gt.shape
        image_t = torch.as_tensor(image.astype("float32").transpose(2, 0, 1))

        batched = [{
            "image": image_t,
            "height": h,
            "width": w,
            "vocabulary": class_names,
        }]

        with torch.no_grad():
            out = model(batched)
        pred = out[0]["sem_seg"].argmax(dim=0).cpu().numpy()

        valid = gt != ignore_label
        pred_v = pred[valid]
        gt_v = gt[valid]
        for c in range(num_classes):
            pc = pred_v == c
            gc = gt_v == c
            total_inter[c] += int((pc & gc).sum())
            total_union[c] += int((pc | gc).sum())

        if (i + 1) % 25 == 0 or i + 1 == len(val_dicts):
            dt = time.time() - t0
            eta = dt / (i + 1) * (len(val_dicts) - i - 1)
            print(f"  [{i+1}/{len(val_dicts)}] {dt:.1f}s (eta {eta:.0f}s)")

    per_class_iou = total_inter / np.maximum(total_union, 1)
    # Honor spec's coi_classes
    coi = spec.coi_indices
    miou_coi = float(np.mean([per_class_iou[c] for c in coi]))
    miou_all = float(per_class_iou.mean())

    print("\n" + "=" * 60)
    print(f"Dataset: {args.dataset}  (C={num_classes}, CoI={coi})")
    for c, name in enumerate(class_names):
        mark = "*" if c in coi else " "
        print(f"  {mark} {name:<30} IoU = {per_class_iou[c]*100:.2f}")
    print(f"\n  mIoU (CoI-only): {miou_coi*100:.2f}")
    print(f"  mIoU (all classes): {miou_all*100:.2f}")
    print("=" * 60)


if __name__ == "__main__":
    main()
