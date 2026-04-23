"""Single entry point: registers every MESS dataset in REGISTRY.

Loop over mess_registry.REGISTRY and:
  1. Skip with a warning if dataset folder is missing on disk.
  2. Register full train + eval splits (<name>_mess_train_sem_seg,
     <name>_mess_{val|test}_sem_seg).
  3. Register N-shot training subsets filtered by N <= train_count
     (<name>_mess_train_{N}shot_sem_seg).
  4. Auto-write class JSON to datasets/mess/<name>.json (if missing or stale).

Validation (best-effort, on import):
  - folder exists
  - train/eval images+annotations exist
  - class count matches between spec and class JSON (if already written)

No-op for datasets whose folders don't exist yet — this way the registry
can declare future datasets without breaking imports.
"""
import json
import os
import sys
from typing import Callable, List

import numpy as np

from detectron2.data import DatasetCatalog, MetadataCatalog
from detectron2.data.datasets import load_sem_seg

from .mess_registry import (
    DEFAULT_SHOT_SIZES,
    MESSDatasetSpec,
    REGISTRY,
)

# Output directory for auto-generated class JSONs, relative to CWD.
# CAT-Seg conventionally runs from /home/user/mnt1/OVSS/CAT-Seg/ where
# `datasets/` exists.
CLASS_JSON_DIR = "datasets/mess"


def _warn(msg: str) -> None:
    print(f"[mess_registry] WARNING: {msg}", file=sys.stderr)


def _info(msg: str) -> None:
    print(f"[mess_registry] {msg}")


def _count_images(directory: str, image_ext: str) -> int:
    if not os.path.isdir(directory):
        return 0
    return sum(1 for f in os.listdir(directory)
               if f.lower().endswith(image_ext.lower()))


def _ensure_class_json(spec: MESSDatasetSpec) -> None:
    """Write datasets/mess/<name>.json if missing or stale (class list changed)."""
    json_path = spec.class_json_path(datasets_root="datasets")
    target = list(spec.classes)
    if os.path.exists(json_path):
        try:
            with open(json_path, "r") as f:
                existing = json.load(f)
            if existing == target:
                return
            _warn(f"Class JSON {json_path} differs from registry — rewriting.")
        except Exception as e:
            _warn(f"Could not read {json_path}: {e}. Rewriting.")
    os.makedirs(os.path.dirname(json_path), exist_ok=True)
    with open(json_path, "w") as f:
        json.dump(target, f)


def _make_subset_loader(loader_fn: Callable, indices: List[int]) -> Callable:
    def _loader():
        full = loader_fn()
        return [full[i] for i in indices]
    return _loader


def _register_split(
    register_name: str,
    image_dir: str,
    gt_dir: str,
    spec: MESSDatasetSpec,
    *,
    subset_indices: List[int] = None,
) -> None:
    """Register one (name, image_dir, gt_dir) combination."""
    if register_name in DatasetCatalog.list():
        # Already registered — skip (happens if this file imported twice).
        return
    base_loader = (lambda x=image_dir, y=gt_dir, ie=spec.image_ext, ge=spec.gt_ext:
                   load_sem_seg(y, x, gt_ext=ge, image_ext=ie))
    if subset_indices is not None:
        loader = _make_subset_loader(base_loader, subset_indices)
    else:
        loader = base_loader

    DatasetCatalog.register(register_name, loader)
    MetadataCatalog.get(register_name).set(
        image_root=image_dir,
        sem_seg_root=gt_dir,
        evaluator_type="sem_seg",
        ignore_label=255,
        stuff_classes=list(spec.classes),
        classes_of_interest=spec.coi_indices,
        background_class=spec.background_class,
        is_mess_paper=spec.is_mess_paper,
    )


def _register_one(spec: MESSDatasetSpec) -> None:
    train_img_dir = os.path.join(spec.root, spec.train_images)
    train_ann_dir = os.path.join(spec.root, spec.train_annotations)
    eval_img_dir  = os.path.join(spec.root, spec.eval_images)
    eval_ann_dir  = os.path.join(spec.root, spec.eval_annotations)

    # Existence check — skip entire dataset if root is missing.
    if not os.path.isdir(spec.root):
        _info(f"skip '{spec.name}' — root not found: {spec.root}")
        return

    # Ensure class JSON always exists, even if data folders are partial.
    _ensure_class_json(spec)

    # Eval split registration (full — always, if data present)
    if os.path.isdir(eval_img_dir) and os.path.isdir(eval_ann_dir):
        _register_split(spec.eval_register_name, eval_img_dir, eval_ann_dir, spec)

        # Optional deterministic subset variant for fast experimentation.
        # NOTE: full eval_register_name is UNTOUCHED — subset is additional.
        if spec.eval_subset_n is not None:
            subset_name = spec.eval_subset_register_name
            # Count eval images and sample deterministic indices.
            # load_sem_seg sorts by basename(gt_ext) under the hood; we mirror
            # that by using annotation-dir order so indices stay stable across
            # runs even if image-dir listing changes.
            gt_files = sorted(
                f for f in os.listdir(eval_ann_dir)
                if f.lower().endswith(spec.gt_ext.lower())
            )
            n_total = len(gt_files)
            n_pick = min(spec.eval_subset_n, n_total)
            if n_pick < spec.eval_subset_n:
                _warn(f"'{spec.name}' eval has {n_total} images, less than "
                      f"requested subset_n={spec.eval_subset_n}. Using all.")
            indices = np.random.RandomState(spec.eval_subset_seed).choice(
                n_total, n_pick, replace=False).tolist()
            indices.sort()
            _register_split(
                subset_name, eval_img_dir, eval_ann_dir, spec,
                subset_indices=indices,
            )
    else:
        _warn(f"'{spec.name}' eval split missing ({eval_img_dir} or {eval_ann_dir}). "
              f"Skipping eval registration.")

    # Train + N-shot subsets
    if not (os.path.isdir(train_img_dir) and os.path.isdir(train_ann_dir)):
        _warn(f"'{spec.name}' train split missing. Skipping train registration.")
        return

    train_count = _count_images(train_img_dir, spec.image_ext)
    if train_count == 0:
        _warn(f"'{spec.name}' train dir has no *.{spec.image_ext} files.")
        return

    # Full train split
    _register_split(spec.train_register_name, train_img_dir, train_ann_dir, spec)

    # N-shot subsets. Use spec.shot_permutation if provided (UDD5), else
    # seed=42 permutation of range(train_count).
    if spec.shot_permutation is not None:
        perm = list(spec.shot_permutation)
        if len(perm) != train_count:
            _warn(f"'{spec.name}' shot_permutation length {len(perm)} != "
                  f"train count {train_count}. Using spec's perm anyway "
                  f"(consider adjusting).")
    else:
        perm = np.random.RandomState(42).permutation(train_count).tolist()

    shot_sizes = spec.shot_sizes or DEFAULT_SHOT_SIZES
    for n in shot_sizes:
        if n > len(perm):
            continue
        subset_name = spec.shot_register_name(n)
        _register_split(
            subset_name, train_img_dir, train_ann_dir, spec,
            subset_indices=perm[:n],
        )


def register_all() -> None:
    for spec in REGISTRY:
        _register_one(spec)


register_all()
