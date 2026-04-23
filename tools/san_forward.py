"""Custom SAN forward with explicit classifier weight, image feature caching,
and gradient-path hooks.

Wraps `SAN.forward` so we can run K=14 candidate predictions while:
  * Encoding the image ONCE (expensive) and reusing its CLIP features.
  * Plugging in a precomputed per-template classifier weight each time.
  * Keeping gradient flow on/off via an explicit flag (for DPO θ vs ref).

Mirrors the inference branch of `SAN.forward` (san.py:215-247) faithfully,
including the deepest-supervision-layer selection (`[-1]`) and
`semantic_inference` aggregation.
"""
from typing import Optional, Tuple

import torch
import torch.nn.functional as F
from detectron2.structures import ImageList


def encode_image_features(model, image_tensor):
    """Run SAN's image-preprocessing + CLIP visual extractor once.

    Returns:
        clip_image_features: dict produced by `clip_visual_extractor`.
        images: `detectron2.structures.ImageList` — needed later for
            side_adapter (accepts full-res images) and output-size match.
    """
    device = model.device
    img = image_tensor.to(device)
    img = (img - model.pixel_mean) / model.pixel_std
    images = ImageList.from_tensors([img], model.size_divisibility)
    clip_input = images.tensor
    if model.asymetric_input:
        clip_input = F.interpolate(
            clip_input, scale_factor=model.clip_resolution, mode="bilinear"
        )
    clip_image_features = model.clip_visual_extractor(clip_input)
    return clip_image_features, images


def san_forward_with_classifier(
    model,
    image_tensor: torch.Tensor,
    classifier_weight: torch.Tensor,
    *,
    orig_height: Optional[int] = None,
    orig_width: Optional[int] = None,
    cached_clip_features=None,
    cached_images=None,
    with_grad: bool = False,
    return_mask_logits: bool = False,
) -> dict:
    """Run SAN inference with an explicit classifier weight (no ov_classifier.forward).

    Args:
        model: SAN model.
        image_tensor: [3, H, W] float image in SAN's expected BGR format.
        classifier_weight: [C+1, ndim] already-normalized (and bg-appended if
            using `LearnableBgOvClassifier`) classifier weight. Caller should
            NOT apply `logit_scale` — we do that here (matching SAN.forward).
        orig_height, orig_width: original image size for the final
            interpolation. Defaults to image_tensor's H/W.
        cached_clip_features, cached_images: reuse from `encode_image_features`
            to avoid redundant CLIP passes across K candidate forwards.
        with_grad: if False, wraps forward in `torch.no_grad()`. If True,
            gradient flows (needed for θ forward in DPO).
        return_mask_logits: if True, also return pre-softmax mask_logits and
            upsampled mask_preds (diagnostic / future-use).

    Returns:
        dict with keys:
            * sem_seg: `[C, H_orig, W_orig]` per-pixel per-class score
              after semantic_inference (i.e. softmax(mask_logits)[:, :-1]
              × sigmoid(mask_preds)). This drops the "null" (bg) class,
              matching SAN's output convention.
            * clip_features, images: cached for reuse.
            * (optional) mask_logits, mask_preds at model's internal res.
    """
    ctx = torch.enable_grad() if with_grad else torch.no_grad()
    with ctx:
        if cached_clip_features is None or cached_images is None:
            cached_clip_features, cached_images = encode_image_features(
                model, image_tensor
            )

        # side_adapter predicts masks + attn_biases from the FULL-res image
        # and the cached CLIP features (see san.py:174).
        mask_preds_all, attn_biases = model.side_adapter_network(
            cached_images.tensor, cached_clip_features
        )

        # Deepest-supervision layer only (inference uses [-1]).
        attn_bias = attn_biases[-1]
        mask_preds_lo = mask_preds_all[-1]  # [B, Q, Hlo, Wlo]

        # mask embeddings via rec_head
        mask_embs = model.clip_rec_head(
            cached_clip_features, attn_bias, normalize=True
        )  # [B, Q, ndim]

        # Apply logit_scale inside SAN.forward (san.py:161-164).
        scaled_classifier = (
            model.ov_classifier.logit_scale.exp() * classifier_weight
        )  # [C+1, ndim]
        mask_logits = torch.einsum("bqc,nc->bqn", mask_embs, scaled_classifier)

        # Upsample mask_preds to full model-input resolution.
        H_pad, W_pad = cached_images.tensor.shape[-2:]
        mask_preds_full = F.interpolate(
            mask_preds_lo, size=(H_pad, W_pad),
            mode="bilinear", align_corners=False,
        )

        # Semantic aggregation (san.py:269-273).
        mc = F.softmax(mask_logits, dim=-1)[..., :-1]   # drop bg col
        mp = mask_preds_full.sigmoid()                  # [B, Q, H, W]
        sem_seg_full = torch.einsum("bqc,bqhw->bchw", mc, mp)  # [B, C, H, W]

        # Crop / resize to original image size. This mirrors
        # `sem_seg_postprocess` in the sem_seg_postprocess_before_inference=False
        # branch: we just resize the model-resolution output to (orig_h, orig_w).
        # (SAN's size_divisibility may pad the input; padding regions are
        # effectively discarded by caller's GT crop.)
        h_out = orig_height if orig_height is not None else image_tensor.shape[-2]
        w_out = orig_width if orig_width is not None else image_tensor.shape[-1]
        if (h_out, w_out) != (H_pad, W_pad):
            sem_seg_full = F.interpolate(
                sem_seg_full, size=(h_out, w_out),
                mode="bilinear", align_corners=False,
            )

        out = {
            "sem_seg": sem_seg_full[0],    # [C, h_out, w_out]
            "clip_features": cached_clip_features,
            "images": cached_images,
        }
        if return_mask_logits:
            out["mask_logits"] = mask_logits[0]       # [Q, C+1]
            out["mask_preds_full"] = mask_preds_full[0]  # [Q, H_pad, W_pad]
        return out
