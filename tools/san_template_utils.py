"""Per-template classifier utilities for SAN.

SAN's default `PredefinedOvClassifier.forward` iterates over all registered
templates and returns their MEAN text embedding. For the v11 preference-
adaptation pipeline we need K=14 candidate predictions, one per template —
so we compute and cache each template's classifier weight separately,
bypassing the mean.

Semantics preserved from SAN:
  * `LearnableBgOvClassifier`: bg_embed (the learnable null class) is
    appended as the final row and the whole stack is re-normalized, just
    like `get_classifier_by_vocabulary` does.
  * `logit_scale` multiplication matches SAN.forward's application
    (`ov_classifier.logit_scale.exp() * classifier_weight`).

The returned cache is a dense `[K, C_total, ndim]` tensor, ready for
per-shot indexing.
"""
from typing import List

import torch
import torch.nn.functional as F
from open_clip import tokenizer


@torch.no_grad()
def compute_per_template_classifiers(
    ov_classifier,
    vocabulary: List[str],
    templates: List[str],
) -> torch.Tensor:
    """Compute a [K, C+1, ndim] (or [K, C, ndim]) tensor of classifier weights.

    Args:
        ov_classifier: SAN's `PredefinedOvClassifier` or `LearnableBgOvClassifier`.
            Must expose `encode_text`, `text_projection`, and (optionally)
            `bg_embed` for the Learnable variant.
        vocabulary: list of class names (C entries, no bg).
        templates: list of K prompt templates (each with one `{}` placeholder).

    Returns:
        tensor of shape `[K, C(+1), ndim]`, one classifier-weight row per
        template × class. Normalized to unit L2 norm per row.
    """
    device = ov_classifier.text_projection.data.device
    per_template = []
    for template in templates:
        tokens = tokenizer.tokenize([template.format(name) for name in vocabulary])
        tokens = tokens.to(device)
        emb = ov_classifier.encode_text(tokens, normalize=True)  # [C, ndim]
        emb = emb / emb.norm(dim=-1, keepdim=True)

        has_bg = hasattr(ov_classifier, "bg_embed")
        if has_bg:
            emb = torch.cat([emb, ov_classifier.bg_embed], dim=0)  # [C+1, ndim]
            emb = F.normalize(emb, p=2, dim=-1)
        per_template.append(emb)

    return torch.stack(per_template, dim=0)  # [K, C(+1), ndim]


@torch.no_grad()
def compute_ensemble_classifier(
    ov_classifier,
    vocabulary: List[str],
) -> torch.Tensor:
    """Wrapper for SAN's native `get_classifier_by_vocabulary`.

    This is the *evaluation* classifier — the template-mean the SAN paper
    uses. v11-on-SAN adaptation uses this for final eval to keep parity
    with the paper.
    """
    return ov_classifier.get_classifier_by_vocabulary(vocabulary)


def apply_logit_scale(model, classifier_weight: torch.Tensor) -> torch.Tensor:
    """Multiply a classifier weight tensor by SAN's logit_scale, matching
    `SAN.forward` line:
        ov_classifier_weight = ov_classifier.logit_scale.exp() * classifier
    """
    return model.ov_classifier.logit_scale.exp() * classifier_weight
