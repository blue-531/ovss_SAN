"""LoRA injection for SAN's CLIP ViT MultiheadAttention.

SAN uses open_clip's `ResidualAttentionBlock`, whose self-attention is a
stock `nn.MultiheadAttention` with a single combined `in_proj_weight` of
shape `[3D, D]` — rows laid out as `[Q; K; V]`. CAT-Seg, by contrast, uses
separate `q_proj` / `k_proj` / `v_proj` `nn.Linear` layers, which is why
the v11 port needs a different LoRA strategy.

We use `torch.nn.utils.parametrize.register_parametrization` to attach a
transformation to `in_proj_weight` that:
  * adds a low-rank delta to the Q rows (`[0:D, :]`)
  * adds a low-rank delta to the V rows (`[2D:3D, :]`)
  * leaves the K rows untouched

This matches the v11 canonical "LoRA on Q/V only, last 4 layers" recipe.

Typical usage:
    lora_params, parametrizations = inject_qv_lora(model, rank=4, alpha=1.0)
    optimizer = torch.optim.AdamW([{"params": lora_params, "lr": 1e-3}])
    ...
    set_lora_enabled(parametrizations, False)  # e.g. for reference forward
    ...
"""
import math
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.utils.parametrize as parametrize


class QVLoraParametrization(nn.Module):
    """Parametrize `in_proj_weight` to inject LoRA delta on Q and V rows.

    The parametrize machinery calls `forward(W)` every time the parameter
    is accessed (including inside `F.multi_head_attention_forward`), so the
    effective `in_proj_weight` seen by the attention kernel already includes
    the LoRA contribution — no additional plumbing needed.
    """

    def __init__(self, embed_dim: int, rank: int = 4, alpha: float = 1.0):
        super().__init__()
        self.embed_dim = embed_dim
        self.rank = rank
        self.scaling = alpha / rank

        # A: [r, D], B: [D, r]  → delta = B @ A is [D, D]
        self.lora_A_q = nn.Parameter(torch.zeros(rank, embed_dim))
        self.lora_B_q = nn.Parameter(torch.zeros(embed_dim, rank))
        self.lora_A_v = nn.Parameter(torch.zeros(rank, embed_dim))
        self.lora_B_v = nn.Parameter(torch.zeros(embed_dim, rank))

        nn.init.kaiming_uniform_(self.lora_A_q, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.lora_A_v, a=math.sqrt(5))
        # B stays zero at init, so the parametrization is a no-op initially.

        # Toggle for the "reference forward" path in DPO — we bypass LoRA by
        # flipping this flag rather than unregistering.
        self.enabled = True

    def forward(self, W: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return W
        D = self.embed_dim
        delta_q = (self.lora_B_q @ self.lora_A_q) * self.scaling  # [D, D]
        delta_v = (self.lora_B_v @ self.lora_A_v) * self.scaling  # [D, D]
        W_q = W[:D] + delta_q
        W_k = W[D : 2 * D]
        W_v = W[2 * D :] + delta_v
        return torch.cat([W_q, W_k, W_v], dim=0)


def inject_qv_lora(
    model: nn.Module,
    rank: int = 4,
    alpha: float = 1.0,
    block_indices: Optional[Sequence[int]] = None,
    target: str = "rec_head",
) -> Tuple[List[nn.Parameter], List[QVLoraParametrization]]:
    """Inject Q/V LoRA into selected ResidualAttentionBlocks of SAN.

    Args:
        model: SAN model (built by detectron2's `build_model`).
        rank: LoRA rank.
        alpha: LoRA scaling factor (scaling = alpha / rank).
        block_indices: Which blocks (inside the chosen target) to wrap. If
            None, defaults to the last 4 blocks, matching the v11 canonical
            "last 4 CLIP ViT layers" recipe.
        target: Which stack of blocks to target:
            * `rec_head` (default): `model.clip_rec_head.resblocks` —
              these correspond to the text-conditional mask-embedding path,
              analogous to CAT-Seg's last 4 layers.
            * `visual_extractor`: `model.clip_visual_extractor.resblocks` —
              upstream feature extractor (try if rec_head LoRA underperforms).

    Returns:
        lora_params: flat list of trainable LoRA parameters (for optimizer).
        parametrizations: list of QVLoraParametrization modules (for toggling
            via `set_lora_enabled` or uninstalling via `remove_qv_lora`).
    """
    if target == "rec_head":
        blocks = model.clip_rec_head.resblocks
    elif target == "visual_extractor":
        blocks = model.clip_visual_extractor.resblocks
    else:
        raise ValueError(f"Unknown target '{target}'")

    n = len(blocks)
    if block_indices is None:
        block_indices = list(range(max(0, n - 4), n))
    else:
        block_indices = list(block_indices)

    lora_params: List[nn.Parameter] = []
    parametrizations: List[QVLoraParametrization] = []

    for idx in block_indices:
        if idx < 0 or idx >= n:
            raise IndexError(f"block_indices {idx} out of range [0, {n})")
        mha = blocks[idx].attn
        if not isinstance(mha, nn.MultiheadAttention):
            raise TypeError(
                f"block[{idx}].attn is {type(mha).__name__}, expected "
                f"nn.MultiheadAttention. SAN may be using a newer open_clip "
                f"that changed the attention module."
            )
        D = mha.embed_dim
        param = QVLoraParametrization(D, rank=rank, alpha=alpha).to(
            mha.in_proj_weight.device
        )
        parametrize.register_parametrization(mha, "in_proj_weight", param)
        lora_params.extend(
            [param.lora_A_q, param.lora_B_q, param.lora_A_v, param.lora_B_v]
        )
        parametrizations.append(param)

    return lora_params, parametrizations


def set_lora_enabled(
    parametrizations: Sequence[QVLoraParametrization], enabled: bool
) -> None:
    """Toggle all LoRA parametrizations in one call (used for reference fwd)."""
    for p in parametrizations:
        p.enabled = enabled


def remove_qv_lora(model: nn.Module, target: str = "rec_head") -> None:
    """Remove all QVLoraParametrizations on the chosen target stack.

    Useful if you want to discard LoRA entirely and return to the vanilla
    SAN behavior.
    """
    if target == "rec_head":
        blocks = model.clip_rec_head.resblocks
    else:
        blocks = model.clip_visual_extractor.resblocks
    for block in blocks:
        mha = block.attn
        # `parametrize.is_parametrized` returns True if any parametrization is
        # registered on the given attribute.
        if parametrize.is_parametrized(mha, "in_proj_weight"):
            # leave_parametrized=True would bake the delta into the original
            # weight; for our use-case we want to discard (False).
            parametrize.remove_parametrizations(
                mha, "in_proj_weight", leave_parametrized=False
            )


def count_lora_params(parametrizations: Sequence[QVLoraParametrization]) -> int:
    return sum(
        sum(p.numel() for p in
            (pr.lora_A_q, pr.lora_B_q, pr.lora_A_v, pr.lora_B_v))
        for pr in parametrizations
    )
