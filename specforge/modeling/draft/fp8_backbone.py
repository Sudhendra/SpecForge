"""Opt-in delayed-scale FP8 projections for a built draft's backbone.

It sits above ``layers`` because it also configures model-owned feature fusion.
"""

import logging

import torch

from specforge.config.draft.attention import AttentionSpec
from specforge.config.draft.mlp import FFNSpec

from .layers.attention.gqa import GQAAttention
from .layers.mlp.dense import DenseFFN
from .models.eagle_fusion import AuxiliaryFeatureProjection, EagleDecoderStage
from .models.target_features import TargetFeatureFusion
from .models.token_feature_fusion import (
    LowRankMTPResidualConditioner,
    NormalizedTokenFeatureFusion,
)

# Feature fusion without an FP8 path. EAGLE's cached rollout also runs its first
# stage's query, key and value projections outside GQAAttention.forward.
_UNCOVERED_FUSIONS = (
    AuxiliaryFeatureProjection,
    EagleDecoderStage,
    LowRankMTPResidualConditioner,
    NormalizedTokenFeatureFusion,
)


def _uncovered(module) -> bool:
    # Attention and FFN modules keep the registered spec they were built from,
    # so a newly registered type is refused until it has an FP8 path.
    spec = getattr(module, "config", None)
    return (
        isinstance(module, _UNCOVERED_FUSIONS)
        or (isinstance(spec, AttentionSpec) and not isinstance(module, GQAAttention))
        or (isinstance(spec, FFNSpec) and not isinstance(module, DenseFFN))
    )


def configure_fp8_backbone(model) -> None:
    """Run every attention, FFN and feature-fusion projection of ``model`` in FP8.

    Fails, rather than leave part of the backbone in BF16, when the draft has
    attention, FFN or feature fusion without an FP8 path, and when the
    weights, GPU or Triton cannot run the kernels.
    """
    uncovered = sorted({type(m).__name__ for m in model.modules() if _uncovered(m)})
    if uncovered:
        raise ValueError(
            f"fp8_backbone has no FP8 path for {', '.join(uncovered)}; it covers "
            "GQA/MHA attention, dense FFN and target-feature fusion only"
        )
    attentions = [m for m in model.modules() if isinstance(m, GQAAttention)]
    ffns = [m for m in model.modules() if isinstance(m, DenseFFN)]
    fusions = [m for m in model.modules() if isinstance(m, TargetFeatureFusion)]
    if not attentions and not ffns and not fusions:
        raise ValueError(
            "fp8_backbone requires at least one GQAAttention, DenseFFN, or "
            "TargetFeatureFusion module"
        )

    linears = []
    for attn in attentions:
        linears.extend((attn.q_proj, attn.k_proj, attn.v_proj, attn.o_proj))
    for ffn in ffns:
        linears.extend((ffn.gate_proj, ffn.up_proj, ffn.down_proj))
    for fusion in fusions:
        linears.append(fusion.fc)

    devices = set()
    for linear in linears:
        weight = linear.weight
        if not weight.is_cuda or weight.dtype not in (torch.float16, torch.bfloat16):
            raise ValueError("fp8_backbone requires CUDA FP16/BF16 backbone weights")
        out_features, in_features = weight.shape
        if out_features % 16 != 0 or in_features % 16 != 0:
            raise ValueError(
                "fp8_backbone requires linear dimensions divisible by 16, "
                f"got ({out_features}, {in_features})"
            )
        devices.add(weight.device)

    for device in devices:
        major, minor = torch.cuda.get_device_capability(device)
        if (major, minor) < (8, 9):
            raise ValueError(
                f"fp8_backbone requires Ada/Hopper/Blackwell CUDA sm>=8.9, got sm_{major}{minor}"
            )

    try:
        from .layers.fp8_triton import (
            DelayedFP8Scales,
            DelayedFP8State,
            _SharedInputScale,
        )
    except ModuleNotFoundError as error:
        if (error.name or "").split(".")[0] != "triton":
            raise
        raise ImportError("fp8_backbone requires Triton") from error

    states, shared = [], []

    def projections(device, count):
        created = [DelayedFP8State(device) for _ in range(count)]
        states.extend(created)
        return created

    def shared_input(device):
        scale = _SharedInputScale.create(device)
        shared.append(scale)
        return scale

    # Module order fixes the order of the pooled maxima and of the saved scales.
    for module in model.modules():
        if isinstance(module, GQAAttention):
            # Hidden and target-context inputs; q, k, v, context k, v and o.
            device = module.q_proj.weight.device
            module._fp8_bundle = (
                shared_input(device),
                shared_input(device),
                *projections(device, 6),
            )
        elif isinstance(module, DenseFFN):
            device = module.gate_proj.weight.device
            module._fp8_bundle = (shared_input(device), *projections(device, 3))
        elif isinstance(module, TargetFeatureFusion):
            module._fp8_bundle = tuple(projections(module.fc.weight.device, 1))
    model.delayed_scales = DelayedFP8Scales(states, shared)

    logging.getLogger(__name__).info(
        "Delayed-scale FP8 backbone enabled (%d attention, %d FFN, %d fusion modules)",
        len(attentions),
        len(ffns),
        len(fusions),
    )
