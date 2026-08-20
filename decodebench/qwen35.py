"""Qwen3.5-specific recurrent-kernel selection and dispatch telemetry."""

from __future__ import annotations

from typing import Any

FAST_PATH_MODES = frozenset({"auto", "torch"})
_FAST_PATH_ATTRIBUTES = (
    "causal_conv1d_fn",
    "causal_conv1d_update",
    "chunk_gated_delta_rule",
    "fused_recurrent_gated_delta_rule",
    "FusedRMSNormGated",
)
_ORIGINAL_FAST_PATH: dict[str, Any] | None = None
_ORIGINAL_FAST_PATH_AVAILABLE: bool | None = None


def configure_qwen35_fast_path(mode: str) -> bool:
    """Select installed FLA kernels or force Transformers' all-Torch reference.

    This must run before constructing Qwen3.5 layers because Transformers copies
    the selected function objects onto every linear-attention module at init.
    The return value is the effective module-level fast-path availability.
    """
    global _ORIGINAL_FAST_PATH, _ORIGINAL_FAST_PATH_AVAILABLE

    if mode not in FAST_PATH_MODES:
        raise ValueError(f"unsupported Qwen3.5 fast-path mode: {mode}")
    from transformers.models.qwen3_5 import modeling_qwen3_5

    if _ORIGINAL_FAST_PATH is None:
        _ORIGINAL_FAST_PATH = {
            name: getattr(modeling_qwen3_5, name) for name in _FAST_PATH_ATTRIBUTES
        }
        _ORIGINAL_FAST_PATH_AVAILABLE = bool(modeling_qwen3_5.is_fast_path_available)

    if mode == "torch":
        for name in _FAST_PATH_ATTRIBUTES:
            setattr(modeling_qwen3_5, name, None)
        modeling_qwen3_5.is_fast_path_available = False
    else:
        assert _ORIGINAL_FAST_PATH_AVAILABLE is not None
        for name, value in _ORIGINAL_FAST_PATH.items():
            setattr(modeling_qwen3_5, name, value)
        modeling_qwen3_5.is_fast_path_available = _ORIGINAL_FAST_PATH_AVAILABLE
    return bool(modeling_qwen3_5.is_fast_path_available)


def callable_implementation(value: Any) -> str:
    if value is None:
        return "none"
    module = getattr(value, "__module__", type(value).__module__)
    name = getattr(value, "__name__", type(value).__name__)
    return f"{module}.{name}"


def qwen35_dispatch_metadata(model: Any) -> dict[str, Any]:
    """Report the functions actually attached to every Qwen3.5 linear layer."""
    layers = getattr(getattr(model, "model", None), "layers", ())
    linear_layers = [
        layer.linear_attn for layer in layers if hasattr(layer, "linear_attn")
    ]
    attributes = (
        "causal_conv1d_fn",
        "causal_conv1d_update",
        "chunk_gated_delta_rule",
        "recurrent_gated_delta_rule",
    )
    return {
        "linear_layer_count": len(linear_layers),
        "gated_norm": sorted(
            {callable_implementation(layer.norm) for layer in linear_layers}
        ),
        **{
            attribute: sorted(
                {
                    callable_implementation(getattr(layer, attribute, None))
                    for layer in linear_layers
                }
            )
            for attribute in attributes
        },
    }
