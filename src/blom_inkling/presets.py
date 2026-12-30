"""Configuration factory presets for training blom-inkling models from scratch."""

from collections.abc import Callable
from typing import Any

from .configuration_inkling2_loop import Inkling2LoopConfig, Inkling2LoopTextConfig
from .configuration_inkling2_vision import Inkling2VisionConfig

DEFAULT_GLOBAL_ATTN_EVERY = 4
DEFAULT_PATCH_SIZE = 20
DEFAULT_SPATIAL_MERGE_SIZE = 2

DEFAULT_VOCAB_0_1B = 32768
DEFAULT_VOCAB_2B = 65536


def _build_layer_types(
    num_layers: int,
    global_every: int = DEFAULT_GLOBAL_ATTN_EVERY,
) -> list[str]:
    """Return alternating hybrid_sliding / hybrid layer type list."""
    return [
        "hybrid" if (layer_idx + 1) % global_every == 0 else "hybrid_sliding"
        for layer_idx in range(num_layers)
    ]


def _resolve_special_token_ids(
    vocab_size: int,
    eos_token_id: int | None,
    image_token_id: int | None,
) -> tuple[int, int]:
    """Resolve EOS and image placeholder token IDs within vocab_size."""
    resolved_eos = vocab_size - 1 if eos_token_id is None else eos_token_id
    resolved_image = vocab_size - 2 if image_token_id is None else image_token_id
    if not (0 <= resolved_eos < vocab_size):
        raise ValueError(f"eos_token_id ({resolved_eos}) must be in [0, {vocab_size}).")
    if not (0 <= resolved_image < vocab_size):
        raise ValueError(f"image_token_id ({resolved_image}) must be in [0, {vocab_size}).")
    return resolved_eos, resolved_image


def _build_2b_vision_config(vision_preset: str) -> Inkling2VisionConfig:
    """Build compact (95M) or full (302M) vision encoder config for the 2B preset."""
    if vision_preset == "compact":
        return Inkling2VisionConfig(
            hidden_size=768,
            num_hidden_layers=12,
            num_attention_heads=12,
            patch_size=DEFAULT_PATCH_SIZE,
            spatial_merge_size=DEFAULT_SPATIAL_MERGE_SIZE,
            projection_hidden_dim=2048,
            text_hidden_size=1024,
        )
    if vision_preset == "full":
        return Inkling2VisionConfig(
            hidden_size=1024,
            num_hidden_layers=23,
            num_attention_heads=16,
            patch_size=DEFAULT_PATCH_SIZE,
            spatial_merge_size=DEFAULT_SPATIAL_MERGE_SIZE,
            projection_hidden_dim=2048,
            text_hidden_size=1024,
        )
    raise ValueError(
        f"Unsupported vision_preset '{vision_preset}'. Expected 'compact' or 'full'.",
    )


def build_inkling2_loop_0_1b_config(
    vocab_size: int = DEFAULT_VOCAB_0_1B,
    eos_token_id: int | None = None,
    image_token_id: int | None = None,
    use_cache: bool = False,
) -> Inkling2LoopConfig:
    """Build a ~0.1B (100.9M) multimodal looped MoE config for smoke tests and debugging."""
    resolved_eos, resolved_image = _resolve_special_token_ids(
        vocab_size=vocab_size,
        eos_token_id=eos_token_id,
        image_token_id=image_token_id,
    )
    text_config = Inkling2LoopTextConfig(
        vocab_size=vocab_size,
        unpadded_vocab_size=vocab_size,
        eos_token_id=resolved_eos,
        hidden_size=384,
        num_hidden_layers=8,
        num_attention_heads=6,
        num_key_value_heads=2,
        head_dim=64,
        swa_num_attention_heads=6,
        swa_num_key_value_heads=2,
        swa_head_dim=64,
        sliding_window_size=512,
        d_rel=16,
        moe_intermediate_size=384,
        n_routed_experts=16,
        num_experts_per_tok=4,
        route_scale=4.0,
        n_layers_per_attn_res_block=2,
        loop_layer_index_start=2,
        loop_layer_index_end=6,
        loop_num_passes=3,
        loop_gate_rank=32,
        use_cache=use_cache,
        layer_types=_build_layer_types(num_layers=8),
    )
    vision_config = Inkling2VisionConfig(
        hidden_size=384,
        num_hidden_layers=6,
        num_attention_heads=6,
        patch_size=DEFAULT_PATCH_SIZE,
        spatial_merge_size=DEFAULT_SPATIAL_MERGE_SIZE,
        projection_hidden_dim=1024,
        text_hidden_size=384,
    )
    return Inkling2LoopConfig(
        text_config=text_config,
        vision_config=vision_config,
        image_token_id=resolved_image,
    )


def build_inkling2_loop_2b_config(
    vocab_size: int = DEFAULT_VOCAB_2B,
    eos_token_id: int | None = None,
    image_token_id: int | None = None,
    vision_preset: str = "compact",
    use_cache: bool = False,
) -> Inkling2LoopConfig:
    """Build a ~2.1B multimodal looped MoE config with compact (95M) or full (302M) ViT."""
    resolved_eos, resolved_image = _resolve_special_token_ids(
        vocab_size=vocab_size,
        eos_token_id=eos_token_id,
        image_token_id=image_token_id,
    )
    vision_config = _build_2b_vision_config(vision_preset=vision_preset)
    moe_intermediate_size = 512 if vision_preset == "full" else 576
    text_config = Inkling2LoopTextConfig(
        vocab_size=vocab_size,
        unpadded_vocab_size=vocab_size,
        eos_token_id=resolved_eos,
        hidden_size=1024,
        num_hidden_layers=16,
        num_attention_heads=16,
        num_key_value_heads=4,
        head_dim=64,
        swa_num_attention_heads=16,
        swa_num_key_value_heads=4,
        swa_head_dim=64,
        sliding_window_size=1024,
        d_rel=16,
        moe_intermediate_size=moe_intermediate_size,
        n_routed_experts=64,
        num_experts_per_tok=6,
        route_scale=6.0,
        n_layers_per_attn_res_block=4,
        loop_layer_index_start=4,
        loop_layer_index_end=12,
        loop_num_passes=3,
        loop_gate_rank=64,
        use_cache=use_cache,
        layer_types=_build_layer_types(num_layers=16),
    )
    return Inkling2LoopConfig(
        text_config=text_config,
        vision_config=vision_config,
        image_token_id=resolved_image,
    )


def _build_2b_full_config(**kwargs: Any) -> Inkling2LoopConfig:
    """Build the 2B preset with the full 23-layer 302M vision encoder."""
    return build_inkling2_loop_2b_config(vision_preset="full", **kwargs)


PRESET_BUILDERS: dict[str, Callable[..., Inkling2LoopConfig]] = {
    "0.1b": build_inkling2_loop_0_1b_config,
    "2b": build_inkling2_loop_2b_config,
    "2b_compact": build_inkling2_loop_2b_config,
    "2b_full": _build_2b_full_config,
}


def build_preset_config(preset_name: str, **kwargs: Any) -> Inkling2LoopConfig:
    """Build a named preset configuration ('0.1b', '2b', '2b_compact', '2b_full')."""
    normalized = preset_name.strip().lower()
    builder = PRESET_BUILDERS.get(normalized)
    if builder is None:
        supported = ", ".join(sorted(PRESET_BUILDERS))
        raise ValueError(f"Unknown preset '{preset_name}'. Supported presets: {supported}.")
    return builder(**kwargs)


__all__ = [
    "PRESET_BUILDERS",
    "build_inkling2_loop_0_1b_config",
    "build_inkling2_loop_2b_config",
    "build_preset_config",
]
