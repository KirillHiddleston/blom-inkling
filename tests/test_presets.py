"""Unit tests for 0.1B and 2B configuration factories."""

import numpy as np
import pytest
import torch

from blom_inkling import (
    Inkling2ImageProcessor,
    Inkling2LoopConfig,
    Inkling2LoopForConditionalGeneration,
    build_inkling2_loop_0_1b_config,
    build_inkling2_loop_2b_config,
    build_preset_config,
)

VALID_LAYER_TYPES = frozenset({"hybrid", "hybrid_sliding"})


def _count_meta_parameters(config: Inkling2LoopConfig) -> tuple[int, int]:
    """Return (total_params, vision_params) by instantiating the model on meta device."""
    with torch.device("meta"):
        model = Inkling2LoopForConditionalGeneration(config)
    total_params = sum(param.numel() for param in model.parameters())
    vision_params = sum(param.numel() for param in model.model.vision_tower.parameters())
    return total_params, vision_params


@pytest.mark.parametrize(
    ("preset_name", "expected_total_range", "expected_vision_range"),
    [
        ("0.1b", (95_000_000, 105_000_000), (12_000_000, 15_000_000)),
        ("2b", (2_050_000_000, 2_180_000_000), (90_000_000, 100_000_000)),
        ("2b_compact", (2_050_000_000, 2_180_000_000), (90_000_000, 100_000_000)),
        ("2b_full", (2_050_000_000, 2_180_000_000), (295_000_000, 310_000_000)),
    ],
)
def test_preset_parameter_counts(
    preset_name: str,
    expected_total_range: tuple[int, int],
    expected_vision_range: tuple[int, int],
) -> None:
    """Verify total and vision parameter counts on meta device."""
    config = build_preset_config(preset_name)
    total_params, vision_params = _count_meta_parameters(config)

    min_total, max_total = expected_total_range
    min_vision, max_vision = expected_vision_range
    assert min_total <= total_params <= max_total
    assert min_vision <= vision_params <= max_vision


@pytest.mark.parametrize("preset_name", ["0.1b", "2b", "2b_full"])
def test_preset_structural_invariants(preset_name: str) -> None:
    """Verify architecture validation, layer types, dimensions, and token IDs."""
    config = build_preset_config(preset_name)
    text_cfg = config.text_config
    vision_cfg = config.vision_config

    text_cfg.validate_architecture()
    assert text_cfg.use_cache is False
    assert vision_cfg.text_hidden_size == text_cfg.hidden_size
    assert len(text_cfg.layer_types) == text_cfg.num_hidden_layers
    assert set(text_cfg.layer_types) == VALID_LAYER_TYPES
    assert 0 <= text_cfg.eos_token_id < text_cfg.vocab_size
    assert 0 <= config.image_token_id < text_cfg.vocab_size
    assert text_cfg.unpadded_vocab_size == text_cfg.vocab_size


def test_custom_vocab_and_token_ids() -> None:
    """Custom vocab_size updates unpadded_vocab_size and special token IDs."""
    config = build_inkling2_loop_0_1b_config(
        vocab_size=4096,
        eos_token_id=4090,
        image_token_id=4089,
    )
    assert config.text_config.vocab_size == 4096
    assert config.text_config.unpadded_vocab_size == 4096
    assert config.text_config.eos_token_id == 4090
    assert config.image_token_id == 4089


def test_invalid_presets_and_token_ids_raise() -> None:
    """Unknown preset names, vision presets, or out-of-range token IDs raise ValueError."""
    with pytest.raises(ValueError, match="Unknown preset"):
        build_preset_config("99b")

    with pytest.raises(ValueError, match="Unsupported vision_preset"):
        build_inkling2_loop_2b_config(vision_preset="huge")

    with pytest.raises(ValueError, match="eos_token_id"):
        build_inkling2_loop_0_1b_config(vocab_size=1024, eos_token_id=1024)

    with pytest.raises(ValueError, match="image_token_id"):
        build_inkling2_loop_0_1b_config(vocab_size=1024, image_token_id=-1)


def test_0_1b_preset_multimodal_forward_backward() -> None:
    """Run an end-to-end multimodal forward/backward step on the 0.1B preset."""
    torch.manual_seed(0)
    config = build_inkling2_loop_0_1b_config()
    model = Inkling2LoopForConditionalGeneration(config)
    model.train()

    image_processor = Inkling2ImageProcessor(min_pixels=1600, max_pixels=6400)
    rng = np.random.default_rng(0)
    image = rng.integers(0, 255, size=(80, 80, 3), dtype=np.uint8)
    image_inputs = image_processor(images=[image], return_tensors="pt")
    num_image_tokens = int(
        image_inputs["image_grid_thw"][0, 1] * image_inputs["image_grid_thw"][0, 2],
    )

    token_ids = [1, 2] + [config.image_token_id] * num_image_tokens + [3, 4, 5, 6]
    input_ids = torch.tensor([token_ids], dtype=torch.long)

    outputs = model(
        input_ids=input_ids,
        pixel_values=image_inputs["pixel_values"],
        image_grid_thw=image_inputs["image_grid_thw"],
        labels=input_ids.clone(),
    )
    assert torch.isfinite(outputs.loss)
    outputs.loss.backward()

    has_vision_grad = any(
        param.grad is not None and param.grad.abs().sum().item() > 0
        for param in model.model.vision_tower.parameters()
    )
    has_text_grad = any(
        param.grad is not None and param.grad.abs().sum().item() > 0
        for param in model.model.language_model.parameters()
    )
    assert has_vision_grad
    assert has_text_grad
