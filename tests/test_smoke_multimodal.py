"""Smoke tests for from-scratch initialization and forward/backward passes."""

import torch

from blom_inkling import (
    Inkling2ImageProcessor,
    Inkling2LoopConfig,
    Inkling2LoopForCausalLM,
    Inkling2LoopForConditionalGeneration,
    Inkling2LoopTextConfig,
    Inkling2VisionConfig,
)

IMAGE_TOKEN_ID = 250


def build_tiny_text_config() -> Inkling2LoopTextConfig:
    """Create a small looped MoE text config for fast CPU smoke tests."""
    return Inkling2LoopTextConfig(
        vocab_size=256,
        unpadded_vocab_size=252,
        hidden_size=64,
        num_hidden_layers=8,
        n_layers_per_attn_res_block=2,
        loop_layer_index_start=2,
        loop_layer_index_end=6,
        loop_num_passes=3,
        loop_gate_rank=16,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        swa_num_attention_heads=4,
        swa_num_key_value_heads=2,
        swa_head_dim=16,
        sliding_window_size=16,
        d_rel=8,
        rel_extent=16,
        max_position_embeddings=64,
        conv_kernel_size=4,
        n_routed_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        use_cache=False,
    )


def build_tiny_vision_config(text_hidden_size: int) -> Inkling2VisionConfig:
    """Create a small vision encoder config matching the text hidden size."""
    return Inkling2VisionConfig(
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        patch_size=4,
        spatial_merge_size=2,
        posemb_grid_size=4,
        projection_hidden_dim=64,
        text_hidden_size=text_hidden_size,
        rope_parameters={"rope_type": "axial", "rope_theta": 10000.0},
    )


def build_tiny_multimodal_config() -> Inkling2LoopConfig:
    """Create a small full multimodal Inkling2Loop config."""
    text_config = build_tiny_text_config()
    vision_config = build_tiny_vision_config(text_config.hidden_size)
    return Inkling2LoopConfig(
        text_config=text_config,
        vision_config=vision_config,
        image_token_id=IMAGE_TOKEN_ID,
    )


def assert_gradients_finite(model: torch.nn.Module, required_substrings: tuple[str, ...]) -> None:
    """Verify gradients exist and are finite for key architectural components."""
    matched = {key: False for key in required_substrings}
    for name, param in model.named_parameters():
        if param.grad is None:
            continue
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient in {name}"
        for key in required_substrings:
            if key in name:
                matched[key] = True
    for key, found in matched.items():
        assert found, f"Expected gradients for parameter group matching '{key}'"


def test_text_causal_lm_from_scratch_forward_backward() -> None:
    """Verify text-only looped MoE causal LM trains end-to-end from scratch."""
    torch.manual_seed(0)
    config = build_tiny_text_config()
    model = Inkling2LoopForCausalLM(config)
    model.train()

    input_ids = torch.randint(0, config.unpadded_vocab_size - 5, (2, 10))
    outputs = model(input_ids=input_ids, labels=input_ids)

    assert outputs.loss is not None
    assert torch.isfinite(outputs.loss)
    assert outputs.logits.shape == (2, 10, config.unpadded_vocab_size)

    outputs.loss.backward()
    assert_gradients_finite(
        model,
        ("embed_tokens", "q_message_gate", "mlp.experts.gate_up_proj", "lm_head"),
    )


def test_multimodal_from_scratch_forward_backward() -> None:
    """Verify full multimodal model (vision + looped MoE text) trains end-to-end."""
    torch.manual_seed(0)
    config = build_tiny_multimodal_config()
    model = Inkling2LoopForConditionalGeneration(config)
    model.train()

    tile_side = config.vision_config.patch_size * config.vision_config.spatial_merge_size
    image_processor = Inkling2ImageProcessor(size={"height": tile_side, "width": tile_side})
    synthetic_image = torch.randint(0, 255, (3, tile_side * 2, tile_side * 2), dtype=torch.uint8)
    image_inputs = image_processor(images=synthetic_image, return_tensors="pt")

    num_image_tokens = int(image_inputs["image_grid_thw"].prod().item())
    input_ids = torch.randint(0, config.text_config.unpadded_vocab_size - 10, (1, num_image_tokens + 6))
    input_ids[0, 1 : 1 + num_image_tokens] = config.image_token_id

    outputs = model(
        input_ids=input_ids,
        pixel_values=image_inputs["pixel_values"],
        image_grid_thw=image_inputs["image_grid_thw"],
        labels=input_ids,
    )

    assert outputs.loss is not None
    assert torch.isfinite(outputs.loss)
    assert outputs.logits.shape == (1, num_image_tokens + 6, config.text_config.unpadded_vocab_size)

    outputs.loss.backward()
    assert_gradients_finite(
        model,
        ("vision_tower.embeddings", "vision_tower.merger", "q_message_gate", "mlp.experts.down_proj"),
    )
