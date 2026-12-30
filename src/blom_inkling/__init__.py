"""Standalone multimodal Inkling 2 Mini (inkling2_loop + inkling2_vision) architecture."""

from .configuration_inkling2_loop import Inkling2LoopConfig, Inkling2LoopTextConfig
from .configuration_inkling2_vision import Inkling2VisionConfig
from .image_processing_inkling2 import Inkling2ImageProcessor
from .modeling_inkling2_loop import (
    Inkling2LoopForCausalLM,
    Inkling2LoopForConditionalGeneration,
    Inkling2LoopModel,
    Inkling2LoopPreTrainedModel,
    Inkling2LoopTextModel,
)
from .modeling_inkling2_vision import Inkling2VisionModel, Inkling2VisionPreTrainedModel
from .presets import (
    PRESET_BUILDERS,
    build_inkling2_loop_0_1b_config,
    build_inkling2_loop_2b_config,
    build_preset_config,
)
from .processing_inkling2 import Inkling2Processor

__all__ = [
    "Inkling2ImageProcessor",
    "Inkling2LoopConfig",
    "Inkling2LoopForCausalLM",
    "Inkling2LoopForConditionalGeneration",
    "Inkling2LoopModel",
    "Inkling2LoopPreTrainedModel",
    "Inkling2LoopTextConfig",
    "Inkling2LoopTextModel",
    "Inkling2Processor",
    "Inkling2VisionConfig",
    "Inkling2VisionModel",
    "Inkling2VisionPreTrainedModel",
    "PRESET_BUILDERS",
    "build_inkling2_loop_0_1b_config",
    "build_inkling2_loop_2b_config",
    "build_preset_config",
]
