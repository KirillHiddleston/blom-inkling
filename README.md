# blom-inkling

Вынесенная мультимодальная архитектура **Inkling 2 Mini** (`inkling2_loop` + `inkling2_vision`) для исследований, архитектурных модификаций и обучения с нуля.

Исходный код архитектуры основан на реализации в [huggingface/transformers](https://github.com/huggingface/transformers/tree/main/src/transformers/models/inkling2_loop) (лицензия Apache 2.0) и адаптирован в виде отдельного пакета с локальным vision-энкодером.

## Структура

- `src/blom_inkling/configuration_inkling2_loop.py` — конфигурации `Inkling2LoopTextConfig` и `Inkling2LoopConfig`.
- `src/blom_inkling/modeling_inkling2_loop.py` — циклический MoE-декодер (`Inkling2LoopTextModel`, `Inkling2LoopForCausalLM`), мультимодальная модель (`Inkling2LoopModel`, `Inkling2LoopForConditionalGeneration`), `Inkling2LoopMessageGate`, Attention Residuals, гибридный attention, короткие свёртки и MoE-роутер.
- `src/blom_inkling/configuration_inkling2_vision.py` — конфигурация `Inkling2VisionConfig`.
- `src/blom_inkling/modeling_inkling2_vision.py` — vision-энкодер `Inkling2VisionModel` с 2D axial RoPE, патч-эмбеддингами и 2x2 merger-проектором.
- `src/blom_inkling/image_processing_inkling2.py` — препроцессор изображений `Inkling2ImageProcessor`.
- `src/blom_inkling/processing_inkling2.py` — мультимодальный процессор `Inkling2Processor`.
- `src/blom_inkling/presets.py` — фабрики конфигураций (`0.1b`, `2b`, `2b_compact`, `2b_full`).
- `tests/test_smoke_multimodal.py` — смоук-тесты инициализации с нуля, forward/backward проходов для текстовой и мультимодальной моделей и препроцессинга изображений.
- `tests/test_presets.py` — unit-тесты фабрик конфигураций `0.1b` и `2b`.

## Пресеты конфигураций

```python
from blom_inkling import (
    Inkling2LoopForConditionalGeneration,
    build_inkling2_loop_0_1b_config,
    build_inkling2_loop_2b_config,
    build_preset_config,
)

# Смоук-тест и отладка (~100.9M параметров)
cfg_01b = build_inkling2_loop_0_1b_config()

# Основной пресет ~2.1B (compact ViT 95M или full ViT 302M)
cfg_2b_compact = build_inkling2_loop_2b_config(vision_preset="compact")
cfg_2b_full = build_preset_config("2b_full")

model = Inkling2LoopForConditionalGeneration(cfg_01b)
```

## Установка и проверка

```bash
pip install -e ".[dev]"
pytest
```

## Быстрый старт (инициализация с нуля)

```python
import torch

from blom_inkling import (
    Inkling2LoopConfig,
    Inkling2LoopForConditionalGeneration,
    Inkling2LoopTextConfig,
    Inkling2VisionConfig,
)

text_config = Inkling2LoopTextConfig(
    vocab_size=512,
    unpadded_vocab_size=500,
    hidden_size=128,
    num_hidden_layers=8,
    n_layers_per_attn_res_block=2,
    loop_layer_index_start=2,
    loop_layer_index_end=6,
    loop_num_passes=3,
    loop_gate_rank=16,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=32,
    swa_num_attention_heads=4,
    swa_num_key_value_heads=2,
    swa_head_dim=32,
    n_routed_experts=8,
    num_experts_per_tok=2,
    moe_intermediate_size=64,
)
vision_config = Inkling2VisionConfig(
    hidden_size=64,
    num_hidden_layers=2,
    num_attention_heads=4,
    patch_size=8,
    spatial_merge_size=2,
    posemb_grid_size=4,
    projection_hidden_dim=128,
    text_hidden_size=128,
)
config = Inkling2LoopConfig(
    text_config=text_config,
    vision_config=vision_config,
    image_token_id=499,
)

model = Inkling2LoopForConditionalGeneration(config)
```

## Лицензия

Apache 2.0 (см. файл `LICENSE`).
