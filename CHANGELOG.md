# Changelog

## 0.2.0 - 2026-12-30

### Added

- Добавлен модуль фабрик конфигураций `src/blom_inkling/presets.py`:
  - `build_inkling2_loop_0_1b_config` — пресет ~0.1B (100.9M параметров) для смоук-тестов и отладки обучения;
  - `build_inkling2_loop_2b_config` — пресет ~2.1B параметров с выбором vision-энкодера (`vision_preset="compact"` 95M или `"full"` 302M);
  - `build_preset_config` — единая точка входа по имени пресета (`0.1b`, `2b`, `2b_compact`, `2b_full`).
- Добавлены unit-тесты фабрик конфигов `tests/test_presets.py` (проверка числа параметров на `meta`-устройстве, структурных инвариантов, валидации аргументов и end-to-end forward/backward для `0.1b`).

## 0.1.0 - 2026-12-30

### Added

- Вынесена полная мультимодальная архитектура Inkling 2 Mini из `huggingface/transformers` в пакет `blom_inkling`:
  - циклический MoE-декодер (`configuration_inkling2_loop.py`, `modeling_inkling2_loop.py`);
  - vision-энкодер (`configuration_inkling2_vision.py`, `modeling_inkling2_vision.py`);
  - препроцессор изображений и мультимодальный процессор (`image_processing_inkling2.py`, `processing_inkling2.py`).
- `Inkling2LoopModel` связан напрямую с локальным `Inkling2VisionModel`, чтобы можно было модифицировать обе ветки внутри репозитория.
- Добавлены `pyproject.toml`, `LICENSE` (Apache 2.0), `README.md` и смоук-тесты обучения с нуля (`tests/test_smoke_multimodal.py`).
