# Changelog

## 0.1.0 - 2026-12-30

### Added

- Вынесена полная мультимодальная архитектура Inkling 2 Mini из `huggingface/transformers` в пакет `blom_inkling`:
  - циклический MoE-декодер (`configuration_inkling2_loop.py`, `modeling_inkling2_loop.py`);
  - vision-энкодер (`configuration_inkling2_vision.py`, `modeling_inkling2_vision.py`);
  - препроцессор изображений и мультимодальный процессор (`image_processing_inkling2.py`, `processing_inkling2.py`).
- `Inkling2LoopModel` связан напрямую с локальным `Inkling2VisionModel`, чтобы можно было модифицировать обе ветки внутри репозитория.
- Добавлены `pyproject.toml`, `LICENSE` (Apache 2.0), `README.md` и смоук-тесты обучения с нуля (`tests/test_smoke_multimodal.py`).
