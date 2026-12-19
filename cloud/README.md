# Обучение NEXUS-RU на облачной GPU

## Важное про ресурсы

GitHub хранит код, manifests и конфигурации. Обычные GitHub Actions запускают тесты на CI runner и не предоставляют постоянный GPU для многодневного обучения. Checkpoint-файлы и корпуса не коммитятся в Git.

Для первого эксперимента можно открыть Google Colab и выбрать Runtime → Change runtime type → GPU. GPU в бесплатных сессиях не гарантирован, тип оборудования и лимиты меняются, а бесплатная сессия может завершиться максимум примерно через 12 часов. Поэтому сохраняй checkpoint в постоянное хранилище после каждого evaluation.

Для длинных запусков понадобится отдельная GPU-машина. Перед использованием любого платного облака проверь условия, стоимость, хранение данных и попроси взрослого помочь с оплатой и лимитами. Не оставляй сервер запущенным без необходимости.

## Проверка GPU

```bash
nvidia-smi
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

## Первый запуск: этап pretraining

Из корня репозитория:

```bash
pip install -r requirements.txt
pip install -e .
python scripts/download_ruwiki.py --confirm-large-download
python scripts/shard_wikipedia.py --input data/raw/ruwiki_full.txt
python scripts/prepare_data.py \
  --train-input data/raw/wiki_shards/train \
  --val-input data/raw/wiki_shards/val \
  --output data/processed \
  --vocab-size 8192 \
  --backend fast
python -m nexus_ru.train --config configs/gpu_16gb.json --device cuda
```

Для бесплатной GPU-сессии используй только небольшой профиль `configs/gpu_16gb.json` (около 23.6 млн параметров) и сначала проверь, что GPU доступна. В конфигурации заданы 3 эпохо-эквивалента; это расчёт бюджета шагов, а не точный проход без повторов. **Не запускай `configs/target_1b_architecture.json` на бесплатном Colab**: это только описание целевой архитектуры примерно 1.026 млрд параметров, текущий тренер не поддерживает шардирование и такой запуск не поместится в типичную бесплатную GPU-сессию. Для GPU 24 GB можно испытать `configs/gpu_24gb.json`; при нехватке памяти уменьши `batch_size` или `block_size`, а затем заново подготовь dataset SFT с тем же `block_size`.

## Второй запуск: instruction tuning

```bash
python scripts/import_oasst1.py --download
python scripts/prepare_dialogues.py
python scripts/pack_sft.py --block-size 1024
python -m nexus_ru.sft_train \
  --checkpoint checkpoints-pretrain-16gb/best.pt \
  --config configs/sft_16gb.json \
  --device cuda
python -m nexus_ru.chat --checkpoint checkpoints-sft-16gb/best.pt
```

`block-size` при упаковке диалогов должен совпадать с контекстом модели и базового checkpoint. Если pretraining обучался с 2048, используй `--block-size 2048` и `configs/sft_24gb.json`.

## Возобновление и сохранение

- После каждого evaluation появляются `latest.pt` и `best.pt`.
- Для продолжения pretraining передай `--resume checkpoints-pretrain-16gb/latest.pt` в `nexus_ru.train`.
- Скопируй `checkpoints/`, `checkpoints-pretrain-*` и `checkpoints-sft-*` на постоянное хранилище до завершения облачной сессии.
- Не загружай веса и датасеты в публичный GitHub. Используй приватное хранилище с доступом только для себя.

## Границы этого плана

Эти конфиги запускают исследовательскую модель умеренного размера. Они не обещают качество GPT-3: для этого потребуются существенно больший корпус, гораздо больше параметров, распределённое обучение и систематическая оценка. Начни с короткого пробного запуска на небольшом подмножестве, проверь снижение validation loss и только затем планируй длительное обучение.
