# NEXUS-RU — собственная русскоязычная языковая модель

**Версия проекта: 0.3.1.** NEXUS-RU — исследовательская decoder-only Transformer-модель, которую мы обучаем с нуля: случайные начальные веса, собственный токенизатор, собственный цикл pretraining и отдельное instruction tuning на диалогах.

**Не используются:** чужие pretrained-веса, готовые языковые модели, Ollama или внешние AI API. Открытые текстовые датасеты разрешено подключать только после проверки их лицензий и условий использования.

> Это ещё не GPT-3 и не обещание такого качества. Конфигурация `gpu_16gb` содержит около 23.6 млн параметров, а `gpu_24gb` — около 30.5 млн. Отдельная `configs/target_1b_architecture.json` описывает архитектурную цель примерно в 1.026 млрд параметров, но НЕ является безопасной для запуска на бесплатном Colab: текущий тренер не поддерживает FSDP/ZeRO или шардирование оптимизатора.

## Что добавлено в v0.3.1

- Контекст 1024 и 2048 токенов в GPU-конфигурациях.
- Multi-head causal Transformer; SDPA attention использует оптимизированное ядро PyTorch там, где оно доступно.
- Gradient checkpointing для снижения расхода VRAM.
- Быстрый Rust-backed byte-level BPE через пакет `tokenizers`; словарь обучается на собственном корпусе и не является предобученной языковой моделью.
- Потоковая обработка shard-файлов и бинарные токены для memory-mapped обучения.
- Реестр источников и скрипты для корпуса русской Википедии.
- Импорт русских ветвей OASST1, проверка и разделение диалогов.
- SFT с маскированием prompt-токенов: loss применяется к ответам ассистента, а не к пользовательским сообщениям.
- Интерактивный терминальный чат после instruction tuning: история диалога, бережное усечение контекста и короткие ответы.
- Небольшой набор из 24 оригинальных русских диалогов для первого SFT smoke-test (не заменяет большой корпус).
- Конфигурации для GPU 16 GB и 24 GB, плюс инструкции для облачного запуска.

## Установка

Нужен Python 3.10+.

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux/macOS:
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

## 1. Подготовка большого русскоязычного корпуса

Источники и лицензии описаны в [`data/SOURCES.md`](data/SOURCES.md). Данные не включаются в Git и должны храниться отдельно.

Первый рекомендованный источник — текстовая сборка русской Википедии. Она большая (карточка датасета указывает примерно 642 млн слов), но её лицензия CC BY-SA 4.0 требует соблюдать условия атрибуции и share-alike. Проверь условия до использования и распространения модели.

```bash
python scripts/download_ruwiki.py --confirm-large-download
python scripts/shard_wikipedia.py
python scripts/audit_corpus.py --input data/raw/wiki_shards/train --output data/corpus_audit.json
python scripts/prepare_data.py \
  --train-input data/raw/wiki_shards/train \
  --val-input data/raw/wiki_shards/val \
  --output data/processed \
  --vocab-size 8192 \
  --backend fast
```

Скачивание требует много дискового пространства. Архив не содержит этот корпус. Скрипт `shard_wikipedia.py` делит статьи по маркеру `<|endoftext|>`, а не случайные куски текста. Для нескольких своих текстовых файлов можно использовать `python scripts/prepare_data.py --input data/raw --vocab-size 2048`.

## 2. Pretraining на случайных весах

В `configs/gpu_16gb.json` и `configs/sft_16gb.json` задано по 3 эпохо-эквивалента. Это бюджет по числу токенов/диалоговых окон, но текущий sampler выбирает окна случайно с возвращением: это не строгий проход по каждому примеру ровно один раз. При указании `epochs` тренер рассчитывает число шагов из размера обучающей выборки.

Для GPU с 16 GB VRAM начни с:

```bash
python -m nexus_ru.train --config configs/gpu_16gb.json --device cuda
```

Для GPU с 24 GB можно проверить:

```bash
python -m nexus_ru.train --config configs/gpu_24gb.json --device cuda
```

Вторая конфигурация использует контекст 2048. Если возникает CUDA out-of-memory, уменьши batch size или block size и пересоздай подготовленные данные с тем же контекстом. Для проверки кода без GPU используй `configs/tiny.json`.

Сохраняются `latest.pt` и `best.pt`. Возобновление pretraining:

```bash
python -m nexus_ru.train --config configs/gpu_16gb.json --device cuda --resume checkpoints-pretrain-16gb/latest.pt
```

## 3. Подготовка и обучение диалогам

В репозитории уже есть небольшой оригинальный набор для первого разговора: `data/dialogue/raw/nexus_starter_ru.jsonl`. Он подходит для проверки, что NEXUS учится отвечать на приветствия и простые вопросы, но не заменяет большой диалоговый корпус.

Подготовь его вместе с другими диалогами:

```bash
python scripts/import_oasst1.py --download
python scripts/prepare_dialogues.py --input data/dialogue/raw
python scripts/pack_sft.py --block-size 1024
```

Для контекста 2048 используй `--block-size 2048`. Размер должен совпадать с моделью базового checkpoint.

Instruction tuning поверх собственной pretraining-модели:

```bash
python -m nexus_ru.sft_train \
  --checkpoint checkpoints-pretrain-16gb/best.pt \
  --config configs/sft_16gb.json \
  --device cuda
```

Для продолжения прерванного SFT запуска используй `--resume checkpoints-sft-16gb/latest.pt` вместо `--checkpoint`. В `data/dialogue/clean/` используется JSONL-формат: каждая строка содержит `messages` — список объектов `role`/`content`. Можно добавлять собственные оригинальные примеры, соблюдая лицензионные и приватные ограничения.

## 4. Чат

Чат сохраняет последние реплики текущей сессии, удаляет старые диалоги целыми парами, если контекст заканчивается, и ограничивает длину ответа. Перед началом общения сначала должны быть готовы pretraining checkpoint, токенизатор и SFT checkpoint.

```bash
python -m nexus_ru.chat --checkpoint checkpoints-sft-16gb/best.pt
```

Команды в чате: `/reset` — очистить историю; `/exit` — выйти.

## 5. Облачный GPU

Инструкция находится в [`cloud/README.md`](cloud/README.md), notebook — в [`cloud/NEXUS-RU_Colab.ipynb`](cloud/NEXUS-RU_Colab.ipynb). GitHub хранит исходники, workflow выполняет тесты, а обучение идёт на отдельной GPU-среде. Бесплатный Colab не гарантирует наличие GPU и может завершить сессию, поэтому сохраняй checkpoint в постоянное хранилище.

## Структура

```text
configs/                  tiny, experiment, GPU и SFT-конфигурации
cloud/                    инструкции и Colab notebook
data/                     реестр источников и пустые папки данных
scripts/                  загрузка, шардирование, подготовка и аудит данных
src/nexus_ru/model.py     Transformer
src/nexus_ru/tokenizer.py Python BPE fallback + fast byte-level BPE
src/nexus_ru/train.py     pretraining
src/nexus_ru/sft_train.py instruction tuning
src/nexus_ru/chat.py      чат
src/nexus_ru/generate.py  продолжение текста
 tests/                   автоматические тесты
```

## Ограничения и честные ожидания

- Набор Википедии — хорошая стартовая база для русского текста, но энциклопедический корпус не научит модель всему и не заменит качественные диалоги, задачи и проверку фактов.
- OASST1 — небольшой стартовый диалоговый корпус, а не масштабный русский instruction dataset.
- Текущая реализация остаётся исследовательской и single-node. Распределённое обучение, rotary positional embeddings, streaming checkpointing и масштабная оценка — следующие задачи.
- GitHub Actions предназначен для тестов, а не для длинного обучения на GPU.
- Не коммить `data/`, token bins, checkpoints, секреты и личные данные.

## Проверка

```bash
pytest -q
```

Проект проходит базовые тесты и локальный CPU smoke-test обоих этапов на маленьком искусственном корпусе. Это проверяет работоспособность кода, но не является обучением финальной модели.
