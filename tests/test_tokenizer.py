from nexus_ru.tokenizer import ByteBPETokenizer


def test_bpe_round_trip_russian_and_unicode():
    training_text = "Привет, мир!\nНейросеть учится на русском языке. " * 12
    tokenizer = ByteBPETokenizer.train(training_text, vocab_size=320)
    sample = "Привет, мир! 🌌 Новая строка."
    assert tokenizer.decode(tokenizer.encode(sample)) == sample


def test_unknown_bytes_are_still_encodable():
    tokenizer = ByteBPETokenizer.train("обычный русский текст " * 4, vocab_size=270)
    sample = "漢字🙂"
    assert tokenizer.decode(tokenizer.encode(sample)) == sample


def test_tokenizer_save_load(tmp_path):
    tokenizer = ByteBPETokenizer.train("повторяющийся текст " * 10, vocab_size=300)
    path = tmp_path / "tokenizer.json"
    tokenizer.save(path)
    loaded = ByteBPETokenizer.load(path)
    text = "Проверка токенизатора"
    assert loaded.vocab_size == tokenizer.vocab_size
    assert loaded.encode(text) == tokenizer.encode(text)
    assert loaded.decode(loaded.encode(text)) == text


def test_fast_byte_bpe_round_trip_when_optional_backend_is_installed(tmp_path):
    import pytest

    pytest.importorskip("tokenizers")
    from nexus_ru.tokenizer import FastByteBPETokenizer, load_tokenizer

    source = tmp_path / "training.txt"
    source.write_text(("Привет, мир! Русский текст для обучения токенизатора.\n" * 20), encoding="utf-8")
    tokenizer = FastByteBPETokenizer.train_files([source], vocab_size=320, min_frequency=2)
    destination = tmp_path / "fast-tokenizer.json"
    tokenizer.save(destination)
    loaded = load_tokenizer(destination)
    sample = "Привет, мир! 🌌 Новая строка."
    assert loaded.decode(loaded.encode(sample)) == sample
