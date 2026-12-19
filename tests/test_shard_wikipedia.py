from scripts.shard_wikipedia import iter_documents


def test_iter_documents_splits_wikipedia_end_markers(tmp_path):
    source = tmp_path / "wiki.txt"
    source.write_bytes("Статья один<|endoftext|>Статья два<|endoftext|>".encode("utf-8"))
    assert list(iter_documents(source, chunk_size=9)) == ["Статья один".encode("utf-8"), "Статья два".encode("utf-8")]
