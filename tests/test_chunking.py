import pytest

from scamshield.rag.chunking import chunk_words, clean_line, load_documents, make_chunks, parse_sections


def test_chunk_words_overlap_and_last_chunk():
    text = " ".join(str(i) for i in range(10))
    chunks = chunk_words(text, chunk_size=4, overlap=1)
    assert chunks[0] == "0 1 2 3" and chunks[1] == "3 4 5 6" and chunks[-1].endswith("9")
    assert len(chunks) == 3


def test_chunk_words_short_and_empty_text():
    assert chunk_words("", 5, 1) == []
    assert chunk_words("only three words", 10, 2) == ["only three words"]


def test_chunk_words_overlap_not_smaller_than_size_still_terminates():
    assert len(chunk_words("a b c d e f", chunk_size=2, overlap=5)) >= 3


def test_clean_line_removes_markdown():
    assert clean_line("## What to do") == "What to do:"
    assert clean_line("- Call your bank") == "Call your bank."


def test_parse_sections():
    s = parse_sections("What it is:\nA fake call.\nWhat to do:\nHang up.\nCall the bank.")
    assert s["What it is"] == ["A fake call."]
    assert len(s["What to do"]) == 2


def test_every_knowledge_base_document_makes_chunks():
    docs = load_documents()
    assert len(docs) >= 10
    chunks = make_chunks(docs, 120, 20)
    assert {d["doc_id"] for d in docs} == {c["doc_id"] for c in chunks}
    assert all(c["text"].startswith(c["title"]) and c["body"] for c in chunks)
    assert len({c["chunk_id"] for c in chunks}) == len(chunks)


def test_empty_knowledge_base_folder(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_documents(tmp_path)
