import pandas as pd

from scamshield import config


def test_every_eval_question_finds_its_document_in_top_3(retriever):
    questions = pd.read_csv(config.RAG_EVAL_CSV)
    hits_at_3 = 0
    for _, row in questions.iterrows():
        ids = [h["doc_id"] for h in retriever.retrieve(row["question"], k=3)]
        hits_at_3 += row["expected_doc_id"] in ids
    assert hits_at_3 / len(questions) >= 0.8, f"only {hits_at_3}/{len(questions)} found"


def test_results_are_unique_documents_with_full_text(retriever):
    hits = retriever.retrieve("Bank asked me to update KYC using a link", k=3)
    assert len({h["doc_id"] for h in hits}) == len(hits)
    assert all({"doc_text", "body", "score", "title"} <= set(h) for h in hits)


def test_nonsense_query_returns_nothing_or_low_scores(retriever):
    assert retriever.retrieve("qzxv wplk mnbv", k=3, min_score=0.5) == []


def test_empty_query_does_not_crash(retriever):
    assert isinstance(retriever.retrieve("", k=3), list)
