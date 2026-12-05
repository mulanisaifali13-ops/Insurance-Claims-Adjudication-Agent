from app.retrieval.hybrid import HybridRetriever, RetrievalFilter, tokenize
from app.retrieval.regulations import domain_allowed


def test_reciprocal_rank_fusion_rewards_presence_in_both_lists():
    scores = HybridRetriever.reciprocal_rank_fusion(dense_ids=["a", "b", "c"], bm25_ids=["b", "d", "a"], k=60)
    assert scores["b"] > scores["a"] > scores["c"]
    assert "d" in scores


def test_filter_restricts_policy_chunks_by_policy_and_loss_date_but_keeps_regulations():
    flt = RetrievalFilter(state="TX", policy_id="TX-PAP-0423", loss_date=20240101)
    policy_2023 = {"state": "TX", "doc_type": "policy", "policy_id": "TX-PAP-0423", "effective_from": 20230401,
                   "effective_to": 99991231}
    assert flt.matches(policy_2023)
    assert not flt.matches({**policy_2023, "policy_id": "TX-PAP-003"})
    assert not RetrievalFilter(state="TX", policy_id="TX-PAP-0423", loss_date=20220101).matches(policy_2023)
    assert flt.matches({"state": "TX", "doc_type": "regulation", "policy_id": ""})
    assert not flt.matches({"state": "FL", "doc_type": "regulation"})
    where = flt.where()
    assert where["$and"][0] == {"state": "TX"}
    assert {"effective_from": {"$lte": 20240101}} in where["$and"][1]["$or"][0]["$and"]


def test_tokenizer_keeps_clause_numbers():
    assert "542.056" in tokenize("Sec. 542.056 the insurer shall")
    assert "the" not in tokenize("the insurer")


def test_regulation_allowlist():
    assert domain_allowed("https://www.insurance.ca.gov/regs", "CA")
    assert domain_allowed("https://govt.westlaw.com/calregs/Document/x", "CA")
    assert not domain_allowed("https://www.random-blog.com/ca-insurance", "CA")
    assert not domain_allowed("https://www.insurance.ca.gov.evil.com/", "CA")
