from dataclasses import dataclass


@dataclass(frozen=True)
class RagasReport:
    available: bool
    reason: str
    metrics: dict[str, float]


def run_ragas_smoke(records: list[dict]) -> RagasReport:
    try:
        import ragas  # noqa: F401
    except Exception as exc:
        return RagasReport(
            available=False,
            reason=f"Ragas unavailable: {type(exc).__name__}",
            metrics={},
        )

    if not records:
        return RagasReport(
            available=False,
            reason="No evaluation records supplied",
            metrics={},
        )

    return RagasReport(
        available=True,
        reason="Ragas package installed; live judge metrics require an evaluation run.",
        metrics={},
    )


def run_ragas_live(
    records: list[dict],
    *,
    judge_model: str = "openai/gpt-oss-20b",
    embedding_model: str = "BAAI/bge-base-en-v1.5",
) -> RagasReport:
    """Run live Ragas evaluation using a Groq judge model and local HuggingFace embeddings."""
    try:
        from langchain_groq import ChatGroq
        from langchain_huggingface import HuggingFaceEmbeddings
        from ragas import EvaluationDataset, RunConfig, SingleTurnSample, evaluate
        from ragas.embeddings import LangchainEmbeddingsWrapper
        from ragas.llms import LangchainLLMWrapper
        from ragas.metrics import (
            Faithfulness,
            LLMContextPrecisionWithoutReference,
            LLMContextRecall,
            ResponseRelevancy,
        )
    except Exception as exc:
        return RagasReport(
            available=False,
            reason=f"Ragas live dependencies unavailable: {type(exc).__name__}: {exc}",
            metrics={},
        )

    if not records:
        return RagasReport(
            available=False,
            reason="No evaluation records supplied",
            metrics={},
        )

    samples = [
        SingleTurnSample(
            user_input=record["question"],
            response=record["answer"],
            retrieved_contexts=record["contexts"],
            reference=record.get("reference", record["answer"]),
        )
        for record in records
    ]
    dataset = EvaluationDataset(samples=samples)

    judge_llm = LangchainLLMWrapper(ChatGroq(model=judge_model, temperature=0))
    embeddings = LangchainEmbeddingsWrapper(HuggingFaceEmbeddings(model_name=embedding_model))

    metrics_list = [
        Faithfulness(llm=judge_llm),
        LLMContextPrecisionWithoutReference(llm=judge_llm),
        LLMContextRecall(llm=judge_llm),
        ResponseRelevancy(llm=judge_llm, embeddings=embeddings, strictness=1),
    ]

    result = evaluate(
        dataset=dataset,
        metrics=metrics_list,
        run_config=RunConfig(max_workers=1, timeout=120, max_retries=6),
    )
    df = result.to_pandas()
    numeric_cols = df.select_dtypes(include="number").columns
    aggregated = {
        col: round(float(df[col].dropna().mean()), 4)
        for col in numeric_cols
        if not df[col].dropna().empty
    }

    return RagasReport(
        available=True,
        reason=f"Live Ragas evaluation completed with judge={judge_model} on {len(samples)} sample(s).",
        metrics=aggregated,
    )
