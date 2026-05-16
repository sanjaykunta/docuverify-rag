from sourceguard_rag.chunking import WordChunker
from sourceguard_rag.models import Document
from sourceguard_rag.retrieval import HybridRetriever


def test_hybrid_retriever_prioritizes_relevant_chunk() -> None:
    documents = [
        Document(
            source="brief.txt",
            text=(
                "Northstar reported 99.93 percent uptime for compute services. "
                "Harbor focused on carbon-free energy procurement."
            ),
        )
    ]
    chunks = WordChunker(chunk_size=8, overlap=0).chunk(documents)
    retriever = HybridRetriever(chunks)

    results = retriever.retrieve("What was Northstar uptime?", top_k=1)

    assert results
    assert "99.93 percent uptime" in results[0].chunk.text


def test_hybrid_retriever_returns_zero_scores_for_no_overlap() -> None:
    chunks = WordChunker(chunk_size=20, overlap=0).chunk(
        [Document(source="brief.txt", text="Cooling intensity improved at Northstar.")]
    )
    retriever = HybridRetriever(chunks)

    result = retriever.retrieve("shareholder dividend policy", top_k=1)[0]

    assert result.score == 0
