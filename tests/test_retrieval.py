from docuverify_rag.chunking import LangChainChunker
from docuverify_rag.models import Document
from docuverify_rag.retrieval import HybridRetriever
from tests.fakes import FakeEmbeddings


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
    chunks = LangChainChunker(chunk_size=120, overlap=0).chunk(documents)
    embeddings = FakeEmbeddings.from_texts([chunk.text for chunk in chunks])
    retriever = HybridRetriever(chunks, embeddings=embeddings)

    results = retriever.retrieve("What was Northstar uptime?", top_k=1)

    assert results
    assert "99.93 percent uptime" in results[0].chunk.text
    assert retriever.embedding_model == "test:embeddings"


def test_hybrid_retriever_returns_zero_scores_for_no_overlap() -> None:
    chunks = LangChainChunker(chunk_size=120, overlap=0).chunk(
        [Document(source="brief.txt", text="Cooling intensity improved at Northstar.")]
    )
    embeddings = FakeEmbeddings.from_texts([chunk.text for chunk in chunks])
    retriever = HybridRetriever(chunks, embeddings=embeddings)

    results = retriever.retrieve("shareholder dividend policy", top_k=1)

    assert results == []


def test_hybrid_retriever_reports_embedding_provider_name() -> None:
    chunks = LangChainChunker(chunk_size=120, overlap=0).chunk(
        [Document(source="brief.txt", text="OpenAI embeddings improve semantic document search.")]
    )
    embeddings = FakeEmbeddings.from_texts([chunk.text for chunk in chunks])
    embeddings.name = "openai:text-embedding-3-small"
    retriever = HybridRetriever(chunks, embeddings=embeddings)

    results = retriever.retrieve("semantic search", top_k=1)

    assert results
    assert retriever.embedding_model == "openai:text-embedding-3-small"
