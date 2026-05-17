from __future__ import annotations

import argparse
import json

from docuverify_rag.pipeline import DocuVerifyPipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Ask document-grounded questions with DocuVerify.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    ask = subparsers.add_parser("ask", help="Ask a question over one or more documents.")
    ask.add_argument("question", help="Question to answer.")
    ask.add_argument("documents", nargs="+", help="Document paths: txt, md, pdf, or docx.")
    ask.add_argument("--top-k", type=int, default=5, help="Number of chunks to retrieve.")
    ask.add_argument("--no-llm", action="store_true", help="Use local extractive answers even when Gemini is configured.")
    ask.add_argument("--json", action="store_true", help="Return machine-readable JSON.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "ask":
        pipeline = DocuVerifyPipeline.from_files(args.documents, top_k=args.top_k, use_llm=not args.no_llm)
        answer = pipeline.ask(args.question)
        if args.json:
            print(
                json.dumps(
                    {
                        "question": answer.question,
                        "answer": answer.answer,
                        "relevance": answer.relevance,
                        "agent_framework": answer.agent_framework,
                        "model": answer.model,
                        "embedding_model": answer.embedding_model,
                        "provider_error": answer.provider_error,
                        "citations": answer.citations,
                        "supported": answer.verification.supported,
                        "confidence": answer.verification.confidence,
                        "unsupported_claims": answer.verification.unsupported_claims,
                    },
                    indent=2,
                )
            )
            return

        print(f"Question: {answer.question}\n")
        print(f"Answer:\n{answer.answer}\n")
        print(f"Relevance: {answer.relevance}")
        print(f"Agents: {answer.agent_framework}")
        print(f"Model: {answer.model}")
        print(f"Embeddings: {answer.embedding_model}")
        if answer.provider_error:
            print("Provider warning: Gemini failed, so DocuVerify used local extraction.")
        print(f"Supported: {answer.verification.supported}")
        print(f"Confidence: {answer.verification.confidence}")
        if answer.citations:
            print("Citations:")
            for citation in answer.citations:
                print(f"- {citation}")


if __name__ == "__main__":
    main()
