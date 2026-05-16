from __future__ import annotations

from dataclasses import dataclass

from docuverify_rag.llm import LLMProvider
from docuverify_rag.models import RetrievalResult, VerificationReport
from docuverify_rag.text import split_sentences, tokenize


@dataclass(frozen=True)
class DraftAnswer:
    text: str
    citations: list[str]


class RelevanceAgent:
    def classify(self, question: str, retrievals: list[RetrievalResult]) -> str:
        if not retrievals:
            return "NO_MATCH"

        top = retrievals[0]
        overlap = _token_overlap(question, top.chunk.text)
        if top.score >= 0.35 and overlap >= 0.35:
            return "CAN_ANSWER"
        if top.score >= 0.28 and overlap >= 0.2:
            return "PARTIAL"
        return "NO_MATCH"


class ResearchAgent:
    def __init__(self, llm_provider: LLMProvider | None = None) -> None:
        self.llm_provider = llm_provider
        self.last_provider_error: str | None = None

    def draft(self, question: str, retrievals: list[RetrievalResult], *, max_sentences: int = 4) -> DraftAnswer:
        self.last_provider_error = None
        if self.llm_provider and retrievals:
            try:
                generated = self.llm_provider.synthesize(question, retrievals)
                citations = sorted({citation for sentence in split_sentences(generated) for citation in _extract_citations(sentence)})
                if generated and citations:
                    return DraftAnswer(text=generated, citations=citations)
            except RuntimeError as exc:
                self.last_provider_error = str(exc)

        question_terms = set(tokenize(question))
        candidates: list[tuple[float, str, str]] = []

        for retrieval in retrievals:
            for sentence in split_sentences(retrieval.chunk.text):
                sentence_terms = set(tokenize(sentence))
                if not sentence_terms:
                    continue
                lexical = len(question_terms & sentence_terms) / max(len(question_terms), 1)
                score = retrieval.score + lexical
                candidates.append((score, sentence, retrieval.chunk.citation))

        selected: list[tuple[str, str]] = []
        seen_sentences: set[str] = set()
        for _, sentence, citation in sorted(candidates, key=lambda item: item[0], reverse=True):
            normalized = sentence.lower()
            if normalized in seen_sentences:
                continue
            selected.append((sentence, citation))
            seen_sentences.add(normalized)
            if len(selected) >= max_sentences:
                break

        if not selected:
            return DraftAnswer(
                text="I could not find enough grounded evidence in the provided documents to answer this question.",
                citations=[],
            )

        answer = " ".join(_with_citation(sentence, citation) for sentence, citation in selected)
        citations = sorted({citation for _, citation in selected})
        return DraftAnswer(text=answer, citations=citations)


class VerificationAgent:
    def verify(self, draft: DraftAnswer, retrievals: list[RetrievalResult]) -> VerificationReport:
        evidence_by_citation = {result.chunk.citation: result.chunk.text for result in retrievals}
        unsupported: list[str] = []
        notes: list[str] = []

        for sentence in split_sentences(draft.text):
            citations = _extract_citations(sentence)
            claim = _strip_citations(sentence)
            if not claim:
                continue
            if not citations:
                unsupported.append(claim)
                notes.append("Claim has no citation.")
                continue
            if not any(_claim_supported(claim, evidence_by_citation.get(citation, "")) for citation in citations):
                unsupported.append(claim)
                notes.append(f"Claim is weakly supported by citations: {', '.join(citations)}")

        claim_count = max(len(split_sentences(draft.text)), 1)
        confidence = max(0.0, 1.0 - len(unsupported) / claim_count)
        return VerificationReport(
            supported=not unsupported,
            confidence=round(confidence, 2),
            unsupported_claims=unsupported,
            notes=notes,
        )


class SelfCorrectionAgent:
    def correct(self, draft: DraftAnswer, report: VerificationReport) -> DraftAnswer:
        if report.supported:
            return draft

        unsupported = {claim.lower() for claim in report.unsupported_claims}
        kept: list[str] = []
        for sentence in split_sentences(draft.text):
            claim = _strip_citations(sentence).lower()
            if claim and claim not in unsupported:
                kept.append(sentence)

        if not kept:
            return DraftAnswer(
                text="I found related passages, but the verification step could not support a reliable answer.",
                citations=[],
            )

        citations = sorted({citation for sentence in kept for citation in _extract_citations(sentence)})
        return DraftAnswer(text=" ".join(kept), citations=citations)


def _token_overlap(left: str, right: str) -> float:
    left_tokens = set(tokenize(left))
    right_tokens = set(tokenize(right))
    if not left_tokens:
        return 0.0
    return len(left_tokens & right_tokens) / len(left_tokens)


def _claim_supported(claim: str, evidence: str) -> bool:
    claim_tokens = set(tokenize(claim))
    evidence_tokens = set(tokenize(evidence))
    if not claim_tokens or not evidence_tokens:
        return False
    overlap = len(claim_tokens & evidence_tokens) / len(claim_tokens)
    numbers_in_claim = {token for token in claim_tokens if any(char.isdigit() for char in token)}
    numbers_in_evidence = {token for token in evidence_tokens if any(char.isdigit() for char in token)}
    numbers_match = numbers_in_claim <= numbers_in_evidence
    return overlap >= 0.55 and numbers_match


def _extract_citations(sentence: str) -> list[str]:
    citations: list[str] = []
    parts = sentence.split("[")
    for part in parts[1:]:
        citation = part.split("]", 1)[0].strip()
        if citation:
            citations.append(citation)
    return citations


def _with_citation(sentence: str, citation: str) -> str:
    body = sentence.rstrip()
    punctuation = "."
    if body and body[-1] in ".!?":
        punctuation = body[-1]
        body = body[:-1].rstrip()
    return f"{body} [{citation}]{punctuation}"


def _strip_citations(sentence: str) -> str:
    cleaned: list[str] = []
    skip = False
    for char in sentence:
        if char == "[":
            skip = True
            continue
        if char == "]":
            skip = False
            continue
        if not skip:
            cleaned.append(char)
    return " ".join("".join(cleaned).split())
