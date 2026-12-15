"""Modular LLM answer generation with strict document grounding, token tracking, and fallback."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import httpx

from backend.models import ContentType, RetrievedContext
from utils.config import Settings
from utils.logger import get_logger

logger = get_logger(__name__)

# Approximate per-1M token pricing (USD) for cost estimation
_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.0-flash": (0.10, 0.40),
}

_SYSTEM_PROMPT = """You are a precise Multimodal Document Intelligence assistant.
Answer the user's question strictly using ONLY the retrieved document excerpts, extracted tables, chart/image descriptions, and verified Pandas calculations below.

Strict Rules:
1. Ground every factual claim and number in the provided context. NEVER invent, extrapolate, or guess numerical values.
2. When a verified Pandas table calculation is provided, use its exact numbers and formula.
3. Cite the source document name and PDF page number inline for every key fact, e.g. (acme_annual_financial_report_2024.pdf, Page 1).
4. If the provided context does not contain enough information to answer the question reliably, explicitly state: "The uploaded documents do not contain sufficient information to answer this question."
5. Keep the answer clear, concise, and well-structured."""


@dataclass
class GenerationResult:
    answer: str
    model_used: str
    provider_used: str
    token_usage: dict[str, int] = field(default_factory=dict)
    estimated_cost_usd: float | None = None
    grounded: bool = True


def _estimate_cost(model_name: str, prompt_tokens: int, completion_tokens: int) -> float | None:
    for key, (in_price, out_price) in _PRICING_PER_1M.items():
        if key in model_name.lower():
            cost = (prompt_tokens * in_price + completion_tokens * out_price) / 1_000_000.0
            return round(cost, 6)
    return None


def _format_context_prompt(
    question: str,
    contexts: list[RetrievedContext],
    pandas_calc: dict[str, Any] | None,
    chat_history: list[dict[str, str]] | None = None,
) -> str:
    sections: list[str] = []

    if chat_history:
        recent = chat_history[-4:]
        hist_lines = [f"{m.get('role', 'user').upper()}: {m.get('content', '')}" for m in recent]
        sections.append("CONVERSATION HISTORY:\n" + "\n".join(hist_lines))

    if pandas_calc:
        sections.append(
            "VERIFIED PANDAS TABLE CALCULATION:\n"
            f"- Source: {pandas_calc['doc_name']} (Page {pandas_calc['page_number']}, Table {pandas_calc['table_id']})\n"
            f"- Operation: {pandas_calc['operation']}\n"
            f"- Result: {pandas_calc['summary']}\n"
            f"- Formula: {pandas_calc['formula']}"
        )

    ctx_blocks: list[str] = []
    for idx, ctx in enumerate(contexts, start=1):
        ctx_blocks.append(
            f"[Source {idx}] Document: {ctx.doc_name} | Page: {ctx.page_number} | "
            f"Type: {ctx.content_type.value} | Similarity: {ctx.score:.3f}\n"
            f"{ctx.content}"
        )

    sections.append("RETRIEVED DOCUMENT CONTEXTS:\n" + ("\n\n---\n\n".join(ctx_blocks) if ctx_blocks else "None"))
    sections.append(f"USER QUESTION:\n{question}")
    return "\n\n".join(sections)


class BaseAnswerProvider(ABC):
    """Abstract interface for answer generation."""

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Human-readable identifier."""

    @abstractmethod
    def generate(
        self,
        question: str,
        contexts: list[RetrievedContext],
        pandas_calc: dict[str, Any] | None = None,
        chat_history: list[dict[str, str]] | None = None,
    ) -> GenerationResult:
        """Generate a grounded answer from retrieved context."""


class OpenAIAnswerProvider(BaseAnswerProvider):
    def __init__(self, api_key: str, model: str = "gpt-4o-mini") -> None:
        from openai import OpenAI

        self.client = OpenAI(api_key=api_key)
        self.model = model

    @property
    def provider_name(self) -> str:
        return "openai"

    def generate(
        self,
        question: str,
        contexts: list[RetrievedContext],
        pandas_calc: dict[str, Any] | None = None,
        chat_history: list[dict[str, str]] | None = None,
    ) -> GenerationResult:
        user_prompt = _format_context_prompt(question, contexts, pandas_calc, chat_history)
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.1,
            max_tokens=800,
        )
        answer = (resp.choices[0].message.content or "").strip()
        usage_obj = getattr(resp, "usage", None)
        usage: dict[str, int] = {}
        cost: float | None = None
        if usage_obj is not None:
            p_tok = int(getattr(usage_obj, "prompt_tokens", 0) or 0)
            c_tok = int(getattr(usage_obj, "completion_tokens", 0) or 0)
            usage = {"prompt_tokens": p_tok, "completion_tokens": c_tok, "total_tokens": p_tok + c_tok}
            cost = _estimate_cost(self.model, p_tok, c_tok)
        return GenerationResult(
            answer=answer,
            model_used=self.model,
            provider_used=self.provider_name,
            token_usage=usage,
            estimated_cost_usd=cost,
            grounded=True,
        )


class GeminiAnswerProvider(BaseAnswerProvider):
    def __init__(self, api_key: str, model: str = "gemini-2.5-flash") -> None:
        from google import genai
        from google.genai import types

        self.client = genai.Client(api_key=api_key)
        self.types = types
        self.model = model

    @property
    def provider_name(self) -> str:
        return "gemini"

    def generate(
        self,
        question: str,
        contexts: list[RetrievedContext],
        pandas_calc: dict[str, Any] | None = None,
        chat_history: list[dict[str, str]] | None = None,
    ) -> GenerationResult:
        user_prompt = _format_context_prompt(question, contexts, pandas_calc, chat_history)
        resp = self.client.models.generate_content(
            model=self.model,
            contents=user_prompt,
            config=self.types.GenerateContentConfig(
                system_instruction=_SYSTEM_PROMPT,
                temperature=0.1,
                max_output_tokens=800,
            ),
        )
        answer = (getattr(resp, "text", "") or "").strip()
        usage_meta = getattr(resp, "usage_metadata", None)
        usage: dict[str, int] = {}
        cost: float | None = None
        if usage_meta is not None:
            p_tok = int(getattr(usage_meta, "prompt_token_count", 0) or 0)
            c_tok = int(getattr(usage_meta, "candidates_token_count", 0) or 0)
            usage = {"prompt_tokens": p_tok, "completion_tokens": c_tok, "total_tokens": p_tok + c_tok}
            cost = _estimate_cost(self.model, p_tok, c_tok)
        return GenerationResult(
            answer=answer,
            model_used=self.model,
            provider_used=self.provider_name,
            token_usage=usage,
            estimated_cost_usd=cost,
            grounded=True,
        )


class OllamaAnswerProvider(BaseAnswerProvider):
    def __init__(self, base_url: str = "http://localhost:11434", model: str = "llama3.1") -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model

    @property
    def provider_name(self) -> str:
        return "ollama"

    def generate(
        self,
        question: str,
        contexts: list[RetrievedContext],
        pandas_calc: dict[str, Any] | None = None,
        chat_history: list[dict[str, str]] | None = None,
    ) -> GenerationResult:
        user_prompt = _format_context_prompt(question, contexts, pandas_calc, chat_history)
        resp = httpx.post(
            f"{self.base_url}/api/chat",
            json={
                "model": self.model,
                "messages": [
                    {"role": "system", "content": _SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                "stream": False,
            },
            timeout=90.0,
        )
        resp.raise_for_status()
        data = resp.json()
        answer = (data.get("message", {}).get("content", "") or "").strip()
        p_tok = int(data.get("prompt_eval_count", 0) or 0)
        c_tok = int(data.get("eval_count", 0) or 0)
        return GenerationResult(
            answer=answer,
            model_used=self.model,
            provider_used=self.provider_name,
            token_usage={"prompt_tokens": p_tok, "completion_tokens": c_tok, "total_tokens": p_tok + c_tok},
            estimated_cost_usd=0.0,
            grounded=True,
        )


class ExtractiveGroundedProvider(BaseAnswerProvider):
    """
    Deterministic extractive + Pandas-verified fallback when no LLM API key or Ollama server is configured.
    Never invents facts or pretends to be a generative LLM; reports exact retrieved snippets & Pandas computations.
    """

    @property
    def provider_name(self) -> str:
        return "extractive_fallback"

    def generate(
        self,
        question: str,
        contexts: list[RetrievedContext],
        pandas_calc: dict[str, Any] | None = None,
        chat_history: list[dict[str, str]] | None = None,
    ) -> GenerationResult:
        if not contexts and not pandas_calc:
            return GenerationResult(
                answer="The uploaded documents do not contain sufficient information to answer this question.",
                model_used="extractive-grounded-v1 (no LLM key configured)",
                provider_used=self.provider_name,
                grounded=True,
            )

        # Check minimum relevance / keyword alignment when no Pandas computation matched
        stopwords = {
            "what", "was", "were", "the", "for", "and", "with", "from", "are", "how",
            "many", "much", "which", "who", "did", "does", "that", "this", "into",
        }
        q_words = {
            w for w in re.findall(r"[a-z0-9]{3,}", question.lower()) if w not in stopwords
        }
        top_score = max((c.score for c in contexts), default=0.0)
        combined_text = " ".join(c.content.lower() for c in contexts)
        keyword_hits = sum(1 for w in q_words if w in combined_text)
        if not pandas_calc and ((keyword_hits == 0 and top_score < 0.45) or top_score < 0.12):
            return GenerationResult(
                answer="The uploaded documents do not contain sufficient information to answer this question.",
                model_used="extractive-grounded-v1 (no LLM key configured)",
                provider_used=self.provider_name,
                grounded=True,
            )

        lines: list[str] = []
        if pandas_calc:
            lines.append(
                f"**Verified Table Calculation** ({pandas_calc['doc_name']}, Page {pandas_calc['page_number']}): "
                f"{pandas_calc['summary']}"
            )

        # Pick top most relevant snippets across distinct sources/modalities
        sorted_ctxs = sorted(contexts, key=lambda c: c.score, reverse=True)
        best_ctxs: list[RetrievedContext] = []
        seen_docs: set[tuple[str, int]] = set()
        for ctx in sorted_ctxs:
            key = (ctx.doc_id, ctx.page_number)
            if key not in seen_docs or len(best_ctxs) < 2:
                best_ctxs.append(ctx)
                seen_docs.add(key)
            if len(best_ctxs) >= 4:
                break
        if len(best_ctxs) < 4:
            for ctx in sorted_ctxs:
                if ctx not in best_ctxs:
                    best_ctxs.append(ctx)
                if len(best_ctxs) >= 4:
                    break

        for ctx in best_ctxs:
            snippet = self._extract_best_sentences(question, ctx)
            lines.append(
                f"**Source ({ctx.content_type.value.upper()} — {ctx.doc_name}, Page {ctx.page_number})**: {snippet}"
            )

        lines.append(
            "\n*Note: Generated using local Pandas + extractive grounding because no `OPENAI_API_KEY`, "
            "`GEMINI_API_KEY`, or local Ollama LLM is configured.*"
        )
        return GenerationResult(
            answer="\n\n".join(lines),
            model_used="extractive-grounded-v1 (no LLM key configured)",
            provider_used=self.provider_name,
            token_usage={},
            estimated_cost_usd=0.0,
            grounded=True,
        )

    def _extract_best_sentences(self, question: str, ctx: RetrievedContext) -> str:
        if ctx.content_type == ContentType.TABLE:
            parts = ctx.content.splitlines()
            return "\n".join(parts[:10]) if len(parts) > 10 else ctx.content

        normalized = re.sub(r"(?<!\n)\n(?!\n)", " ", ctx.content)
        q_words = {w for w in re.findall(r"[a-z0-9]{3,}", question.lower())}
        sentences = re.split(r"(?<=[.!?])\s+|\n{2,}", normalized)
        q_lower = question.lower()
        wants_number = any(k in q_lower for k in ("how many", "how much", "what was", "what were", "percentage", "%"))
        scored: list[tuple[float, str]] = []
        for s in sentences:
            s_clean = s.strip()
            if not s_clean:
                continue
            s_lower = s_clean.lower()
            hits = float(sum(1 for w in q_words if w in s_lower))
            if wants_number and re.search(r"\b\d[\d,]*(?:\.\d+)?%?\b", s_clean):
                hits += 0.5
            scored.append((hits, s_clean))
        scored.sort(key=lambda x: x[0], reverse=True)
        top_sents = [s for _, s in scored[:3]]
        return " ".join(top_sents) if top_sents else ctx.content[:400]


class AnswerGenerator:
    """Selects and invokes the active LLM answer provider with graceful error handling."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.fallback = ExtractiveGroundedProvider()
        self.provider: BaseAnswerProvider = self._build_provider(settings)

    def _ollama_reachable(self) -> bool:
        try:
            r = httpx.get(f"{self.settings.ollama_base_url.rstrip('/')}/api/tags", timeout=1.5)
            return r.status_code == 200
        except Exception:
            return False

    def _build_provider(self, settings: Settings) -> BaseAnswerProvider:
        pref = settings.llm_provider
        if pref == "openai" and settings.openai_api_key:
            return OpenAIAnswerProvider(settings.openai_api_key, settings.openai_chat_model)
        if pref == "gemini" and settings.gemini_api_key:
            return GeminiAnswerProvider(settings.gemini_api_key, settings.gemini_chat_model)
        if pref == "ollama" and self._ollama_reachable():
            return OllamaAnswerProvider(settings.ollama_base_url, settings.ollama_chat_model)
        if pref == "extractive":
            return self.fallback

        if pref == "auto":
            if settings.openai_api_key:
                return OpenAIAnswerProvider(settings.openai_api_key, settings.openai_chat_model)
            if settings.gemini_api_key:
                return GeminiAnswerProvider(settings.gemini_api_key, settings.gemini_chat_model)
            if self._ollama_reachable():
                return OllamaAnswerProvider(settings.ollama_base_url, settings.ollama_chat_model)

        logger.info("No LLM API key/server configured; using extractive + Pandas grounded generator.")
        return self.fallback

    def generate_answer(
        self,
        question: str,
        contexts: list[RetrievedContext],
        pandas_calc: dict[str, Any] | None = None,
        chat_history: list[dict[str, str]] | None = None,
    ) -> GenerationResult:
        if not contexts and not pandas_calc:
            return GenerationResult(
                answer="The uploaded documents do not contain sufficient information to answer this question.",
                model_used=self.provider.provider_name,
                provider_used=self.provider.provider_name,
                grounded=True,
            )

        try:
            return self.provider.generate(
                question=question,
                contexts=contexts,
                pandas_calc=pandas_calc,
                chat_history=chat_history,
            )
        except Exception as exc:
            logger.warning(
                "LLM provider %s failed (%s); falling back to extractive grounded generator.",
                self.provider.provider_name,
                exc,
            )
            res = self.fallback.generate(
                question=question,
                contexts=contexts,
                pandas_calc=pandas_calc,
                chat_history=chat_history,
            )
            res.answer += f"\n\n*(Fallback triggered due to LLM error: {type(exc).__name__})*"
            return res
