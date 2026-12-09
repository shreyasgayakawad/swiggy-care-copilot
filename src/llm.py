"""Part D: Prompt builder and deterministic mock LLM."""
from __future__ import annotations

import os
import re

MIN_SCORE = 0.25


def out_of_scope_queries() -> list[str]:
    return [
        "What is the capital of Australia?",
        "Recommend a good laptop under 60000 rupees",
        "How do I invest in mutual funds?",
    ]


def build_prompt(query: str, chunks: list[dict], history: list[dict] | None = None) -> str:
    """Build structured prompt with Goal, Context, Constraint, Format, and Example sections."""
    if not chunks:
        context_block = "[INSUFFICIENT_CONTEXT]"
    else:
        ctx_lines = []
        for c in chunks:
            tag = c.get("id", "POLICY")
            txt = c.get("text", "").strip()
            ctx_lines.append(f"[{tag}] {txt}")
        context_block = "\n\n".join(ctx_lines)

    hist_block = ""
    if history:
        hist_lines = [f"{h['role']}: {h['text']}" for h in history]
        hist_block = "\nConversation History:\n" + "\n".join(hist_lines) + "\n"

    prompt = (
        "Goal:\n"
        "Answer the customer's Swiggy care question accurately and concisely using only the provided context.\n\n"
        f"{hist_block}"
        "Context:\n"
        f"{context_block}\n\n"
        "Constraint:\n"
        "- Answer ONLY from the Context section above.\n"
        "- Cite the source tag in square brackets at the end (e.g. [P01] or [MEMORY]).\n"
        "- If the Context does not contain the answer, reply with exactly: No policy found for this question.\n"
        "- Keep the answer under 80 words.\n\n"
        "Format:\n"
        "<concise answer under 80 words> [<SOURCE_TAG>]\n\n"
        "Example:\n"
        "User: Money was deducted from my UPI but the order was not confirmed.\n"
        "Context:\n"
        "[P05] If money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours.\n"
        "Assistant:\n"
        "If money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours. [P05]\n\n"
        "User: What is the capital of Australia?\n"
        "Context:\n"
        "[INSUFFICIENT_CONTEXT]\n"
        "Assistant:\n"
        "No policy found for this question.\n\n"
        f"User Query:\n{query}\n"
    )
    return prompt


def mock_llm(prompt: str) -> str:
    """Deterministic local LLM that answers strictly from the first Context chunk in prompt."""
    m = re.search(r"Context:\s*\n(.*?)\n\nConstraint:", prompt, flags=re.DOTALL)
    if not m:
        return "No policy found for this question."
    ctx = m.group(1).strip()
    if not ctx or "[INSUFFICIENT_CONTEXT]" in ctx:
        return "No policy found for this question."

    # First chunk is up to the next [TAG] block or end of Context
    first_tag_match = re.match(r"^\[([^\]]+)\]\s*(.*?)(?=\n\n\[[^\]]+\]|\Z)", ctx, flags=re.DOTALL)
    if not first_tag_match:
        return "No policy found for this question."

    tag = first_tag_match.group(1).strip()
    body = first_tag_match.group(2).strip()

    # Strip markdown heading line like "## P01 - Late Delivery Compensation"
    body_lines = [ln.strip() for ln in body.splitlines() if ln.strip() and not ln.strip().startswith("## ")]
    clean_body = " ".join(body_lines) if body_lines else body

    words = clean_body.split()
    if len(words) > 70:
        clean_body = " ".join(words[:70]).rstrip(".,;") + "."
    return f"{clean_body} [{tag}]"


def answer(query: str, k: int = 3, return_score: bool = False):
    """Retrieve top policy chunks, enforce MIN_SCORE threshold, build prompt, and call mock_llm."""
    from src.rag import retrieve

    results = retrieve(query, k=k)
    top_score = float(results[0]["score"]) if results else 0.0
    if top_score < MIN_SCORE:
        prompt = build_prompt(query, [])
    else:
        prompt = build_prompt(query, results)
    resp = mock_llm(prompt)
    if return_score:
        return resp, top_score
    return resp
