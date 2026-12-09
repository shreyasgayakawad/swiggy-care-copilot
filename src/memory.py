"""Part E: Conversation buffer, key-facts extraction, vector memory, and token-window guard."""
from __future__ import annotations

import re
import numpy as np

from src.rag import cosine_sim
from src.text import get_embedder

MAX_CONTEXT_TOKENS = 150

_NAME_RE = re.compile(r"\b(?:[Mm]y name is|[Ii] am)\s+([A-Z][a-zA-Z]+)\b")
_CITY_RE = re.compile(r"\b[Ff]rom\s+([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+)?)\b")
_VALID_ORDER_RE = re.compile(r"\b(ORD\d{6})\b", re.IGNORECASE)


class Memory:
    """Session memory combining a full turn buffer, key facts dict, and vector recall."""

    def __init__(self) -> None:
        self.buffer: list[dict[str, str]] = []
        self.key_facts: dict[str, str] = {}
        self.vector_memory: list[dict] = []
        self._user_turn_count = 0

    def add_turn(self, role: str, text: str) -> None:
        """Record a turn in buffer, update key_facts, and index user turns in vector_memory."""
        self.buffer.append({"role": role, "text": text})
        if role == "user":
            self._user_turn_count += 1
            m_name = _NAME_RE.search(text)
            if m_name:
                self.key_facts["name"] = m_name.group(1)
            m_city = _CITY_RE.search(text)
            if m_city:
                self.key_facts["city"] = m_city.group(1)
            m_ord = _VALID_ORDER_RE.search(text)
            if m_ord:
                self.key_facts["last_order_id"] = m_ord.group(1).upper()

            vec = get_embedder().encode([text], show_progress_bar=False, convert_to_numpy=True)[0]
            self.vector_memory.append({
                "turn": self._user_turn_count,
                "text": text,
                "vector": vec,
            })

    def recall(self, query: str, k: int = 2) -> list[dict]:
        """Return top-k most similar past user turns by cosine similarity."""
        if not self.vector_memory:
            return []
        q_vec = get_embedder().encode([query], show_progress_bar=False, convert_to_numpy=True)[0]
        scored = []
        for item in self.vector_memory:
            sc = cosine_sim(q_vec, np.asarray(item["vector"], dtype=float))
            scored.append({"turn": item["turn"], "text": item["text"], "score": sc})
        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:k]

    def history_for_prompt(self) -> tuple[list[dict[str, str]], int, int]:
        """Return most recent turns fitting within MAX_CONTEXT_TOKENS, plus dropped count & token count."""
        kept: list[dict[str, str]] = []
        tokens = 0
        for turn in reversed(self.buffer):
            t_len = len(turn["text"].split())
            if kept and tokens + t_len > MAX_CONTEXT_TOKENS:
                break
            if not kept and t_len > MAX_CONTEXT_TOKENS:
                kept.append(turn)
                tokens += t_len
                break
            kept.append(turn)
            tokens += t_len
        kept.reverse()
        dropped = len(self.buffer) - len(kept)
        return kept, dropped, tokens
