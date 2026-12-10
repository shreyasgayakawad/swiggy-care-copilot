"""Part E: Single-agent care copilot with Perceive -> Reason -> Act -> Observe loop."""
from __future__ import annotations

import os
import re

from src.llm import MIN_SCORE, build_prompt, mock_llm
from src.memory import MAX_CONTEXT_TOKENS, Memory
from src.text import classify_ticket
from src.tools import (
    check_delay_compensation,
    get_order_details,
    predict_refund_risk,
    search_policy,
)

_ANY_ORD_RE = re.compile(r"\bORD\d+\b", re.IGNORECASE)
_VALID_ORD_RE = re.compile(r"^ORD\d{6}$")

RULE_TABLE_MD = """| Condition / Intent | Tools Selected |
|---|---|
| Empty or whitespace-only message | None (polite refusal) |
| Malformed order ID (not `ORD` + 6 digits) | None (polite refusal) |
| Pure greeting / introduction (no order ID, no `?`, no policy/complaint keywords) | None (reply via `build_prompt` + `mock_llm` with `[MEMORY]`) |
| Memory recall: name / last order complained about | None (`key_facts` from `Memory`) |
| Memory recall: earlier question ("what did I ask earlier") | `Memory.recall(query, k=2)` |
| Valid order ID (explicit or remembered for lateness/compensation) | `get_order_details` -> (if found) `check_delay_compensation`, `predict_refund_risk` |
| Order ID not found (`get_order_details` returns error) | Stop immediately (no other tool) -> polite refusal |
| Policy / general care question (no active order ID) | `search_policy` |"""


_GREETING_START_RE = re.compile(r"^\s*(?:hi|hello|hey|good morning|good afternoon|good evening|i am|my name is)\b", re.IGNORECASE)
_GREETING_NAME_RE = re.compile(r"\b(?:[Mm]y name is|[Ii] am)\s+([A-Z][a-zA-Z]+)\b")
_COMPLAINT_OR_POLICY_WORDS = {
    "order", "late", "delay", "delayed", "refund", "payment", "upi", "card", "wallet",
    "cash", "cod", "cancel", "cancelled", "cancellation", "promo", "coupon", "discount",
    "gold", "membership", "app", "freeze", "freezes", "crash", "crashes", "otp", "login",
    "password", "missing", "wrong", "item", "cold", "stale", "hair", "spilled", "quality",
    "compensation", "credit", "escalate", "escalation", "policy", "number", "mobile",
    "sim", "account", "address", "delivery", "deliver", "delivered", "debited", "deducted",
}


def _is_pure_greeting(raw_text: str, found_ords: list[str]) -> bool:
    if found_ords or "?" in raw_text:
        return False
    if not _GREETING_START_RE.search(raw_text):
        return False
    words = set(re.findall(r"[a-z]+", raw_text.lower()))
    return not bool(words & _COMPLAINT_OR_POLICY_WORDS)


def _is_key_fact_recall(msg_lower: str) -> bool:
    return any(p in msg_lower for p in ["my name", "which order", "complained about", "remind me"])


def _is_earlier_question_recall(msg_lower: str) -> bool:
    return "what did i ask earlier" in msg_lower or ("earlier" in msg_lower and "ask" in msg_lower)


def run_agent(message: str, session: Memory) -> dict:
    """Execute Perceive -> Reason -> Act -> Observe on a user message and update session Memory."""
    trace: list[dict] = []
    tools_called: list[str] = []

    # 1. Perceive
    raw_text = str(message)
    if not raw_text.strip():
        thought = "Message is empty or whitespace-only; refusing without calling any tools."
        ans = "Please enter a valid care question or order ID (for example ORD000001) so I can help."
        trace.append({"thought": thought, "action": "refuse_empty", "action_input": {}, "observation": ans})
        return {"answer": ans, "trace": trace, "tools_called": tools_called, "category": None, "recalled_turns": []}

    found_ords = _ANY_ORD_RE.findall(raw_text)
    category, confidence = classify_ticket(raw_text)

    # 2. Reason — validate malformed order IDs before acting
    malformed = [o for o in found_ords if not _VALID_ORD_RE.fullmatch(o.upper())]
    if malformed:
        thought = f"Detected malformed order ID {malformed[0]}; refusing without calling any tools."
        ans = (
            f"The order ID '{malformed[0]}' is malformed. Please provide a valid order ID "
            "starting with ORD followed by exactly 6 digits (for example ORD000266)."
        )
        trace.append({"thought": thought, "action": "refuse_malformed_id", "action_input": {"order_id": malformed[0]}, "observation": ans})
        session.add_turn("user", raw_text)
        session.add_turn("AI", ans)
        return {"answer": ans, "trace": trace, "tools_called": tools_called, "category": category, "recalled_turns": []}

    explicit_ord = found_ords[0].upper() if found_ords else None
    msg_lower = raw_text.lower()
    recalled_turns: list[dict] = []
    context_chunks: list[dict] = []

    # Recall before adding current user turn so current turn doesn't match itself
    if _is_earlier_question_recall(msg_lower):
        recalled_turns = session.recall(raw_text, k=2)
        thought = "User is asking about an earlier question; recalling most similar past turns from vector memory."
        obs = [{"turn": r["turn"], "text": r["text"], "score": round(r["score"], 4)} for r in recalled_turns]
        trace.append({"thought": thought, "action": "memory_recall", "action_input": {"query": raw_text, "k": 2}, "observation": obs})
        if recalled_turns:
            top = recalled_turns[0]
            context_chunks.append({
                "id": "MEMORY",
                "text": f"In turn {top['turn']}, you asked: \"{top['text']}\" (similarity {top['score']:.4f}).",
            })

    elif _is_key_fact_recall(msg_lower):
        thought = "User is asking for remembered session facts; reading key_facts from Memory."
        name = session.key_facts.get("name", "unknown")
        city = session.key_facts.get("city", "unknown")
        last_ord = session.key_facts.get("last_order_id", "none")
        obs = {"name": name, "city": city, "last_order_id": last_ord}
        trace.append({"thought": thought, "action": "memory_key_facts", "action_input": {}, "observation": obs})
        context_chunks.append({
            "id": "MEMORY",
            "text": f"Your name is {name} (from {city}) and the order you complained about is {last_ord}.",
        })

    elif _is_pure_greeting(raw_text, found_ords):
        m_name = _GREETING_NAME_RE.search(raw_text)
        name = m_name.group(1) if m_name else session.key_facts.get("name")
        greeting_text = (
            f"Hello {name}, how can I help you with your order or our care policies today?"
            if name
            else "Hello, how can I help you with your order or our care policies today?"
        )
        trace.append({
            "thought": "Message is a pure greeting or introduction; no tool needed.",
            "action": "none",
            "action_input": {},
            "observation": "greeting, no tool needed",
        })
        context_chunks.append({"id": "MEMORY", "text": greeting_text})

    else:
        # Determine active order ID (explicit or remembered when asking about lateness/compensation)
        active_ord = explicit_ord
        if active_ord is None and any(k in msg_lower for k in ["compensation", "late", "delay", "for it"]):
            active_ord = session.key_facts.get("last_order_id", None)

        if active_ord is not None:
            thought = f"Valid order ID {active_ord} identified (category={category}); looking up order details first."
            details = get_order_details(active_ord)
            tools_called.append("get_order_details")
            trace.append({"thought": thought, "action": "get_order_details", "action_input": {"order_id": active_ord}, "observation": details})

            if "error" in details:
                ans = f"I could not find order {active_ord}. Please double-check the order ID and try again."
                session.add_turn("user", raw_text)
                session.add_turn("AI", ans)
                return {"answer": ans, "trace": trace, "tools_called": tools_called, "category": category, "recalled_turns": []}

            comp = check_delay_compensation(active_ord)
            tools_called.append("check_delay_compensation")
            trace.append({
                "thought": f"Order {active_ord} found; checking delay compensation under policy P01.",
                "action": "check_delay_compensation",
                "action_input": {"order_id": active_ord},
                "observation": comp,
            })

            risk = predict_refund_risk(active_ord)
            tools_called.append("predict_refund_risk")
            trace.append({
                "thought": f"Scoring refund risk for order {active_ord} with model_v2.",
                "action": "predict_refund_risk",
                "action_input": {"order_id": active_ord},
                "observation": risk,
            })

            delay = comp["delay_min"]
            amt = comp["compensation_inr"]
            if amt > 0:
                summary = (
                    f"Order {active_ord} arrived {delay} minutes after the promised ETA "
                    f"(promised {details['promised_eta_min']} min, actual {details['actual_delivery_min']} min), "
                    f"so you are eligible for INR {amt} wallet credit under policy P01."
                )
            else:
                summary = (
                    f"Order {active_ord} arrived {delay} minutes after the promised ETA "
                    f"(promised {details['promised_eta_min']} min, actual {details['actual_delivery_min']} min), "
                    f"which is under the 30-minute threshold in policy P01, so compensation is INR 0."
                )
            context_chunks.append({"id": "P01", "text": summary})

        else:
            thought = f"No order ID in message (category={category}); searching policy handbook."
            pol = search_policy(raw_text)
            tools_called.append("search_policy")
            trace.append({"thought": thought, "action": "search_policy", "action_input": {"query": raw_text}, "observation": pol["results"]})
            results = pol["results"]
            if results and results[0]["score"] >= MIN_SCORE:
                context_chunks = results

    # 3 & 4. Observe — build prompt with history view and call mock_llm
    history_view, dropped_before, tokens_before = session.history_for_prompt()
    prompt = build_prompt(raw_text, context_chunks, history=history_view)
    ans = mock_llm(prompt)

    session.add_turn("user", raw_text)
    session.add_turn("AI", ans)
    _, dropped_after, tokens_after = session.history_for_prompt()

    return {
        "answer": ans,
        "trace": trace,
        "tools_called": tools_called,
        "category": category,
        "recalled_turns": recalled_turns,
        "buffer_tokens": tokens_after,
        "dropped_turns": dropped_after,
    }


def run_part_e_evaluations() -> None:
    """Run the 12-turn session, 8 single-message scenarios, and 3 invalid checks; write docs/agent_report.md."""
    scripted_turns = [
        "Hi, I am Aarav from Pune.",
        "My order ORD000266 was very late.",
        "Will I get any compensation for it?",
        "Also what is the refund timeline for UPI?",
        "Can I use two promo codes next time?",
        "How do I change my registered mobile number?",
        "Do Gold members get free delivery?",
        "The app freezes on the cart page.",
        "What is the cancellation fee after the restaurant accepts?",
        "Is Cash on Delivery allowed for a 2500 rupee order?",
        "Remind me which order I complained about and what is my name?",
        "What did I ask earlier about changing my number?",
    ]
    sess = Memory()
    turn_logs = []
    for i, msg in enumerate(scripted_turns, start=1):
        res = run_agent(msg, sess)
        turn_logs.append((i, msg, res))

    scenarios = [
        (1, "ORD000266 was delivered so late, what do I get?", "delay 104, INR 100, policy P01"),
        (2, "Order ORD000047 arrived late", "delay 58, INR 50, policy P01"),
        (3, "ORD000009 reached after a long wait", "delay 30, INR 50, policy P01"),
        (4, "ORD000001 was a bit late", "delay 29, INR 0"),
        (5, "ORD000002 was fine, just checking the status", "delay 8, INR 0"),
        (6, "ORD999999 never reached me", "only get_order_details called, polite refusal"),
        (7, "Where is ORD00026?", "malformed ID rejected, no tool called"),
        (8, "How long does a card refund take?", "no order ID, search_policy used, policy P02 cited"),
    ]
    scen_rows = []
    for sid, msg, exp in scenarios:
        res = run_agent(msg, Memory())
        comp_val = "-"
        for step in res["trace"]:
            if step["action"] == "check_delay_compensation":
                comp_val = f"delay {step['observation']['delay_min']}, INR {step['observation']['compensation_inr']}"
        scen_rows.append((sid, msg, ", ".join(res["tools_called"]) or "None", comp_val, exp, res["answer"]))

    empty_res = run_agent("   ", Memory())

    lines = [
        "# Care Agent & Memory Report",
        "",
        "## 1. Tool-Routing Rule Table",
        RULE_TABLE_MD,
        "",
        "## 2. Validation & Polite Refusal Behaviour",
        f"- **Empty/whitespace message (`'   '`):** Tools called: `{empty_res['tools_called']}` -> `{empty_res['answer']}`",
        f"- **Malformed order ID (`Where is ORD00026?`):** Tools called: `{scen_rows[6][2]}` -> `{scen_rows[6][5]}`",
        f"- **Unknown well-formed order ID (`ORD999999 never reached me`):** Tools called: `{scen_rows[5][2]}` -> `{scen_rows[5][5]}`",
        "",
        f"## 3. 12-Turn Scripted Session (`MAX_CONTEXT_TOKENS = {MAX_CONTEXT_TOKENS}`)",
        "- Turn 3 answers delay 104 minutes and INR 100 for `ORD000266` using `key_facts['last_order_id']`.",
        "- Turn 11 answers `ORD000266` and `Aarav` from `key_facts` after older turns were dropped from the buffer view.",
        "- Turn 12 answers using vector-memory recall of Turn 6.",
        "",
    ]
    for i, msg, res in turn_logs:
        rec_str = (
            ", ".join(f"Turn {r['turn']} (sim={r['score']:.4f})" for r in res["recalled_turns"])
            if res["recalled_turns"]
            else "None"
        )
        lines += [
            f"### Turn {i}",
            f"- **User:** {msg}",
            f"- **AI:** {res['answer']}",
            f"- **Tools called:** {', '.join(res['tools_called']) or 'None'}",
            f"- **Buffer tokens (view):** {res['buffer_tokens']} | **Older turns dropped:** {res['dropped_turns']} | **Recalled turns:** {rec_str}",
            "",
        ]

    lines += [
        "## 4. Eight Single-Message Scenarios",
        "| # | Message | Tools Called | Delay / Comp | Expected | Answer |",
        "|---|---|---|---|---|---|",
    ]
    for sid, msg, tools, comp_val, exp, ans in scen_rows:
        lines.append(f"| {sid} | {msg} | `{tools}` | {comp_val} | {exp} | {ans} |")

    lines += [
        "",
        "## 5. Single Agent vs. Multi-Agent Architecture",
        "We built a single care agent here because every customer request needs low-latency, deterministic routing across four lightweight local tools (`get_order_details`, `check_delay_compensation`, `predict_refund_risk`, `search_policy`) and shared session memory. Splitting into multiple agents is warranted only when domains require specialized system prompts, separate compliance boundaries, or independent scaling—for example: (1) a **Triage Agent** that classifies intent and extracts entities, handing `(category, order_id)` to (2) an **Order & Risk Specialist Agent** for database/ML checks or (3) a **Policy RAG Agent** for handbook queries, and finally to (4) a **Resolution/Escalation Agent** that enforces human-oversight rules before issuing credits.",
    ]

    os.makedirs("docs", exist_ok=True)
    with open(os.path.join("docs", "agent_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    run_part_e_evaluations()
    print("Wrote docs/agent_report.md")
