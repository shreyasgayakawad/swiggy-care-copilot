# Care Agent & Memory Report

## 1. Tool-Routing Rule Table
| Condition / Intent | Tools Selected |
|---|---|
| Empty or whitespace-only message | None (polite refusal) |
| Malformed order ID (not `ORD` + 6 digits) | None (polite refusal) |
| Pure greeting / introduction (no order ID, no `?`, no policy/complaint keywords) | None (reply via `build_prompt` + `mock_llm` with `[MEMORY]`) |
| Memory recall: name / last order complained about | None (`key_facts` from `Memory`) |
| Memory recall: earlier question ("what did I ask earlier") | `Memory.recall(query, k=2)` |
| Valid order ID (explicit or remembered for lateness/compensation) | `get_order_details` -> (if found) `check_delay_compensation`, `predict_refund_risk` |
| Order ID not found (`get_order_details` returns error) | Stop immediately (no other tool) -> polite refusal |
| Policy / general care question (no active order ID) | `search_policy` |

## 2. Validation & Polite Refusal Behaviour
- **Empty/whitespace message (`'   '`):** Tools called: `[]` -> `Please enter a valid care question or order ID (for example ORD000001) so I can help.`
- **Malformed order ID (`Where is ORD00026?`):** Tools called: `None` -> `The order ID 'ORD00026' is malformed. Please provide a valid order ID starting with ORD followed by exactly 6 digits (for example ORD000266).`
- **Unknown well-formed order ID (`ORD999999 never reached me`):** Tools called: `get_order_details` -> `I could not find order ORD999999. Please double-check the order ID and try again.`

## 3. 12-Turn Scripted Session (`MAX_CONTEXT_TOKENS = 150`)
- Turn 3 answers delay 104 minutes and INR 100 for `ORD000266` using `key_facts['last_order_id']`.
- Turn 11 answers `ORD000266` and `Aarav` from `key_facts` after older turns were dropped from the buffer view.
- Turn 12 answers using vector-memory recall of Turn 6.

### Turn 1
- **User:** Hi, I am Aarav from Pune.
- **AI:** Hello Aarav, how can I help you with your order or our care policies today? [MEMORY]
- **Tools called:** None
- **Buffer tokens (view):** 22 | **Older turns dropped:** 0 | **Recalled turns:** None

### Turn 2
- **User:** My order ORD000266 was very late.
- **AI:** Order ORD000266 arrived 104 minutes after the promised ETA (promised 30 min, actual 134 min), so you are eligible for INR 100 wallet credit under policy P01. [P01]
- **Tools called:** get_order_details, check_delay_compensation, predict_refund_risk
- **Buffer tokens (view):** 56 | **Older turns dropped:** 0 | **Recalled turns:** None

### Turn 3
- **User:** Will I get any compensation for it?
- **AI:** Order ORD000266 arrived 104 minutes after the promised ETA (promised 30 min, actual 134 min), so you are eligible for INR 100 wallet credit under policy P01. [P01]
- **Tools called:** get_order_details, check_delay_compensation, predict_refund_risk
- **Buffer tokens (view):** 91 | **Older turns dropped:** 0 | **Recalled turns:** None

### Turn 4
- **User:** Also what is the refund timeline for UPI?
- **AI:** Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02]
- **Tools called:** search_policy
- **Buffer tokens (view):** 144 | **Older turns dropped:** 0 | **Recalled turns:** None

### Turn 5
- **User:** Can I use two promo codes next time?
- **AI:** Only one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. Discounts are not combinable with wallet cashback offers. [P08]
- **Tools called:** search_policy
- **Buffer tokens (view):** 123 | **Older turns dropped:** 4 | **Recalled turns:** None

### Turn 6
- **User:** How do I change my registered mobile number?
- **AI:** The registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification. [P09]
- **Tools called:** search_policy
- **Buffer tokens (view):** 130 | **Older turns dropped:** 6 | **Recalled turns:** None

### Turn 7
- **User:** Do Gold members get free delivery?
- **AI:** Gold members get free delivery on orders above 199 INR and priority handling of care tickets. Membership is granted to customers with 12 or more orders in the last 90 days. [P11]
- **Tools called:** search_policy
- **Buffer tokens (view):** 115 | **Older turns dropped:** 8 | **Recalled turns:** None

### Turn 8
- **User:** The app freezes on the cart page.
- **AI:** For crashes, freezing or blank screens, customers should update the app to the latest version and clear its cache. If the problem continues, care logs a technical ticket and shares the ticket number. [P10]
- **Tools called:** search_policy
- **Buffer tokens (view):** 148 | **Older turns dropped:** 9 | **Recalled turns:** None

### Turn 9
- **User:** What is the cancellation fee after the restaurant accepts?
- **AI:** An order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. Once the order is picked up it cannot be cancelled. [P07]
- **Tools called:** search_policy
- **Buffer tokens (view):** 131 | **Older turns dropped:** 12 | **Recalled turns:** None

### Turn 10
- **User:** Is Cash on Delivery allowed for a 2500 rupee order?
- **AI:** Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option. [P06]
- **Tools called:** search_policy
- **Buffer tokens (view):** 134 | **Older turns dropped:** 14 | **Recalled turns:** None

### Turn 11
- **User:** Remind me which order I complained about and what is my name?
- **AI:** Your name is Aarav (from Pune) and the order you complained about is ORD000266. [MEMORY]
- **Tools called:** None
- **Buffer tokens (view):** 120 | **Older turns dropped:** 16 | **Recalled turns:** None

### Turn 12
- **User:** What did I ask earlier about changing my number?
- **AI:** In turn 6, you asked: "How do I change my registered mobile number?" (similarity 0.5552). [MEMORY]
- **Tools called:** None
- **Buffer tokens (view):** 145 | **Older turns dropped:** 16 | **Recalled turns:** Turn 6 (sim=0.5552), Turn 11 (sim=0.3059)

## 4. Eight Single-Message Scenarios
| # | Message | Tools Called | Delay / Comp | Expected | Answer |
|---|---|---|---|---|---|
| 1 | ORD000266 was delivered so late, what do I get? | `get_order_details, check_delay_compensation, predict_refund_risk` | delay 104, INR 100 | delay 104, INR 100, policy P01 | Order ORD000266 arrived 104 minutes after the promised ETA (promised 30 min, actual 134 min), so you are eligible for INR 100 wallet credit under policy P01. [P01] |
| 2 | Order ORD000047 arrived late | `get_order_details, check_delay_compensation, predict_refund_risk` | delay 58, INR 50 | delay 58, INR 50, policy P01 | Order ORD000047 arrived 58 minutes after the promised ETA (promised 41 min, actual 99 min), so you are eligible for INR 50 wallet credit under policy P01. [P01] |
| 3 | ORD000009 reached after a long wait | `get_order_details, check_delay_compensation, predict_refund_risk` | delay 30, INR 50 | delay 30, INR 50, policy P01 | Order ORD000009 arrived 30 minutes after the promised ETA (promised 37 min, actual 67 min), so you are eligible for INR 50 wallet credit under policy P01. [P01] |
| 4 | ORD000001 was a bit late | `get_order_details, check_delay_compensation, predict_refund_risk` | delay 29, INR 0 | delay 29, INR 0 | Order ORD000001 arrived 29 minutes after the promised ETA (promised 31 min, actual 60 min), which is under the 30-minute threshold in policy P01, so compensation is INR 0. [P01] |
| 5 | ORD000002 was fine, just checking the status | `get_order_details, check_delay_compensation, predict_refund_risk` | delay 8, INR 0 | delay 8, INR 0 | Order ORD000002 arrived 8 minutes after the promised ETA (promised 29 min, actual 37 min), which is under the 30-minute threshold in policy P01, so compensation is INR 0. [P01] |
| 6 | ORD999999 never reached me | `get_order_details` | - | only get_order_details called, polite refusal | I could not find order ORD999999. Please double-check the order ID and try again. |
| 7 | Where is ORD00026? | `None` | - | malformed ID rejected, no tool called | The order ID 'ORD00026' is malformed. Please provide a valid order ID starting with ORD followed by exactly 6 digits (for example ORD000266). |
| 8 | How long does a card refund take? | `search_policy` | - | no order ID, search_policy used, policy P02 cited | Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02] |

## 5. Single Agent vs. Multi-Agent Architecture
We built a single care agent here because every customer request needs low-latency, deterministic routing across four lightweight local tools (`get_order_details`, `check_delay_compensation`, `predict_refund_risk`, `search_policy`) and shared session memory. Splitting into multiple agents is warranted only when domains require specialized system prompts, separate compliance boundaries, or independent scaling—for example: (1) a **Triage Agent** that classifies intent and extracts entities, handing `(category, order_id)` to (2) an **Order & Risk Specialist Agent** for database/ML checks or (3) a **Policy RAG Agent** for handbook queries, and finally to (4) a **Resolution/Escalation Agent** that enforces human-oversight rules before issuing credits.
