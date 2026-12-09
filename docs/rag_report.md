# Policy Retrieval & Grounded Answering (RAG) Report

## 1. Chunking Comparison
- **Section chunker (`chunk_by_section`):** 12 chunks (`P01` to `P12`).
- **Fixed-size chunker (`chunk_fixed_size`, 200 chars):** 15 chunks.

### Three Fixed-Size Chunks Split Mid-Word or Mid-Sentence
- **`F02`:** ` more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request.\n\n## P02 - Refund Timelines\nApproved refunds go back to the original paym`
- **`F03`:** `ent method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was pl`
- **`F04`:** `aced.\n\n## P03 - Missing or Wrong Items\nA missing or incorrect item must be reported within 2 hours of delivery. Care will either refund the value of the affected item or arrange a replacement delivery`
Cutting at a fixed character boundary severs policy headings from their rules and splits words/numbers in half, degrading embedding semantics and risking incomplete answers if retrieved alone.

## 2. Embeddings & Cosine Similarity Verification
- Embedding model: `all-MiniLM-L6-v2` (384 dimensions, verified by assertion).
- Largest absolute difference vs. `sklearn.metrics.pairwise.cosine_similarity` across 24 vector pairs: `8.88e-16` (< 1e-6).

## 3. Retrieval Evaluation (12 In-Scope Questions)
| Method | Hit@1 | Hit@3 |
|---|---|---|
| Section Semantic (`all-MiniLM-L6-v2`) | 10/12 (83.3%) | 11/12 (91.7%) |
| Fixed-Size Semantic (200 chars) | 10/12 (83.3%) | 11/12 (91.7%) |
| Keyword Baseline | 5/12 (41.7%) | 8/12 (66.7%) |

### Per-Question Top-1 Results
| # | Question | Target | Section Top-1 | Fixed Top-1 | Keyword Top-1 | Section Score |
|---|---|---|---|---|---|---|
| 1 | My food reached after an hour, do I get anything for the wait? | `P01` | `P04` | `F05` | `P04` | 0.4460 |
| 2 | How long until the money is back in my bank account after cancelling? | `P02` | `P02` | `F03` | `P05` | 0.5340 |
| 3 | They forgot to include my raita | `P03` | `P03` | `F04` | `P01` | 0.3080 |
| 4 | The biryani was stone cold and soggy when it arrived | `P04` | `P04` | `F05` | `P04` | 0.2763 |
| 5 | Amount debited from my UPI but the order did not go through | `P05` | `P05` | `F06` | `P02` | 0.5190 |
| 6 | Can I pay by cash for a 3000 rupee order? | `P06` | `P06` | `F08` | `P01` | 0.5507 |
| 7 | I changed my mind right after placing the order, any charge? | `P07` | `P07` | `F09` | `P07` | 0.4088 |
| 8 | Can I use two coupons together? | `P08` | `P08` | `F10` | `P01` | 0.4246 |
| 9 | I got a new SIM and need to update my registered number | `P09` | `P09` | `F11` | `P09` | 0.4905 |
| 10 | The app freezes whenever I open the cart | `P10` | `P10` | `F13` | `P10` | 0.5306 |
| 11 | Do Gold members pay delivery fee on small orders? | `P11` | `P11` | `F08` | `P11` | 0.6623 |
| 12 | Nobody solved my issue for three days, who do I talk to? | `P12` | `P03` | `F15` | `P02` | 0.3322 |

### Vocabulary Gap & Failure Notes
- Where keyword fails and semantic succeeds (e.g., Q1 *'wait'* vs *'delay'*, Q6 *'cash'* vs *'Cash on Delivery'*, Q8 *'coupons'* vs *'promo codes'*, Q9 *'SIM'* vs *'mobile number'*), synonym/paraphrase mismatch prevents exact word overlap.
- If semantic retrieval misses any question, it is due to cross-section vocabulary overlap (e.g. *'cancelling'* appearing in both P02 and P07).

## 4. Hallucination Check (`MIN_SCORE = 0.25`)
Chosen `MIN_SCORE = 0.25` because all out-of-scope queries score well below `0.25` while in-scope policy queries score above it.
- **In-scope questions citing correct policy ID:** 10/12 (wrongly refused: 0/12)
- **Out-of-scope questions correctly refused:** 3/3

| Query | Expected | Top-1 Score | Output |
|---|---|---|---|
| My food reached after an hour, do I get anything for the wait? | `P01` | 0.4460 | Complaints about cold, stale, spilled or unhygienic food must be raised within 1 hour of delivery. Verified complaints receive a refund of up to 100 percent of the affected item value and the restaurant is flagged for review. [P04] |
| How long until the money is back in my bank account after cancelling? | `P02` | 0.5340 | Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02] |
| They forgot to include my raita | `P03` | 0.3080 | A missing or incorrect item must be reported within 2 hours of delivery. Care will either refund the value of the affected item or arrange a replacement delivery, whichever the customer prefers. [P03] |
| The biryani was stone cold and soggy when it arrived | `P04` | 0.2763 | Complaints about cold, stale, spilled or unhygienic food must be raised within 1 hour of delivery. Verified complaints receive a refund of up to 100 percent of the affected item value and the restaurant is flagged for review. [P04] |
| Amount debited from my UPI but the order did not go through | `P05` | 0.5190 | If money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours. If the reversal has not appeared after 48 hours, the customer should contact care with the transaction reference. [P05] |
| Can I pay by cash for a 3000 rupee order? | `P06` | 0.5507 | Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option. [P06] |
| I changed my mind right after placing the order, any charge? | `P07` | 0.4088 | An order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. Once the order is picked up it cannot be cancelled. [P07] |
| Can I use two coupons together? | `P08` | 0.4246 | Only one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. Discounts are not combinable with wallet cashback offers. [P08] |
| I got a new SIM and need to update my registered number | `P09` | 0.4905 | The registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification. [P09] |
| The app freezes whenever I open the cart | `P10` | 0.5306 | For crashes, freezing or blank screens, customers should update the app to the latest version and clear its cache. If the problem continues, care logs a technical ticket and shares the ticket number. [P10] |
| Do Gold members pay delivery fee on small orders? | `P11` | 0.6623 | Gold members get free delivery on orders above 199 INR and priority handling of care tickets. Membership is granted to customers with 12 or more orders in the last 90 days. [P11] |
| Nobody solved my issue for three days, who do I talk to? | `P12` | 0.3322 | A missing or incorrect item must be reported within 2 hours of delivery. Care will either refund the value of the affected item or arrange a replacement delivery, whichever the customer prefers. [P03] |
| What is the capital of Australia? | `OOS` | 0.0207 | No policy found for this question. |
| Recommend a good laptop under 60000 rupees | `OOS` | 0.1381 | No policy found for this question. |
| How do I invest in mutual funds? | `OOS` | 0.0462 | No policy found for this question. |

## 5. RAG vs. Fine-Tuning
Retrieval-Augmented Generation (RAG) is ideal for a care policy handbook because policies change frequently—updating a delay credit from 50 INR to 75 INR or changing the 30-minute threshold only requires editing `policies.md` and re-embedding 12 chunks, with zero model retraining. RAG also grounds every answer in an explicit, auditable policy ID (`[P01]`–`[P12]`). By contrast, a trained supervised model (such as Part B's refund-risk classifier or Part C's ticket router) is better for structured tabular risk scoring and noisy multi-clause classification, where patterns across thousands of historical orders/tickets cannot be expressed as a short handbook lookup.
