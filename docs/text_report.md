# Ticket Text Classification Report

## 1. Text Cleaning & Preprocessing
Technique chosen: **Porter stemming** (`nltk.stem.PorterStemmer`) with `sklearn` English stop words.
Stemming suits care-ticket routing because domain terms share common stems (e.g., *deliver/delivered/delivery*, *refund/refunds/refunding*, *cancel/cancelled*) and fast, deterministic normalization keeps the TF-IDF vocabulary compact without needing POS tags.

### Five Sample Tickets (Original vs. Cleaned)
| Ticket ID | Original | Cleaned (`clean_text`) |
|---|---|---|
| `T0545` | I was promised a refund but nothing has come back to my account, very disappointed!!! | i was promised a refund but nothing has come back to my account very disappointed |
| `T0161` | GOT PANEER INSTEAD OF CHICKEN, WRONG ITEM DELIVERED, THIS IS URGENT | got paneer instead of chicken wrong item delivered this is urgent |
| `T0439` | CARD WAS CHARGED AND THE APP SAYS PAYMENT PENDING, THIS IS URGENT | card was charged and the app says payment pending this is urgent |
| `T0261` | incomplete order delivered, the raita is absent https://help.example.com/t/6474 | incomplete order delivered the raita is absent |
| `T0033` | order delayed by almost an hour, nobody is updating me, thanks | order delayed by almost an hour nobody is updating me thanks |

### Stemming vs. Lemmatization Differences (3 Corpus Words)
- `delivered` -> Porter stem: `deliv`, Lemmatization: `deliver` (stemming strips `-ered` more aggressively).
- `cancelled` -> Porter stem: `cancel`, Lemmatization: `cancel` (or `cancelled` without verb POS tag).
- `unhygienic` -> Porter stem: `unhygien`, Lemmatization: `unhygienic` (stemming truncates suffix `-ic`).
- `freezing` -> Porter stem: `freez`, Lemmatization: `freeze` (stemming leaves truncated root `freez`).

## 2. Bag of Words, TF-IDF & Manual TF-IDF
- **Vocabulary size:** 170
- **BoW matrix shape:** `(900, 170)` | Zero cells: `96.13%`
- **TF-IDF matrix shape:** `(900, 170)` | Zero cells: `96.13%`

### Manual TF-IDF Worked Example (`doc_index=0`, term=`refund`)
- Preprocessed document: `promis refund come account disappoint`
- `TF = 1 / 5 = 0.200000`
- `IDF = log(900 / 129) = 1.942582`
- `TF-IDF = 0.388516`

Top 5 terms in this ticket by `tfidf_manual`:
| Term | TF-IDF Score |
|---|---|
| `come` | 0.716704 |
| `promis` | 0.562682 |
| `account` | 0.522548 |
| `disappoint` | 0.507943 |
| `refund` | 0.388516 |

## 3. Class Balance
| Category | Count |
|---|---|
| `app_or_account` | 150 |
| `food_quality` | 150 |
| `late_delivery` | 150 |
| `payment_failure` | 150 |
| `refund_status` | 150 |
| `wrong_or_missing_item` | 150 |

## 4. Classifier 1: TF-IDF + Logistic Regression (Test Macro-F1 = `0.9500`)
| Category | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| `app_or_account` | 0.9032 | 0.9333 | 0.9180 | 30 |
| `food_quality` | 1.0000 | 0.9333 | 0.9655 | 30 |
| `late_delivery` | 0.9355 | 0.9667 | 0.9508 | 30 |
| `payment_failure` | 0.9375 | 1.0000 | 0.9677 | 30 |
| `refund_status` | 1.0000 | 0.9000 | 0.9474 | 30 |
| `wrong_or_missing_item` | 0.9355 | 0.9667 | 0.9508 | 30 |

### Confusion Matrix (Classifier 1)
| True \ Pred | app_or_account | food_quality | late_delivery | payment_failure | refund_status | wrong_or_missing_item |
|---|---|---|---|---|---|---|
| `app_or_account` | 28 | 0 | 1 | 1 | 0 | 0 |
| `food_quality` | 1 | 28 | 0 | 0 | 0 | 1 |
| `late_delivery` | 1 | 0 | 29 | 0 | 0 | 0 |
| `payment_failure` | 0 | 0 | 0 | 30 | 0 | 0 |
| `refund_status` | 1 | 0 | 0 | 1 | 27 | 1 |
| `wrong_or_missing_item` | 0 | 0 | 1 | 0 | 0 | 29 |

## 5. Classifier 2: `all-MiniLM-L6-v2` (384-d) + PyTorch MLP (Test Macro-F1 = `0.9667`)
- Architecture: `Linear(384, 128) -> ReLU -> Dropout(0.3) -> Linear(128, 6)`
- Loss & Optimizer: `nn.CrossEntropyLoss()`, `Adam(lr=0.001, weight_decay=1e-4)` for 120 epochs.
- Regularization: `Dropout(0.3)` + `weight_decay=1e-4` to prevent memorizing template phrases on 720 training tickets.
- Final train accuracy: `0.9667` vs. test macro-F1: `0.9667`. Training loss drops steadily from `1.6916` (epoch 10) to `0.1671` (epoch 120) with minimal train-test gap, showing controlled generalization without severe overfitting.

### Training Loss Every 10 Epochs
| Epoch | Train Loss |
|---|---|
| 10 | 1.6916 |
| 20 | 1.5242 |
| 30 | 1.3018 |
| 40 | 1.0498 |
| 50 | 0.7937 |
| 60 | 0.5861 |
| 70 | 0.4283 |
| 80 | 0.3355 |
| 90 | 0.2653 |
| 100 | 0.2189 |
| 110 | 0.1934 |
| 120 | 0.1671 |

| Category | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| `app_or_account` | 0.9091 | 1.0000 | 0.9524 | 30 |
| `food_quality` | 1.0000 | 0.9333 | 0.9655 | 30 |
| `late_delivery` | 1.0000 | 0.9333 | 0.9655 | 30 |
| `payment_failure` | 1.0000 | 1.0000 | 1.0000 | 30 |
| `refund_status` | 0.9333 | 0.9333 | 0.9333 | 30 |
| `wrong_or_missing_item` | 0.9677 | 1.0000 | 0.9836 | 30 |

### Confusion Matrix (Classifier 2)
| True \ Pred | app_or_account | food_quality | late_delivery | payment_failure | refund_status | wrong_or_missing_item |
|---|---|---|---|---|---|---|
| `app_or_account` | 30 | 0 | 0 | 0 | 0 | 0 |
| `food_quality` | 1 | 28 | 0 | 0 | 1 | 0 |
| `late_delivery` | 1 | 0 | 28 | 0 | 1 | 0 |
| `payment_failure` | 0 | 0 | 0 | 30 | 0 | 0 |
| `refund_status` | 1 | 0 | 0 | 0 | 28 | 1 |
| `wrong_or_missing_item` | 0 | 0 | 0 | 0 | 0 | 30 |

## 6. Comparison & Error Analysis
| Category | Classifier 1 (TF-IDF + LR) F1 | Classifier 2 (MiniLM + MLP) F1 |
|---|---|---|
| `app_or_account` | 0.9180 | 0.9524 |
| `food_quality` | 0.9655 | 0.9655 |
| `late_delivery` | 0.9508 | 0.9655 |
| `payment_failure` | 0.9677 | 1.0000 |
| `refund_status` | 0.9474 | 0.9333 |
| `wrong_or_missing_item` | 0.9508 | 0.9836 |
| **Macro-F1** | **0.9500** | **0.9667** |

**Chosen routing classifier for Parts E & F:** **MiniLM + PyTorch MLP** (selected for higher/equal test macro-F1 and fast deterministic inference).

### Misclassified Test Tickets
- **Classifier 2 (MiniLM + MLP)** | True: `food_quality` | Pred: `app_or_account` | Text: `food quality was terrible, soggy and undercooked, also unable to update my delivery address in the application, kindly resolve` — *Cause:* Second distracting clause (`also ...`) introduced competing category keywords.
- **Classifier 2 (MiniLM + MLP)** | True: `late_delivery` | Pred: `refund_status` | Text: `My order is very late, it was supposed to arrive 54 minutes ago, also where is my refund!!! https://help.example.com/t/4665` — *Cause:* Second distracting clause (`also ...`) introduced competing category keywords.
- **Classifier 2 (MiniLM + MLP)** | True: `refund_status` | Pred: `wrong_or_missing_item` | Text: `Cancelled my order last week and the money has not returned, also they packed the wrong item and forgot the extra side, this is urgent!!!` — *Cause:* Second distracting clause (`also ...`) introduced competing category keywords.
- **Classifier 2 (MiniLM + MLP)** | True: `refund_status` | Pred: `app_or_account` | Text: `cancelled my order last week and the money has not returned, also the app crashes every time I open the cart, thanks order #ORD000755 @support #worstservice` — *Cause:* Second distracting clause (`also ...`) introduced competing category keywords.
- **Classifier 2 (MiniLM + MLP)** | True: `food_quality` | Pred: `refund_status` | Text: `The food was cold and tasted stale when it arrived, also i was promised a refund but nothing has come back to my account, this is urgent!!!` — *Cause:* Second distracting clause (`also ...`) introduced competing category keywords.
- **Classifier 2 (MiniLM + MLP)** | True: `late_delivery` | Pred: `app_or_account` | Text: `the delivery partner is taking forever and the tracker is stuck, also the promo code field does not load and the screen goes blank` — *Cause:* Second distracting clause (`also ...`) introduced competing category keywords.
