# API Request Log & Batch vs. Real-Time Benchmark

## 1. Server Start-Up Command
```bash
uvicorn app:app --host 127.0.0.1 --port 8000
```

## 2. Health Check (`GET /health` -> HTTP 200, 2.25 ms)
```json
{
  "status": "ok",
  "model_version": "v2",
  "risk_threshold": 0.2
}
```

## POST /predict-risk
### Valid order (ORD000001) (HTTP 200, 42.37 ms)
**Request:**
```json
{
  "order_id": "ORD001627",
  "customer_id": "C0878",
  "order_date": "2026-03-16",
  "order_hour": 22,
  "city": "Mumbai",
  "city_tier": "Metro",
  "cuisine_category": "Biryani",
  "membership_level": "Silver",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 4,
  "order_value_inr": 864,
  "delivery_distance_km": 3.0,
  "promised_eta_min": 33,
  "actual_delivery_min": 57,
  "restaurant_rating": 3.4,
  "customer_age": 29.0,
  "customer_tenure_days": 654,
  "orders_last_90d": 4,
  "avg_order_value_inr": 766,
  "is_high_value_order": true
}
```
**Response:**
```json
{
  "risk_probability": 0.22421886026859283,
  "risk_threshold": 0.2,
  "is_high_risk": true,
  "model_version": "v2"
}
```

### Valid order #2 (HTTP 200, 22.90 ms)
**Request:**
```json
{
  "order_id": "ORD003968",
  "customer_id": "C0647",
  "order_date": "2026-04-06",
  "order_hour": 20,
  "city": "Mumbai",
  "city_tier": "Metro",
  "cuisine_category": "Fast Food",
  "membership_level": "Gold",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 3,
  "order_value_inr": 288,
  "delivery_distance_km": 4.9,
  "promised_eta_min": 40,
  "actual_delivery_min": 61,
  "restaurant_rating": 4.1,
  "customer_age": 55.0,
  "customer_tenure_days": 673,
  "orders_last_90d": 14,
  "avg_order_value_inr": 223,
  "is_high_value_order": false
}
```
**Response:**
```json
{
  "risk_probability": 0.10750839114189148,
  "risk_threshold": 0.2,
  "is_high_risk": false,
  "model_version": "v2"
}
```

### Invalid payload (items_count=0) (HTTP 422, 1.90 ms)
**Request:**
```json
{
  "order_id": "ORD001627",
  "customer_id": "C0878",
  "order_date": "2026-03-16",
  "order_hour": 22,
  "city": "Mumbai",
  "city_tier": "Metro",
  "cuisine_category": "Biryani",
  "membership_level": "Silver",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 0,
  "order_value_inr": 864,
  "delivery_distance_km": 3.0,
  "promised_eta_min": 33,
  "actual_delivery_min": 57,
  "restaurant_rating": 3.4,
  "customer_age": 29.0,
  "customer_tenure_days": 654,
  "orders_last_90d": 4,
  "avg_order_value_inr": 766,
  "is_high_value_order": true
}
```
**Response:**
```json
{
  "detail": [
    {
      "type": "greater_than_equal",
      "loc": [
        "body",
        "items_count"
      ],
      "msg": "Input should be greater than or equal to 1",
      "input": 0,
      "ctx": {
        "ge": 1
      }
    }
  ]
}
```

## POST /triage
### Valid late delivery ticket (HTTP 200, 1327.91 ms)
**Request:**
```json
{
  "text": "My order is delayed by 45 minutes and still not here"
}
```
**Response:**
```json
{
  "category": "late_delivery",
  "confidence": 0.984083354473114
}
```

### Valid payment failure ticket (HTTP 200, 9.66 ms)
**Request:**
```json
{
  "text": "Money debited via UPI but order not confirmed"
}
```
**Response:**
```json
{
  "category": "payment_failure",
  "confidence": 0.9440844655036926
}
```

### Invalid empty text (HTTP 422, 1.11 ms)
**Request:**
```json
{
  "text": "   "
}
```
**Response:**
```json
{
  "detail": [
    {
      "type": "value_error",
      "loc": [
        "body",
        "text"
      ],
      "msg": "Value error, text must not be empty or whitespace",
      "input": "   ",
      "ctx": {
        "error": {}
      }
    }
  ]
}
```

## POST /ask
### Valid order compensation query (HTTP 200, 58.40 ms)
**Request:**
```json
{
  "message": "ORD000266 was very late, what do I get?",
  "session_id": "s1"
}
```
**Response:**
```json
{
  "session_id": "s1",
  "answer": "Order ORD000266 arrived 104 minutes after the promised ETA (promised 30 min, actual 134 min), so you are eligible for INR 100 wallet credit under policy P01. [P01]",
  "category": "late_delivery",
  "tools_called": [
    "get_order_details",
    "check_delay_compensation",
    "predict_refund_risk"
  ],
  "trace": [
    {
      "thought": "Valid order ID ORD000266 identified (category=late_delivery); looking up order details first.",
      "action": "get_order_details",
      "action_input": {
        "order_id": "ORD000266"
      },
      "observation": {
        "order_id": "ORD000266",
        "city": "Bengaluru",
        "payment_mode": "UPI",
        "promised_eta_min": 30,
        "actual_delivery_min": 134,
        "delay_min": 104,
        "order_value_inr": 406,
        "membership_level": "Gold"
      }
    },
    {
      "thought": "Order ORD000266 found; checking delay compensation under policy P01.",
      "action": "check_delay_compensation",
      "action_input": {
        "order_id": "ORD000266"
      },
      "observation": {
        "order_id": "ORD000266",
        "delay_min": 104,
        "compensation_inr": 100,
        "policy_id": "P01"
      }
    },
    {
      "thought": "Scoring refund risk for order ORD000266 with model_v2.",
      "action": "predict_refund_risk",
      "action_input": {
        "order_id": "ORD000266"
      },
      "observation": {
        "order_id": "ORD000266",
        "risk_probability": 0.7734830975532532,
        "risk_threshold": 0.2,
        "is_high_risk": true
      }
    }
  ]
}
```

### Valid policy query (HTTP 200, 36.66 ms)
**Request:**
```json
{
  "message": "How long does a card refund take?",
  "session_id": "s1"
}
```
**Response:**
```json
{
  "session_id": "s1",
  "answer": "Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02]",
  "category": "refund_status",
  "tools_called": [
    "search_policy"
  ],
  "trace": [
    {
      "thought": "No order ID in message (category=refund_status); searching policy handbook.",
      "action": "search_policy",
      "action_input": {
        "query": "How long does a card refund take?"
      },
      "observation": [
        {
          "id": "P02",
          "text": "## P02 - Refund Timelines\nApproved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed.",
          "score": 0.7221833702481465
        },
        {
          "id": "P01",
          "text": "## P01 - Late Delivery Compensation\nWhen an order arrives 30 minutes or more after the promised ETA, the customer receives a 50 INR wallet credit. When it arrives 60 minutes or more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request.",
          "score": 0.3789563768347594
        },
        {
          "id": "P05",
          "text": "## P05 - Failed Payments with Amount Deducted\nIf money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours. If the reversal has not appeared after 48 hours, the customer should contact care with the transaction reference.",
          "score": 0.37238784627830895
        }
      ]
    }
  ]
}
```

### Invalid blank message (HTTP 422, 1.46 ms)
**Request:**
```json
{
  "message": "   ",
  "session_id": "s1"
}
```
**Response:**
```json
{
  "detail": [
    {
      "type": "value_error",
      "loc": [
        "body",
        "message"
      ],
      "msg": "Value error, field must not be empty or whitespace",
      "input": "   ",
      "ctx": {
        "error": {}
      }
    }
  ]
}
```

## Batch vs. Real-Time Prediction Timing
| Mode | Workload | Total Time (ms) | Per-Order Time (ms) |
|---|---|---|---|
| Real-time (`predict_one`) | 100 sequential orders | 1945.41 | 19.454 |
| Batch (`predict_batch`) | 4,000 orders (CSV to CSV) | 82.72 | 0.0207 |

Use **`predict_one`** for live care-agent chats (`/ask`) and real-time order-risk checks (`/predict-risk`), where a single order arrives at a time and needs an immediate response in ~20 ms. Use **`predict_batch`** for scheduled nightly or hourly sweeps across thousands of active orders to flag high-risk deliveries for proactive care outreach, where vectorized feature building and inference cut per-order cost dramatically.
