# Data Audit Report

## 1. Raw Dataset Overview
- **Shape:** 4080 rows x 21 columns
- **Exact duplicate rows:** 80
- **Unique orders after deduplication:** 4000
- **Distinct customers:** 1048
- **Target (`refund_requested == 1`) after deduplication:** 427 / 4000 (10.675%)

## 2. Schema & Missing Values (Raw `orders.csv`)
| Column | Dtype | Missing Count |
|---|---|---|
| `order_id` | `str` | 0 |
| `customer_id` | `str` | 0 |
| `order_date` | `str` | 0 |
| `order_hour` | `int64` | 0 |
| `city` | `str` | 0 |
| `city_tier` | `str` | 0 |
| `cuisine_category` | `str` | 0 |
| `membership_level` | `str` | 0 |
| `payment_mode` | `str` | 0 |
| `weather` | `str` | 0 |
| `items_count` | `int64` | 0 |
| `order_value_inr` | `int64` | 0 |
| `delivery_distance_km` | `float64` | 0 |
| `promised_eta_min` | `int64` | 0 |
| `actual_delivery_min` | `int64` | 0 |
| `restaurant_rating` | `float64` | 169 |
| `customer_age` | `float64` | 195 |
| `customer_tenure_days` | `int64` | 0 |
| `orders_last_90d` | `int64` | 0 |
| `avg_order_value_inr` | `int64` | 0 |
| `refund_requested` | `int64` | 0 |

## 3. Numeric Summary (`df.describe()` on Raw `orders.csv`)
| index | order_hour | items_count | order_value_inr | delivery_distance_km | promised_eta_min | actual_delivery_min | restaurant_rating | customer_age | customer_tenure_days | orders_last_90d | avg_order_value_inr | refund_requested |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| count | 4080.000 | 4080.000 | 4080.000 | 4080.000 | 4080.000 | 4080.000 | 3911.000 | 3885.000 | 4080.000 | 4080.000 | 4080.000 | 4080.000 |
| mean | 17.283 | 3.589 | 397.344 | 4.132 | 36.512 | 50.958 | 4.084 | 40.798 | 557.574 | 10.913 | 370.720 | 0.107 |
| std | 3.780 | 1.584 | 370.400 | 2.369 | 9.917 | 18.840 | 0.492 | 13.889 | 293.422 | 5.775 | 184.174 | 0.309 |
| min | 10.000 | 1.000 | 95.000 | 0.400 | 15.000 | 13.000 | 2.500 | 18.000 | 3.000 | 1.000 | 156.000 | 0.000 |
| 25% | 14.000 | 2.000 | 244.750 | 2.400 | 29.000 | 39.000 | 3.700 | 28.000 | 417.750 | 5.000 | 262.000 | 0.000 |
| 50% | 18.000 | 3.000 | 312.000 | 3.700 | 35.000 | 49.000 | 4.100 | 41.000 | 588.000 | 13.000 | 298.500 | 0.000 |
| 75% | 20.000 | 5.000 | 430.000 | 5.400 | 42.000 | 59.000 | 4.400 | 53.000 | 755.000 | 15.000 | 355.000 | 0.000 |
| max | 23.000 | 9.000 | 8874.000 | 14.000 | 80.000 | 290.000 | 5.000 | 65.000 | 1309.000 | 22.000 | 963.000 | 1.000 |

## 4. Cleaning & Feature Engineering Choices
- **Deduplication:** Removed 80 exact duplicate rows keeping the first occurrence (`keep='first'`), yielding 4000 unique orders.
- **Date parsing:** Parsed `order_date` from `DD-MM-YYYY` text into `datetime64` using explicit `format='%d-%m-%Y'`.
- **Missing value imputation:** Filled `restaurant_rating` (169 raw missing) with the median (4.1) and `customer_age` (195 raw missing) with the median (41.0). Median imputation is robust to skewness and preserves realistic scale without inventing extreme values.
- **High-value order outlier flag (`is_high_value_order`):** Flagged 410 orders outside the 1.5 x IQR fences of `order_value_inr` instead of deleting them. Deleting them would be wrong because high-value orders (including the 8 injected 4,500-9,000 INR orders and legitimate high-AOV orders) are real operational cases where refund risk and INR exposure matter most.
- **Distance binning (`distance_band`):** Used manual bin edges `[0.0, 2.0, 5.0, 8.0, 15.0]` with labels `['short', 'medium', 'long', 'very_long']` (`include_lowest=True`), covering the full `[0.4, 14.0]` km range with 0 missing values.
- **Ordinal encoding (`membership_level_code`):** Mapped `Basic -> 0`, `Silver -> 1`, `Gold -> 2`. Alphabetical integer encoding (`Basic=0, Gold=1, Silver=2`) would be wrong because it destroys the true loyalty progression (`Basic < Silver < Gold`) and misleads linear/distance models into treating `Gold` as intermediate between `Basic` and `Silver`.
- **No scaling in `build_features`:** Scaling is deferred to Part B (`train.py`) where the scaler is fitted on the 80% training split only. Computing scaling parameters on all rows would leak test-set distribution statistics into training and make test evaluation overly optimistic. (Note: by design, Part A median imputation/IQR fences and Part B customer segmentation use all rows, which is a known simplification.)
