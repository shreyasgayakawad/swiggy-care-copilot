# Exploratory Data Analysis Findings (Raw `orders.csv`)

## (a) Five-Number Summary & Skewness
| Column | Min | Q1 | Median | Q3 | Max | Skewness |
|---|---|---|---|---|---|---|
| `order_value_inr` | 95.00 | 244.75 | 312.00 | 430.00 | 8874.00 | 12.342 |
| `delivery_distance_km` | 0.40 | 2.40 | 3.70 | 5.40 | 14.00 | 1.059 |
| `actual_delivery_min` | 13.00 | 39.00 | 49.00 | 59.00 | 290.00 | 2.629 |
| `restaurant_rating` | 2.50 | 3.70 | 4.10 | 4.40 | 5.00 | -0.139 |

**Most skewed column:** `order_value_inr` (skewness = 12.342), because a small tail of extreme high-value orders (including the 8 injected 4,500-9,000 INR outliers) pulls the right tail far above the median.

## (b) Outliers by 1.5 x IQR Rule
| Column | Lower Fence | Upper Fence | Outlier Count |
|---|---|---|---|
| `order_value_inr` | -33.12 | 707.88 | 421 |
| `delivery_distance_km` | -2.10 | 9.90 | 106 |
| `actual_delivery_min` | 9.00 | 89.00 | 108 |
| `restaurant_rating` | 2.65 | 5.45 | 13 |

## (c) Correlation with `refund_requested` (Sorted by |r|)
| Numeric Column | Pearson Correlation | |r| |
|---|---|---|
| `actual_delivery_min` | 0.3343 | 0.3343 |
| `restaurant_rating` | -0.1204 | 0.1204 |
| `order_hour` | 0.0769 | 0.0769 |
| `items_count` | 0.0512 | 0.0512 |
| `orders_last_90d` | -0.0337 | 0.0337 |
| `avg_order_value_inr` | 0.0334 | 0.0334 |
| `delivery_distance_km` | 0.0197 | 0.0197 |
| `promised_eta_min` | 0.0170 | 0.0170 |
| `customer_tenure_days` | -0.0154 | 0.0154 |
| `customer_age` | -0.0062 | 0.0062 |
| `order_value_inr` | 0.0004 | 0.0004 |

## (d) Refund Rate by Group
### By `city_tier`
| city_tier | count | sum | mean | refund_rate_pct |
| --- | --- | --- | --- | --- |
| Metro | 3242 | 326 | 0.101 | 10.060 |
| Tier-2 | 838 | 110 | 0.131 | 13.130 |

### By `payment_mode`
| payment_mode | count | sum | mean | refund_rate_pct |
| --- | --- | --- | --- | --- |
| Card | 758 | 83 | 0.109 | 10.950 |
| Cash on Delivery | 696 | 84 | 0.121 | 12.070 |
| UPI | 2208 | 221 | 0.100 | 10.010 |
| Wallet | 418 | 48 | 0.115 | 11.480 |

### By `weather`
| weather | count | sum | mean | refund_rate_pct |
| --- | --- | --- | --- | --- |
| Clear | 3299 | 323 | 0.098 | 9.790 |
| Rain | 781 | 113 | 0.145 | 14.470 |

