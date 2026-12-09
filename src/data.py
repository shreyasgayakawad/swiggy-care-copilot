"""Part A: Data loading, auditing, and cleaning for Swiggy Care Copilot."""
from __future__ import annotations

import os
import pandas as pd


def read_orders(path: str = os.path.join("data", "raw", "orders.csv")) -> pd.DataFrame:
    """Load orders CSV into a DataFrame."""
    return pd.read_csv(path)


def read_tickets(path: str = os.path.join("data", "raw", "tickets.csv")) -> pd.DataFrame:
    """Load tickets CSV into a DataFrame."""
    return pd.read_csv(path)


def audit_orders(df: pd.DataFrame) -> dict:
    """Return shape, dtypes, missing counts, exact duplicate count, and numeric describe."""
    return {
        "shape": df.shape,
        "dtypes": df.dtypes.astype(str).to_dict(),
        "missing": df.isna().sum().to_dict(),
        "duplicates": int(df.duplicated().sum()),
        "describe": df.describe(),
    }


def clean_orders(df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw orders: deduplicate, parse order_date, impute missing values, flag IQR outliers."""
    out = df.drop_duplicates(keep="first").copy()
    out["order_date"] = pd.to_datetime(out["order_date"], format="%d-%m-%Y")

    rating_median = float(out["restaurant_rating"].median())
    age_median = float(out["customer_age"].median())
    out["restaurant_rating"] = out["restaurant_rating"].fillna(rating_median)
    out["customer_age"] = out["customer_age"].fillna(age_median)

    q1 = float(out["order_value_inr"].quantile(0.25))
    q3 = float(out["order_value_inr"].quantile(0.75))
    iqr = q3 - q1
    lower_fence = q1 - 1.5 * iqr
    upper_fence = q3 + 1.5 * iqr
    out["is_high_value_order"] = (
        (out["order_value_inr"] < lower_fence) | (out["order_value_inr"] > upper_fence)
    )

    out = out.reset_index(drop=True)
    assert len(out) == 4000, f"Expected 4000 rows, got {len(out)}"
    assert int(out.isna().sum().sum()) == 0, "Cleaned orders still contain missing values"
    assert out["order_id"].is_unique, "Cleaned orders contain duplicate order_id"
    return out


def compute_eda_summary(raw_df: pd.DataFrame) -> dict:
    """Compute EDA statistics on raw orders for docs/eda_findings.md."""
    cols = ["order_value_inr", "delivery_distance_km", "actual_delivery_min", "restaurant_rating"]
    five_num = {}
    outliers = {}
    skewness = {}
    for col in cols:
        s = raw_df[col].dropna()
        q1 = float(s.quantile(0.25))
        q3 = float(s.quantile(0.75))
        iqr = q3 - q1
        lf = q1 - 1.5 * iqr
        uf = q3 + 1.5 * iqr
        five_num[col] = {
            "min": float(s.min()),
            "q1": q1,
            "median": float(s.median()),
            "q3": q3,
            "max": float(s.max()),
        }
        outliers[col] = {
            "lower_fence": lf,
            "upper_fence": uf,
            "count": int(((s < lf) | (s > uf)).sum()),
        }
        skewness[col] = float(s.skew())

    num_df = raw_df.select_dtypes(include="number")
    corr = (
        num_df.corr(numeric_only=True)["refund_requested"]
        .drop("refund_requested")
        .reindex(
            num_df.corr(numeric_only=True)["refund_requested"]
            .drop("refund_requested")
            .abs()
            .sort_values(ascending=False)
            .index
        )
    )

    refund_rates = {}
    for grp in ["city_tier", "payment_mode", "weather"]:
        g = raw_df.groupby(grp)["refund_requested"].agg(["count", "sum", "mean"]).reset_index()
        g["refund_rate_pct"] = (g["mean"] * 100).round(2)
        refund_rates[grp] = g

    return {
        "five_num": five_num,
        "outliers": outliers,
        "skewness": skewness,
        "correlations": corr,
        "refund_rates": refund_rates,
    }


def _df_to_markdown(df: pd.DataFrame, index: bool = False) -> str:
    """Render a DataFrame as a Markdown table without external dependencies."""
    work = df.reset_index() if index else df.copy()
    cols = [str(c) for c in work.columns]
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    rows = []
    for _, row in work.iterrows():
        vals = [f"{v:.3f}" if isinstance(v, float) else str(v) for v in row]
        rows.append("| " + " | ".join(vals) + " |")
    return "\n".join([header, sep] + rows)


def write_part_a_reports(raw_df: pd.DataFrame, clean_df: pd.DataFrame) -> None:
    """Write docs/data_audit.md and docs/eda_findings.md from actual computed stats."""
    from src.features import DISTANCE_BINS, DISTANCE_LABELS

    audit = audit_orders(raw_df)
    eda = compute_eda_summary(raw_df)

    lines = [
        "# Data Audit Report",
        "",
        "## 1. Raw Dataset Overview",
        f"- **Shape:** {audit['shape'][0]} rows x {audit['shape'][1]} columns",
        f"- **Exact duplicate rows:** {audit['duplicates']}",
        f"- **Unique orders after deduplication:** {len(clean_df)}",
        f"- **Distinct customers:** {clean_df['customer_id'].nunique()}",
        (
            f"- **Target (`refund_requested == 1`) after deduplication:** "
            f"{int(clean_df['refund_requested'].sum())} / {len(clean_df)} "
            f"({clean_df['refund_requested'].mean() * 100:.3f}%)"
        ),
        "",
        "## 2. Schema & Missing Values (Raw `orders.csv`)",
        "| Column | Dtype | Missing Count |",
        "|---|---|---|",
    ]
    for col, dt in audit["dtypes"].items():
        lines.append(f"| `{col}` | `{dt}` | {audit['missing'][col]} |")

    lines += [
        "",
        "## 3. Numeric Summary (`df.describe()` on Raw `orders.csv`)",
        _df_to_markdown(audit["describe"].round(3), index=True),
        "",
        "## 4. Cleaning & Feature Engineering Choices",
        f"- **Deduplication:** Removed {audit['duplicates']} exact duplicate rows keeping the first occurrence (`keep='first'`), yielding {len(clean_df)} unique orders.",
        "- **Date parsing:** Parsed `order_date` from `DD-MM-YYYY` text into `datetime64` using explicit `format='%d-%m-%Y'`.",
        (
            f"- **Missing value imputation:** Filled `restaurant_rating` "
            f"({audit['missing']['restaurant_rating']} raw missing) with the median ({clean_df['restaurant_rating'].median():.1f}) "
            f"and `customer_age` ({audit['missing']['customer_age']} raw missing) with the median ({clean_df['customer_age'].median():.1f}). "
            "Median imputation is robust to skewness and preserves realistic scale without inventing extreme values."
        ),
        (
            f"- **High-value order outlier flag (`is_high_value_order`):** Flagged {int(clean_df['is_high_value_order'].sum())} "
            "orders outside the 1.5 x IQR fences of `order_value_inr` instead of deleting them. Deleting them would be wrong because "
            "high-value orders (including the 8 injected 4,500-9,000 INR orders and legitimate high-AOV orders) are real operational cases "
            "where refund risk and INR exposure matter most."
        ),
        (
            f"- **Distance binning (`distance_band`):** Used manual bin edges `{DISTANCE_BINS}` with labels `{DISTANCE_LABELS}` "
            "(`include_lowest=True`), covering the full `[0.4, 14.0]` km range with 0 missing values."
        ),
        (
            "- **Ordinal encoding (`membership_level_code`):** Mapped `Basic -> 0`, `Silver -> 1`, `Gold -> 2`. "
            "Alphabetical integer encoding (`Basic=0, Gold=1, Silver=2`) would be wrong because it destroys the true loyalty progression "
            "(`Basic < Silver < Gold`) and misleads linear/distance models into treating `Gold` as intermediate between `Basic` and `Silver`."
        ),
        (
            "- **No scaling in `build_features`:** Scaling is deferred to Part B (`train.py`) where the scaler is fitted on the 80% training split only. "
            "Computing scaling parameters on all rows would leak test-set distribution statistics into training and make test evaluation overly optimistic. "
            "(Note: by design, Part A median imputation/IQR fences and Part B customer segmentation use all rows, which is a known simplification.)"
        ),
    ]
    os.makedirs("docs", exist_ok=True)
    with open(os.path.join("docs", "data_audit.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    e_lines = [
        "# Exploratory Data Analysis Findings (Raw `orders.csv`)",
        "",
        "## (a) Five-Number Summary & Skewness",
        "| Column | Min | Q1 | Median | Q3 | Max | Skewness |",
        "|---|---|---|---|---|---|---|",
    ]
    for col, stats in eda["five_num"].items():
        e_lines.append(
            f"| `{col}` | {stats['min']:.2f} | {stats['q1']:.2f} | {stats['median']:.2f} | "
            f"{stats['q3']:.2f} | {stats['max']:.2f} | {eda['skewness'][col]:.3f} |"
        )
    most_skewed = max(eda["skewness"].items(), key=lambda kv: abs(kv[1]))
    e_lines += [
        "",
        (
            f"**Most skewed column:** `{most_skewed[0]}` (skewness = {most_skewed[1]:.3f}), because a small tail of extreme high-value orders "
            "(including the 8 injected 4,500-9,000 INR outliers) pulls the right tail far above the median."
        ),
        "",
        "## (b) Outliers by 1.5 x IQR Rule",
        "| Column | Lower Fence | Upper Fence | Outlier Count |",
        "|---|---|---|---|",
    ]
    for col, st in eda["outliers"].items():
        e_lines.append(f"| `{col}` | {st['lower_fence']:.2f} | {st['upper_fence']:.2f} | {st['count']} |")

    e_lines += [
        "",
        "## (c) Correlation with `refund_requested` (Sorted by |r|)",
        "| Numeric Column | Pearson Correlation | |r| |",
        "|---|---|---|",
    ]
    for col, val in eda["correlations"].items():
        e_lines.append(f"| `{col}` | {val:.4f} | {abs(val):.4f} |")

    e_lines += [
        "",
        "## (d) Refund Rate by Group",
    ]
    for grp, gdf in eda["refund_rates"].items():
        e_lines.append(f"### By `{grp}`")
        e_lines.append(_df_to_markdown(gdf, index=False))
        e_lines.append("")

    with open(os.path.join("docs", "eda_findings.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(e_lines) + "\n")


if __name__ == "__main__":
    raw = read_orders()
    audit = audit_orders(raw)
    print("Audit shape:", audit["shape"], "duplicates:", audit["duplicates"])
    print("Missing:", audit["missing"])
    clean = clean_orders(raw)
    os.makedirs(os.path.join("data", "processed"), exist_ok=True)
    out_path = os.path.join("data", "processed", "orders_clean.csv")
    clean.to_csv(out_path, index=False)
    write_part_a_reports(raw, clean)
    print("Saved cleaned orders:", clean.shape, "to", out_path)
