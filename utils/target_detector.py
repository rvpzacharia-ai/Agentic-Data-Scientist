"""
Automatic Target Column Detection
Uses heuristic scoring to identify the most likely target column in a dataset.
Supports BOTH classification (binary/multi-class) AND regression targets.
Returns task_type alongside detection results.
"""

import re
import numpy as np
import pandas as pd

# ── Known target-column name patterns (CLASSIFICATION) ──
CLASSIFICATION_PATTERNS = [
    r"^target$", r"^label$", r"^class$", r"^y$", r"^output$",
    r"^churn$", r"^exited$", r"^survived$", r"^default$",
    r"^fraud$", r"^spam$", r"^diagnosis$", r"^result$",
    r"^is_", r"^has_", r"_target$", r"_label$", r"_class$",
    r"^status$", r"^outcome$", r"^response$", r"^purchase$",
    r"^click$", r"^convert", r"^attrition$", r"^dropout$",
    r"^positive$", r"^negative$", r"^approved$", r"^rejected$",
    r"^risk$", r"^category$", r"^type$", r"^grade$",
]

# ── Known target-column name patterns (REGRESSION) ──
# NOTE: "output" is intentionally NOT here — it's in classification only
REGRESSION_PATTERNS = [
    r"(?i)price", r"(?i)salary", r"(?i)cost", r"(?i)revenue",
    r"(?i)income", r"(?i)amount", r"(?i)value", r"(?i)rating",
    r"(?i)score$", r"(?i)count$", r"(?i)total$", r"(?i)profit",
    r"(?i)loss$", r"(?i)yield$", r"(?i)return$", r"(?i)wage",
    r"(?i)rent$", r"(?i)weight$", r"(?i)height$",
    r"(?i)distance", r"(?i)duration", r"(?i)demand",
    r"(?i)consumption", r"(?i)quantity",
    r"(?i)median", r"(?i)average", r"(?i)mean$",
    r"(?i)saleprice", r"(?i)sale_price", r"(?i)selling_price",
    r"(?i)market_value", r"(?i)house_price", r"(?i)home_price",
    r"(?i)estimate", r"(?i)prediction", r"(?i)forecast",
]

# ── Columns to always skip (IDs, metadata) ──
ID_PATTERNS = [
    r"(?i)^id$", r"(?i)_id$", r"(?i)^index$", r"(?i)^row",
    r"(?i)^customer", r"(?i)^name$", r"(?i)^first.?name",
    r"(?i)^last.?name", r"(?i)^email", r"(?i)^phone",
    r"(?i)^address", r"(?i)^zip", r"(?i)^postal",
    r"(?i)^date$", r"(?i)^timestamp", r"(?i)^created",
    r"(?i)^updated", r"(?i)^url$", r"(?i)^link$",
    r"(?i)^uuid", r"(?i)^guid", r"(?i)^key$",
    r"(?i)^serial", r"(?i)^ticket", r"(?i)^order.?id",
    r"(?i)^transaction.?id", r"(?i)^account.?id",
]

# ── Columns that are almost never targets (features/metadata) ──
# These get a HARD penalty to prevent false positives like "Street"
FEATURE_PATTERNS = [
    r"(?i)^street$", r"(?i)^city$", r"(?i)^state$", r"(?i)^country$",
    r"(?i)^region$", r"(?i)^neighborhood", r"(?i)^zone$",
    r"(?i)^description", r"(?i)^comment", r"(?i)^note",
    r"(?i)^year.?built", r"(?i)^year.?sold", r"(?i)^month",
    r"(?i)^day$", r"(?i)^year$", r"(?i)^hour$",
    r"(?i)^latitude", r"(?i)^longitude", r"(?i)^lat$", r"(?i)^lng$",
    r"(?i)^color$", r"(?i)^brand$", r"(?i)^model$",
    r"(?i)^code$", r"(?i)^number$", r"(?i)^lot", r"(?i)^area$",
    r"(?i)^condition", r"(?i)^quality", r"(?i)^style$",
    r"(?i)^material", r"(?i)^foundation", r"(?i)^heating",
    r"(?i)^cooling", r"(?i)^garage", r"(?i)^pool", r"(?i)^fence",
    r"(?i)^roof", r"(?i)^exterior", r"(?i)^basement",
    r"(?i)^porch", r"(?i)^deck", r"(?i)^fireplace",
    r"(?i)^electrical", r"(?i)^kitchen", r"(?i)^bathroom",
    r"(?i)^bedroom", r"(?i)^floor", r"(?i)^wall",
    r"(?i)^alley", r"(?i)^pave", r"(?i)^road",
    r"(?i)^land", r"(?i)^bldg", r"(?i)^misc",
]


def _infer_task_type(series: pd.Series) -> str:
    """Infer whether a column is classification or regression."""
    n_unique = series.nunique()
    dtype = series.dtype

    if n_unique == 2:
        return "classification"
    elif dtype == object or dtype.name == "category":
        return "classification"
    elif dtype in (np.int64, int) and n_unique <= 20:
        return "classification"
    elif dtype in (np.float64, np.int64, float, int) and n_unique > 20:
        return "regression"
    elif n_unique <= 20:
        return "classification"
    else:
        return "regression"


def detect_target(df: pd.DataFrame) -> tuple[str, float, str, str]:
    """
    Auto-detect the most likely target column using heuristic scoring.
    Supports both classification AND regression targets.

    Scoring signals:
      • Column name matches known classification patterns  (+50)
      • Column name matches known regression patterns      (+50)
      • Last column in the dataset                         (+25)
      • Binary column (exactly 2 unique values)            (+25)
      • Low cardinality (≤10 unique values)                (+10)
      • Integer type with few unique values                (+10)
      • Continuous numeric (regression candidate)          (+20)
      • Correlation signal (high avg corr with others)     (+15)
      • Known feature/metadata column                      (−40)
      • String/object with high cardinality (>50)          (−30)
      • Near-constant column (>98% one class)              (−40)
      • Constant column (1 unique value)                   (SKIP)
      • High null percentage (>50%)                        (−20)

    Returns:
        (column_name, confidence_0_to_100, reason_string, task_type)
        task_type is "classification" or "regression"
    """
    candidates: list[tuple[str, float, str, str]] = []
    n_rows = len(df)

    # ── Pre-compute correlation matrix for the correlation signal ──
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    corr_scores = {}
    if len(numeric_cols) > 1:
        try:
            corr_matrix = df[numeric_cols].corr().abs()
            for col in numeric_cols:
                others = [c for c in numeric_cols if c != col]
                if others:
                    corr_scores[col] = corr_matrix[col][others].mean()
        except Exception:
            pass  # Correlation fails on some edge-case data

    for col in df.columns:
        # Skip ID-like columns
        if any(re.search(pat, col) for pat in ID_PATTERNS):
            continue

        score = 0.0
        reasons: list[str] = []
        col_lower = col.lower().strip()
        n_unique = df[col].nunique()
        dtype = df[col].dtype

        # ── Constant column → never a target ──
        if n_unique <= 1:
            continue

        # ── Penalise known feature/metadata columns HARD ──
        if any(re.search(pat, col) for pat in FEATURE_PATTERNS):
            score -= 40
            reasons.append("Known feature/metadata column")

        # ── 1. Classification name matching ──
        matched_classification = False
        for pattern in CLASSIFICATION_PATTERNS:
            if re.search(pattern, col_lower):
                score += 50
                reasons.append(f"Classification pattern '{pattern}'")
                matched_classification = True
                break

        # ── 2. Regression name matching ──
        # Only apply if NOT already matched as classification (avoid double-counting)
        matched_regression = False
        if not matched_classification:
            for pattern in REGRESSION_PATTERNS:
                if re.search(pattern, col_lower):
                    score += 50
                    reasons.append(f"Regression pattern '{pattern}'")
                    matched_regression = True
                    break

        # ── 3. Last column bonus ──
        if col == df.columns[-1]:
            score += 25
            reasons.append("Last column in dataset")

        # ── 4. Binary column ──
        if n_unique == 2:
            score += 25
            reasons.append("Binary (2 unique values)")
        elif n_unique <= 10:
            score += 10
            reasons.append(f"Low cardinality ({n_unique} unique)")
        elif n_unique <= 20 and dtype in (np.int64, np.float64, int, float):
            score += 5
            reasons.append(f"Moderate cardinality ({n_unique} unique)")

        # ── 5. Integer type with few unique values ──
        if dtype in (np.int64, int) and n_unique <= 20:
            score += 10
            reasons.append("Integer type, few unique values")

        # ── 6. Continuous numeric = regression candidate ──
        if dtype in (np.float64, np.int64, float, int) and n_unique > 20:
            unique_ratio = n_unique / max(n_rows, 1)
            if unique_ratio > 0.05:
                score += 20
                reasons.append(f"Continuous numeric ({n_unique} unique, {unique_ratio:.0%} ratio)")

        # ── 7. Correlation signal (strongest statistical signal) ──
        if col in corr_scores:
            avg_corr = corr_scores[col]
            if avg_corr > 0.3:
                score += 15
                reasons.append(f"High avg correlation ({avg_corr:.2f})")
            elif avg_corr > 0.15:
                score += 5
                reasons.append(f"Moderate avg correlation ({avg_corr:.2f})")

        # ── 8. Penalise string/object with high cardinality ──
        if dtype == object and n_unique > 50:
            score -= 30
            reasons.append("High-cardinality text (unlikely target)")

        # ── 9. Class balance sanity check ──
        if n_unique <= 10:
            top_class_ratio = df[col].value_counts(normalize=True).iloc[0]
            if top_class_ratio > 0.98:
                score -= 40
                reasons.append(f"Near-constant ({top_class_ratio:.0%} one class)")

        # ── 10. Penalise high null percentage ──
        missing_pct = df[col].isnull().mean()
        if missing_pct > 0.5:
            score -= 20
            reasons.append(f"High missing rate ({missing_pct:.0%})")
        elif missing_pct == 0:
            score += 5
            reasons.append("No missing values")

        # ── 11. Cardinality ratio penalty (likely an ID) ──
        cardinality_ratio = n_unique / max(n_rows, 1)
        if cardinality_ratio > 0.95:
            score -= 50
            reasons.append("Near-unique values (likely ID column)")

        # ── Infer task type for this column ──
        task_type = _infer_task_type(df[col])

        if score > 0:
            candidates.append((col, score, "; ".join(reasons), task_type))

    if not candidates:
        last_col = df.columns[-1]
        task = _infer_task_type(df[last_col])
        return (last_col, 10.0, "Default: last column selected", task)

    candidates.sort(key=lambda x: x[1], reverse=True)
    best = candidates[0]
    confidence = min(best[1], 100.0)
    return (best[0], confidence, best[2], best[3])
