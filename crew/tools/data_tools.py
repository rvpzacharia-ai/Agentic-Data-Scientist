"""
CrewAI Tools — Data Science Pipeline  (v3 — feature selection + tuning added)
Each @tool function modifies the shared DatasetStore and returns a text summary.
These tools are called by CrewAI agents during the pipeline run.

FIXES vs v1:
  encode_categorical_variables:
    - Binary nominal (n_unique == 2) now uses One-Hot (drop_first=False) → net +1 col
    - Ordinal patterns (low/medium/high etc.) now use Ordinal Encoding, net 0 cols
    - Returns structured JSON so LLM reads exact facts, stops hallucinating
  scale_numeric_variables:
    - Returns FULL column list, never truncated — LLM can count exactly
  train_and_evaluate_models (NEW in v3):
    - Feature selection via SelectKBest (top-K features by ANOVA F-score)
    - Hyperparameter tuning on best model via RandomizedSearchCV
    - Warns in report if model "Needs optimization"
"""

import json
import logging

import numpy as np
import pandas as pd
from crewai.tools import tool
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.feature_selection import SelectKBest, f_classif, f_regression
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder, StandardScaler

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════════
# JSON Serialization Helper
# ═══════════════════════════════════════════════════════════════════════════════
def _sanitize(obj):
    """
    Recursively convert numpy scalar types → native Python so json.dumps()
    never raises 'Object of type bool_/int64/float64 is not JSON serializable'.
    """
    if isinstance(obj, dict):
        return {k: _sanitize(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [_sanitize(i) for i in obj]
    elif isinstance(obj, np.bool_):
        return bool(obj)
    elif isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return _sanitize(obj.tolist())
    else:
        return obj


# ═══════════════════════════════════════════════════════════════════════════════
# Ordinal Pattern Registry
# Maps frozenset of (lowercased) unique values → ordered list low→high
# Add more patterns here as needed.
# ═══════════════════════════════════════════════════════════════════════════════
_ORDINAL_PATTERNS: list[tuple[frozenset, list]] = [
    (frozenset({"low", "medium", "high"}),
     ["low", "medium", "high"]),
    (frozenset({"very low", "low", "medium", "high", "very high"}),
     ["very low", "low", "medium", "high", "very high"]),
    (frozenset({"never", "rarely", "sometimes", "often", "always"}),
     ["never", "rarely", "sometimes", "often", "always"]),
    (frozenset({"never", "sometimes", "often", "always"}),
     ["never", "sometimes", "often", "always"]),
    (frozenset({"none", "low", "medium", "high"}),
     ["none", "low", "medium", "high"]),
    (frozenset({"poor", "fair", "good", "excellent"}),
     ["poor", "fair", "good", "excellent"]),
    (frozenset({"strongly disagree", "disagree", "neutral", "agree", "strongly agree"}),
     ["strongly disagree", "disagree", "neutral", "agree", "strongly agree"]),
    (frozenset({"disagree", "neutral", "agree"}),
     ["disagree", "neutral", "agree"]),
    (frozenset({"beginner", "intermediate", "advanced"}),
     ["beginner", "intermediate", "advanced"]),
    (frozenset({"small", "medium", "large"}),
     ["small", "medium", "large"]),
    (frozenset({"yes", "no"}),          # treat binary yes/no as ordinal (0/1)
     ["no", "yes"]),
]


def _detect_ordinal(series: pd.Series) -> list | None:
    """
    Returns the ordered list for ordinal encoding if the column's unique
    values match a known ordinal pattern, else None.
    Comparison is case-insensitive and strips whitespace.
    """
    unique_vals = frozenset(v.strip().lower() for v in series.dropna().unique().astype(str))
    for pattern_set, order in _ORDINAL_PATTERNS:
        if unique_vals == pattern_set:
            return order
        # Subset match: column may have only some levels present
        if unique_vals and unique_vals.issubset(pattern_set):
            return [v for v in order if v in unique_vals]
    return None


# ═══════════════════════════════════════════════════════════════════════════════
# Shared State
# ═══════════════════════════════════════════════════════════════════════════════
class DatasetStore:
    """Global mutable state shared across all CrewAI tools."""

    df: pd.DataFrame = None
    target_col: str = None

    # Snapshots for the Streamlit dashboard
    raw_df: pd.DataFrame = None
    cleaned_df: pd.DataFrame = None
    engineered_df: pd.DataFrame = None

    # Reports consumed by dashboard cards / charts
    cleaning_report: dict = {}
    engineering_report: dict = {}
    evaluation_report: dict = {}
    eval_results_df: pd.DataFrame = None

    # Model artefacts
    best_model_obj = None
    feature_names: list = []
    confusion_mat = None

    @classmethod
    def reset(cls, df: pd.DataFrame, target_col: str):
        """Reset all state for a fresh pipeline run."""
        cls.df = df.copy()
        cls.raw_df = df.copy()
        cls.target_col = target_col
        cls.cleaned_df = None
        cls.engineered_df = None
        cls.cleaning_report = {
            "original_shape": df.shape,
            "cleaned_shape": df.shape,
            "duplicates_removed": 0,
            "missing_value_actions": [],
            "outlier_actions": [],
            "cleaning_log": [],
            "xai_justification": None,
        }
        cls.engineering_report = {
            "original_columns": [c for c in df.columns if c != target_col],
            "final_columns": [c for c in df.columns if c != target_col],
            "new_features": 0,
            "engineering_log": [],
            "scaled_columns": [],
            "xai_justification": None,
        }
        cls.evaluation_report = {}
        cls.eval_results_df = None
        cls.best_model_obj = None
        cls.feature_names = []
        cls.confusion_mat = None

    @classmethod
    def snapshot_cleaned(cls):
        cls.cleaned_df = cls.df.copy()
        cls.cleaning_report["cleaned_shape"] = cls.df.shape

    @classmethod
    def snapshot_engineered(cls):
        cls.engineered_df = cls.df.copy()
        cls.engineering_report["final_columns"] = list(cls.df.columns)
        cls.engineering_report["new_features"] = (
            len(cls.df.columns) - len(cls.engineering_report["original_columns"])
        )


# ═══════════════════════════════════════════════════════════════════════════════
# CLEANING TOOLS  (unchanged from v1)
# ═══════════════════════════════════════════════════════════════════════════════

@tool("Get Dataset Profile")
def get_dataset_profile() -> str:
    """Returns a summary profile of the dataset: shape, column types, missing values, and duplicate count. Use this first to understand the data before cleaning or engineering."""
    if DatasetStore.df is None:
        return "Error: No dataset loaded."
    df = DatasetStore.df
    profile = {
        "shape": list(df.shape),
        "total_columns": df.shape[1],
        "total_rows": df.shape[0],
        "columns": list(df.columns),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "missing_values": {
            col: int(cnt) for col, cnt in df.isnull().sum().items() if cnt > 0
        },
        "duplicates": int(df.duplicated().sum()),
        "target_column": DatasetStore.target_col,
    }
    return json.dumps(_sanitize(profile), indent=2)


@tool("Fix Data Types")
def fix_data_types() -> str:
    """Converts text columns that are >80% numeric into proper numeric types. Run this before handling missing values."""
    if DatasetStore.df is None:
        return "Error: No dataset loaded."
    df = DatasetStore.df
    msgs = []
    for col in df.columns:
        if df[col].dtype == object:
            converted = pd.to_numeric(df[col], errors="coerce")
            if converted.notna().sum() > 0.8 * df[col].notna().sum():
                df[col] = converted
                msgs.append(f"Converted '{col}' from text to numeric.")
    DatasetStore.df = df
    report = " ".join(msgs) if msgs else "No data type fixes needed."
    DatasetStore.cleaning_report["cleaning_log"].extend(msgs)
    return report


@tool("Remove Duplicates")
def remove_duplicates() -> str:
    """Removes duplicate rows from the dataset."""
    if DatasetStore.df is None:
        return "Error: No dataset loaded."
    initial = len(DatasetStore.df)
    DatasetStore.df = DatasetStore.df.drop_duplicates()
    removed = initial - len(DatasetStore.df)
    DatasetStore.cleaning_report["duplicates_removed"] = removed
    msg = f"Removed {removed} duplicate rows." if removed else "No duplicates found."
    DatasetStore.cleaning_report["cleaning_log"].append(msg)
    return msg


@tool("Handle Missing Values")
def handle_missing_values() -> str:
    """Fills missing values: numeric columns → median, categorical → mode. Drops columns with >60% missing."""
    if DatasetStore.df is None:
        return "Error: No dataset loaded."
    df = DatasetStore.df
    msgs = []
    mv_actions = []
    for col in list(df.columns):
        missing = df[col].isnull().sum()
        if missing == 0:
            continue
        pct = missing / len(df) * 100
        if pct > 60:
            df = df.drop(columns=[col])
            msg = f"Dropped '{col}' ({pct:.0f}% missing)."
        elif df[col].dtype in (np.float64, np.int64, float, int):
            fill = df[col].median()
            df[col] = df[col].fillna(fill)
            msg = f"Filled '{col}' with median ({fill:.4g}) — {missing} fixed."
        else:
            mode_val = df[col].mode()[0] if not df[col].mode().empty else "Unknown"
            df[col] = df[col].fillna(mode_val)
            msg = f"Filled '{col}' with mode ('{mode_val}') — {missing} fixed."
        msgs.append(msg)
        mv_actions.append({"column": col, "missing": int(missing), "pct": round(pct, 1), "action": msg})
    DatasetStore.df = df
    DatasetStore.cleaning_report["cleaning_log"].extend(msgs)
    DatasetStore.cleaning_report["missing_value_actions"] = mv_actions
    return " ".join(msgs) if msgs else "No missing values."


@tool("Handle Outliers")
def handle_outliers() -> str:
    """Caps outliers in numeric columns using IQR method (2.5× IQR bounds)."""
    if DatasetStore.df is None:
        return "Error: No dataset loaded."
    df = DatasetStore.df
    msgs = []
    outlier_actions = []
    for col in df.select_dtypes(include=[np.number]).columns:
        Q1, Q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        IQR = Q3 - Q1
        if IQR == 0:
            continue
        lower, upper = Q1 - 2.5 * IQR, Q3 + 2.5 * IQR
        mask = (df[col] < lower) | (df[col] > upper)
        n_out = mask.sum()
        if n_out > 0:
            df[col] = df[col].clip(lower=lower, upper=upper)
            msg = f"Capped {n_out} outlier(s) in '{col}' [{lower:.1f}, {upper:.1f}]."
            msgs.append(msg)
            outlier_actions.append({"column": col, "outliers": int(n_out)})
    DatasetStore.df = df
    DatasetStore.cleaning_report["cleaning_log"].extend(msgs)
    DatasetStore.cleaning_report["outlier_actions"] = outlier_actions
    DatasetStore.snapshot_cleaned()
    return " ".join(msgs) if msgs else "No outliers detected."


# ═══════════════════════════════════════════════════════════════════════════════
# FEATURE ENGINEERING TOOLS  ← FIXED in v2
# ═══════════════════════════════════════════════════════════════════════════════

@tool("Encode Categorical Variables")
def encode_categorical_variables() -> str:
    """
    Encodes all categorical columns using the correct strategy per column type:
      - ORDINAL ENCODING  : columns whose unique values match a known ordinal
                            pattern (e.g. low/medium/high). In-place replacement,
                            net column change = 0. Column is then numeric.
      - ONE-HOT ENCODING  : all other nominal categorical columns (including
                            binary columns like gender). Original column is
                            dropped, N_unique new binary columns are added.
                            Net change = +N_unique - 1 per column.
      - LABEL ENCODING    : columns with >10 unique values (high cardinality).
                            In-place replacement, net column change = 0.
    The target column is always excluded from encoding.
    Returns a JSON object with per-column encoding details and exact column counts.
    """
    if DatasetStore.df is None:
        return "Error: No dataset loaded."

    df = DatasetStore.df.copy()
    target_col = DatasetStore.target_col

    # Separate target so it is never touched
    target_series = None
    if target_col and target_col in df.columns:
        target_series = df.pop(target_col)

    cols_before = list(df.columns)
    n_before = len(cols_before)

    cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()

    encoding_details = []   # one dict per processed column
    log_msgs = []

    for col in cat_cols:
        n_unique = df[col].nunique()
        uniqueness_ratio = n_unique / max(len(df), 1)

        # ── Drop near-unique identifier columns (Name, PassengerId, Ticket etc.) ──
        if uniqueness_ratio > 0.5 and n_unique > 20:
            df = df.drop(columns=[col])
            log_msgs.append(
                f"Dropped '{col}' — near-unique identifier "
                f"({n_unique} unique, {uniqueness_ratio:.0%} ratio, no predictive value)."
            )
            encoding_details.append({
                "column": col, "encoding": "Dropped",
                "reason": "Near-unique identifier",
                "net_column_change": -1,
            })
            continue

        unique_vals = sorted(df[col].dropna().unique().astype(str).tolist())

        # ── Strategy 1: High-cardinality → Label Encoding ──
        if n_unique > 10:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            detail = {
                "column": col,
                "encoding": "Label Encoding",
                "reason": f"High cardinality ({n_unique} unique values > 10 threshold)",
                "unique_values": n_unique,
                "net_column_change": 0,
                "new_columns_created": [],
            }
            log_msgs.append(f"Label-encoded '{col}' ({n_unique} unique values, high-cardinality).")

        # ── Strategy 2: Known ordinal pattern → Ordinal Encoding ──
        elif _detect_ordinal(df[col]) is not None:
            order = _detect_ordinal(df[col])
            # Map original case to lowercase order position
            lower_map = {v.strip().lower(): i for i, v in enumerate(order)}
            df[col] = df[col].astype(str).str.strip().str.lower().map(lower_map)
            detail = {
                "column": col,
                "encoding": "Ordinal Encoding",
                "reason": f"Matched known ordinal pattern: {order}",
                "unique_values": n_unique,
                "ordinal_mapping": {v: lower_map[v] for v in lower_map},
                "net_column_change": 0,
                "new_columns_created": [],
            }
            log_msgs.append(
                f"Ordinal-encoded '{col}' with order {order} (net 0 column change)."
            )

        # ── Strategy 3: Nominal (including binary) → One-Hot Encoding ──
        else:
            # drop_first=False keeps all N categories as separate binary columns
            dummies = pd.get_dummies(df[col], prefix=col, drop_first=False)
            df = pd.concat([df.drop(columns=[col]), dummies], axis=1)
            new_col_names = list(dummies.columns)
            net_change = len(new_col_names) - 1   # dropped original (1), added N
            detail = {
                "column": col,
                "encoding": "One-Hot Encoding",
                "reason": (
                    "Binary nominal column — one-hot preserves both categories"
                    if n_unique == 2
                    else f"Nominal column with {n_unique} unique values (≤ 10, no ordinal pattern)"
                ),
                "unique_values": n_unique,
                "net_column_change": net_change,
                "new_columns_created": new_col_names,
            }
            log_msgs.append(
                f"One-hot encoded '{col}' → {new_col_names} (net {net_change:+d} columns)."
            )

        encoding_details.append(detail)

    # Reattach target at the end
    if target_series is not None:
        df[target_col] = target_series.values

    DatasetStore.df = df
    DatasetStore.engineering_report["engineering_log"].extend(log_msgs)

    cols_after = [c for c in df.columns if c != target_col]
    n_after = len(cols_after)
    total_net = n_after - n_before

    # ── Rich JSON return so LLM cannot hallucinate ──
    result = {
        "status": "completed",
        "columns_before_encoding": n_before,
        "columns_after_encoding": n_after,
        "total_net_column_change": total_net,
        "columns_processed": len(encoding_details),
        "encoding_details": encoding_details,
        "IMPORTANT_NOTE": (
            "Report ONLY the encoding names and numbers from this JSON. "
            "Do NOT infer or guess. Label Encoding never reduces column count. "
            "net_column_change per row shows exact dimensionality impact."
        ),
    }
    return json.dumps(_sanitize(result), indent=2)


@tool("Scale Numeric Variables")
def scale_numeric_variables() -> str:
    """
    Scales numeric columns using StandardScaler.
    Binary one-hot columns (only 0/1 values) are automatically skipped.
    The target column is excluded.
    Returns a JSON object with the EXACT list of scaled columns and counts —
    never truncated, so the LLM can count precisely.
    """
    if DatasetStore.df is None:
        return "Error: No dataset loaded."

    df = DatasetStore.df.copy()
    target_col = DatasetStore.target_col

    target_series = None
    if target_col and target_col in df.columns:
        target_series = df.pop(target_col)

    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    # Skip binary columns (one-hot dummies) and constant columns
    cols_to_scale = [
        c for c in num_cols
        if df[c].std() > 0
        and (df[c].max() - df[c].min()) > 1   # binary 0/1 cols have range == 1
    ]
    cols_skipped_binary = [
        c for c in num_cols
        if set(df[c].dropna().unique()).issubset({0, 1, 0.0, 1.0})
    ]
    cols_skipped_constant = [
        c for c in num_cols
        if df[c].std() == 0
    ]

    if cols_to_scale:
        scaler = StandardScaler()
        df[cols_to_scale] = scaler.fit_transform(df[cols_to_scale])

    if target_series is not None:
        df[target_col] = target_series.values

    DatasetStore.df = df
    DatasetStore.engineering_report["scaled_columns"] = cols_to_scale
    DatasetStore.engineering_report["engineering_log"].append(
        f"Scaled {len(cols_to_scale)} columns using StandardScaler."
    )
    DatasetStore.snapshot_engineered()

    # ── Rich JSON return — FULL lists, never truncated ──
    result = {
        "status": "completed",
        "scaler_used": "StandardScaler (zero mean, unit variance)",
        "columns_scaled_count": len(cols_to_scale),
        "columns_scaled": cols_to_scale,          # FULL list
        "columns_skipped_binary_onehot": cols_skipped_binary,
        "columns_skipped_constant": cols_skipped_constant,
        "IMPORTANT_NOTE": (
            "columns_scaled_count is the authoritative count of scaled columns. "
            "Binary one-hot columns are intentionally excluded from scaling."
        ),
    }
    return json.dumps(_sanitize(result), indent=2)


# ═══════════════════════════════════════════════════════════════════════════════
# MODEL EVALUATION TOOL  (unchanged from v1)
# ═══════════════════════════════════════════════════════════════════════════════

@tool("Train and Evaluate Models")
def train_and_evaluate_models() -> str:
    """
    Trains 3 baseline ML models, applies feature selection (SelectKBest) to
    keep only the top predictive features, then tunes the best model with
    RandomizedSearchCV. Auto-detects classification vs regression.
    """
    if DatasetStore.df is None or not DatasetStore.target_col:
        return "Error: No dataset or target column."

    df = DatasetStore.df.copy()
    target_col = DatasetStore.target_col
    if target_col not in df.columns:
        return f"Error: Target '{target_col}' not found."

    X = df.drop(columns=[target_col])
    y = df[target_col].copy()

    # Encode target if needed
    if y.dtype == object:
        le_target = LabelEncoder()
        y = pd.Series(le_target.fit_transform(y.astype(str)))

    # Auto-detect task
    n_unique = y.nunique()
    task_type = "classification" if (n_unique <= 20 and y.dtype in (int, np.int64, np.float64)) else "regression"
    if task_type == "regression" and n_unique <= 2:
        task_type = "classification"

    # Keep only numeric features
    X = X.select_dtypes(include=[np.number]).fillna(0)

    # ── Feature Selection: SelectKBest ──────────────────────────────────────
    n_features_total = X.shape[1]
    k = max(3, min(10, n_features_total))   # keep between 3 and 10 features
    score_func = f_classif if task_type == "classification" else f_regression
    selector = SelectKBest(score_func=score_func, k=k)
    X_selected = selector.fit_transform(X, y)
    selected_mask = selector.get_support()
    selected_features = list(X.columns[selected_mask])
    X_sel_df = pd.DataFrame(X_selected, columns=selected_features)

    feature_scores = {
        col: round(float(score), 4)
        for col, score in zip(X.columns, selector.scores_)
    }
    feature_scores_sorted = dict(
        sorted(feature_scores.items(), key=lambda x: x[1], reverse=True)
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X_sel_df, y, test_size=0.2, random_state=42
    )

    # ── Baseline Model Training ─────────────────────────────────────────────
    if task_type == "classification":
        models = {
            "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
            "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
            "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, random_state=42),
        }
        avg = "binary" if n_unique == 2 else "weighted"
        rows = {}
        best_model_obj = None
        best_acc = -1
        best_name = None
        for name, model in models.items():
            try:
                model.fit(X_train, y_train)
                preds = model.predict(X_test)
                acc = round(accuracy_score(y_test, preds), 4)
                rows[name] = {
                    "Accuracy": acc,
                    "F1 Score": round(f1_score(y_test, preds, average=avg, zero_division=0), 4),
                    "Precision": round(precision_score(y_test, preds, average=avg, zero_division=0), 4),
                    "Recall": round(recall_score(y_test, preds, average=avg, zero_division=0), 4),
                }
                if acc > best_acc:
                    best_acc = acc
                    best_name = name
                    best_model_obj = model
                    DatasetStore.confusion_mat = confusion_matrix(y_test, preds)
            except Exception as exc:
                err = str(exc)
                rows[name] = {"Accuracy": 0, "F1 Score": 0, "Precision": 0, "Recall": 0}
                logger.error(f"Model {name} failed: {err}")

        # ── Hyperparameter Tuning on best model ────────────────────────────
        tuning_result = {}
        try:
            param_grids = {
                "Random Forest": {
                    "n_estimators": [100, 200, 300],
                    "max_depth": [None, 5, 10, 20],
                    "min_samples_split": [2, 5, 10],
                    "max_features": ["sqrt", "log2"],
                },
                "Gradient Boosting": {
                    "n_estimators": [100, 200],
                    "learning_rate": [0.05, 0.1, 0.2],
                    "max_depth": [3, 5, 7],
                    "subsample": [0.8, 1.0],
                },
                "Logistic Regression": {
                    "C": [0.01, 0.1, 1, 10, 100],
                    "solver": ["lbfgs", "saga"],
                    "max_iter": [500, 1000],
                },
            }
            if best_name in param_grids:
                base_estimator = list(models.values())[list(models.keys()).index(best_name)]
                search = RandomizedSearchCV(
                    estimator=base_estimator.__class__(random_state=42)
                    if hasattr(base_estimator.__class__, "random_state")
                    else base_estimator.__class__(),
                    param_distributions=param_grids[best_name],
                    n_iter=15,
                    cv=3,
                    scoring="accuracy",
                    random_state=42,
                    n_jobs=-1,
                )
                search.fit(X_train, y_train)
                tuned_preds = search.best_estimator_.predict(X_test)
                tuned_acc = round(accuracy_score(y_test, tuned_preds), 4)

                # Only use tuned model if it actually improves
                if tuned_acc >= best_acc:
                    best_model_obj = search.best_estimator_
                    DatasetStore.confusion_mat = confusion_matrix(y_test, tuned_preds)
                    tuning_result = {
                        "status": "improved",
                        "baseline_accuracy": best_acc,
                        "tuned_accuracy": tuned_acc,
                        "improvement": round(tuned_acc - best_acc, 4),
                        "best_params": search.best_params_,
                    }
                    rows[best_name]["Accuracy"] = tuned_acc
                    rows[best_name]["tuned"] = True
                    best_acc = tuned_acc
                else:
                    tuning_result = {
                        "status": "no_improvement",
                        "baseline_accuracy": best_acc,
                        "tuned_accuracy": tuned_acc,
                    }
        except Exception as exc:
            tuning_result = {"status": "failed", "reason": str(exc)}

        results_df = pd.DataFrame(rows).T.sort_values("Accuracy", ascending=False)
        metric_col = "Accuracy"
        best_score = best_acc
        optimization_needed = best_acc < 0.75

    else:
        models = {
            "Ridge Regression": Ridge(random_state=42),
            "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
            "Gradient Boosting": GradientBoostingRegressor(n_estimators=100, random_state=42),
        }
        rows = {}
        best_model_obj = None
        best_r2 = -999
        best_name = None
        for name, model in models.items():
            try:
                model.fit(X_train, y_train)
                preds = model.predict(X_test)
                r2 = round(r2_score(y_test, preds), 4)
                rows[name] = {
                    "R²": r2,
                    "RMSE": round(np.sqrt(mean_squared_error(y_test, preds)), 4),
                    "MAE": round(mean_absolute_error(y_test, preds), 4),
                }
                if r2 > best_r2:
                    best_r2 = r2
                    best_name = name
                    best_model_obj = model
            except Exception as exc:
                err = str(exc)
                rows[name] = {"R²": 0, "RMSE": 0, "MAE": 0}
                logger.error(f"Model {name} failed: {err}")

        # ── Tuning for regression ──────────────────────────────────────────
        tuning_result = {}
        try:
            if best_name == "Random Forest":
                search = RandomizedSearchCV(
                    RandomForestRegressor(random_state=42),
                    param_distributions={
                        "n_estimators": [100, 200, 300],
                        "max_depth": [None, 10, 20],
                        "min_samples_split": [2, 5],
                    },
                    n_iter=10, cv=3, scoring="r2", random_state=42, n_jobs=-1,
                )
                search.fit(X_train, y_train)
                tuned_r2 = round(r2_score(y_test, search.best_estimator_.predict(X_test)), 4)
                if tuned_r2 >= best_r2:
                    best_model_obj = search.best_estimator_
                    tuning_result = {
                        "status": "improved",
                        "baseline_r2": best_r2,
                        "tuned_r2": tuned_r2,
                        "best_params": search.best_params_,
                    }
                    best_r2 = tuned_r2
                else:
                    tuning_result = {"status": "no_improvement"}
        except Exception as exc:
            tuning_result = {"status": "failed", "reason": str(exc)}

        results_df = pd.DataFrame(rows).T.sort_values("R²", ascending=False)
        metric_col = "R²"
        best_score = best_r2
        optimization_needed = best_r2 < 0.60

    # ── Store results ───────────────────────────────────────────────────────
    DatasetStore.eval_results_df = results_df
    DatasetStore.best_model_obj = best_model_obj
    DatasetStore.feature_names = selected_features
    DatasetStore.evaluation_report = {
        "task_type": task_type,
        "n_samples": len(df),
        "n_features": len(selected_features),
        "n_features_before_selection": n_features_total,
        "target_column": target_col,
        "best_model": best_name,
        "best_score": best_score,
        "metric": metric_col,
        "optimization_needed": optimization_needed,
        "xai_justification": None,
    }

    report_text = json.dumps(_sanitize({
        "task": task_type,
        "feature_selection": {
            "method": "SelectKBest",
            "features_before": n_features_total,
            "features_selected": k,
            "selected_features": selected_features,
            "top_feature_scores": dict(list(feature_scores_sorted.items())[:5]),
        },
        "model_results": rows,
        "best_model": best_name,
        f"best_{metric_col}": best_score,
        "hyperparameter_tuning": tuning_result,
        "optimization_needed": optimization_needed,
    }), indent=2)
    return report_text