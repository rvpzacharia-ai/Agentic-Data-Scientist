"""
agents/feature_engineer.py — v3 (PipelineContext-Aware, Leakage-Free)

Key guarantees:
  - All encoders and scalers FIT on X_train only, transform X_test consistently.
  - Operation order: imputation → encoding → scale FIRST → polynomial expansion.
    (Scaling before polynomial prevents billion-scale numbers that break linear models.)
  - Feature selection uses Mutual Information (MI) alongside correlation deduplication.
  - Adaptive generation based on task type (regression vs. classification).
  - Feature lineage tracked for every generated feature.
  - Variance threshold and correlation pruning keep the feature set manageable.
"""

from __future__ import annotations

import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.feature_selection import (
    VarianceThreshold,
    mutual_info_classif,
    mutual_info_regression,
)
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from utils.base_agent import GroqBaseAgent
from utils.pipeline_context import PipelineContext

warnings.filterwarnings("ignore")


SYSTEM_PROMPT = (
    "You are an expert Feature Engineering Agent. Explain transformation decisions "
    "in straightforward, professional language for both technical and non-technical audiences."
)

# Cardinality thresholds
_LOW_CARD  = 10   # ≤10 unique values → one-hot
_HIGH_CARD = 50   # >50 unique values → frequency encode

# Feature generation limits
_MAX_POLY_COLS   = 6   # top correlated numerics to use for polynomial
_MAX_FEATURES    = 200  # clip after generation before MI selection
_VARIANCE_THRESH = 0.01
_CORR_THRESH     = 0.95  # drop one of any pair with |r| > 0.95
_MI_TOP_N        = 80   # keep top-N by mutual information


class FeatureEngineerAgent(GroqBaseAgent):
    """Dataset-agnostic feature engineering — strictly leakage-free."""

    def __init__(self):
        super().__init__(system_prompt=SYSTEM_PROMPT)
        self.engineering_log: list[str] = []
        self.feature_lineage: list[dict] = []
        self.xai_justification: str = ""

    # ──────────────────────────────────────────────────────────────────────────
    # Public Interface
    # ──────────────────────────────────────────────────────────────────────────

    def run(self, context: PipelineContext) -> PipelineContext:
        """
        Main entry point. Mutates context.X_train_eng / X_test_eng.
        """
        self.engineering_log = []
        self.feature_lineage = []

        X_train = context.X_train_clean.copy()
        X_test  = context.X_test_clean.copy()
        y_train = context.y_train
        task    = context.task_type
        original_cols = list(X_train.columns)

        # ── 1. Encode categoricals (fit on train) ─────────────────────────────
        X_train, X_test = self._encode_categoricals(
            X_train, X_test, y_train, task, context
        )

        # ── 2. Scale numerics (fit on train) — MUST happen BEFORE polynomial ──
        X_train, X_test = self._scale_numerics(X_train, X_test, context)

        # ── 3. Adaptive feature generation ────────────────────────────────────
        X_train, X_test = self._generate_features(
            X_train, X_test, y_train, task, context
        )

        # ── 4. Feature selection (MI + variance + correlation) ────────────────
        X_train, X_test = self._select_features(
            X_train, X_test, y_train, task, context
        )

        context.X_train_eng = X_train.reset_index(drop=True)
        context.X_test_eng  = X_test.reset_index(drop=True)

        context.engineering_report = {
            "original_columns": original_cols,
            "final_columns":    list(X_train.columns),
            "new_features":     len(X_train.columns) - len(original_cols),
            "engineering_log":  self.engineering_log,
            "feature_lineage":  self.feature_lineage,
            "xai_justification": None,
        }
        return context

    def generate_xai(self, report: dict) -> str:
        self.xai_justification = self._generate_xai(report)
        return self.xai_justification

    # ──────────────────────────────────────────────────────────────────────────
    # Internal Helpers
    # ──────────────────────────────────────────────────────────────────────────

    def _encode_categoricals(
        self,
        X_train: pd.DataFrame,
        X_test: pd.DataFrame,
        y_train: pd.Series,
        task: str,
        context: PipelineContext,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Encode every categorical column.
        - Boolean-like (2 unique) → binary 0/1
        - Low cardinality (≤10)   → one-hot (fit on train categories)
        - High cardinality (>10, ≤50) → target encoding if classification, else frequency
        - Very high cardinality (>50) → frequency encoding
        Guarantees test set never has unseen categories crash the pipeline.
        """
        cat_cols = X_train.select_dtypes(include=["object", "category"]).columns.tolist()
        # Drop outlier flag columns (they are already numeric)
        cat_cols = [c for c in cat_cols if c not in ("outlier_iqr", "outlier_iso")]

        # ── Drop near-unique identifier columns (Name, ID, Ticket etc.) ──
        # These have >50% unique ratio and encoding them adds pure noise.
        id_cols_to_drop = []
        for col in cat_cols[:]:
            n_unique = X_train[col].nunique()
            uniqueness_ratio = n_unique / max(len(X_train), 1)
            if uniqueness_ratio > 0.5 and n_unique > 20:
                id_cols_to_drop.append(col)
                cat_cols.remove(col)
                X_train = X_train.drop(columns=[col])
                X_test = X_test.drop(columns=[col])
                msg = (
                    f"Dropped '{col}' — near-unique identifier "
                    f"({n_unique} unique, {uniqueness_ratio:.0%} ratio, no predictive value)."
                )
                self.engineering_log.append(msg)
                context.log_decision("FeatureEngineer", "drop_near_unique", msg, col)

        encoders: dict = {}
        y_train_arr = y_train.values

        for col in cat_cols:
            n_unique = X_train[col].nunique()

            # ── Boolean / binary ──
            if n_unique == 2:
                cats = X_train[col].dropna().unique()
                mapping = {cats[0]: 0, cats[1]: 1}
                X_train[col] = X_train[col].map(mapping).fillna(0).astype(int)
                X_test[col]  = X_test[col].map(mapping).fillna(0).astype(int)
                encoders[col] = ("binary", mapping)
                msg = f"Binary-encoded '{col}' (2 categories → 0/1)."
                self.engineering_log.append(msg)
                context.log_decision("FeatureEngineer", "binary_encode", msg, col)

            elif n_unique <= _LOW_CARD:
                # ── One-hot (fit on train vocab) ──
                train_dummies = pd.get_dummies(X_train[col], prefix=col, drop_first=False)
                # Force test to have same columns — missing ones → 0, extra ones → dropped
                test_dummies = pd.get_dummies(X_test[col], prefix=col, drop_first=False)
                test_dummies = test_dummies.reindex(
                    columns=train_dummies.columns, fill_value=0
                )
                X_train = pd.concat(
                    [X_train.drop(columns=[col]), train_dummies.astype(int)], axis=1
                )
                X_test = pd.concat(
                    [X_test.drop(columns=[col]), test_dummies.astype(int)], axis=1
                )
                encoders[col] = ("one_hot", list(train_dummies.columns))
                msg = (
                    f"One-hot encoded '{col}' ({n_unique} categories → "
                    f"{train_dummies.shape[1]} columns)."
                )
                self.engineering_log.append(msg)
                context.log_decision("FeatureEngineer", "one_hot_encode", msg, col)

            elif n_unique <= _HIGH_CARD and task == "classification":
                # ── Target encoding (mean of target per category) ──
                # Fit on train only
                te_map = X_train.assign(__y=y_train_arr).groupby(col)["__y"].mean()
                global_mean = float(y_train_arr.mean()) if hasattr(y_train_arr, "mean") else 0.0
                X_train[col] = X_train[col].map(te_map).fillna(global_mean)
                X_test[col]  = X_test[col].map(te_map).fillna(global_mean)
                encoders[col] = ("target_encode", te_map.to_dict(), global_mean)
                msg = (
                    f"Target-encoded '{col}' ({n_unique} categories → mean target per category, "
                    "fit on train only)."
                )
                self.engineering_log.append(msg)
                context.log_decision("FeatureEngineer", "target_encode", msg, col)

            else:
                # ── Frequency encoding (fit on train frequencies) ──
                freq_map = X_train[col].value_counts(normalize=True)
                X_train[col] = X_train[col].map(freq_map).fillna(0.0)
                X_test[col]  = X_test[col].map(freq_map).fillna(0.0)
                encoders[col] = ("freq_encode", freq_map.to_dict())
                msg = (
                    f"Frequency-encoded '{col}' (>{_HIGH_CARD} categories → "
                    "proportion of train occurrences)."
                )
                self.engineering_log.append(msg)
                context.log_decision("FeatureEngineer", "freq_encode", msg, col)

        context.engineering_artifacts["encoders"] = encoders
        return X_train, X_test

    def _scale_numerics(
        self,
        X_train: pd.DataFrame,
        X_test: pd.DataFrame,
        context: PipelineContext,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        StandardScaler fit on X_train, applied to X_test.
        Skip binary (0/1) columns and outlier flag columns.
        """
        skip = {"outlier_iqr", "outlier_iso"}
        num_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()

        cols_to_scale = []
        for c in num_cols:
            if c in skip:
                continue
            unique_vals = set(X_train[c].dropna().unique())
            # Skip purely binary columns
            if unique_vals.issubset({0, 1, 0.0, 1.0}):
                continue
            if X_train[c].std(ddof=0) > 0 and (X_train[c].max() - X_train[c].min()) > 1:
                cols_to_scale.append(c)

        if cols_to_scale:
            scaler = StandardScaler()
            X_train[cols_to_scale] = scaler.fit_transform(X_train[cols_to_scale])
            X_test[cols_to_scale]  = scaler.transform(X_test[cols_to_scale])
            context.engineering_artifacts["scaler"]      = scaler
            context.engineering_artifacts["scaled_cols"] = cols_to_scale
            msg = (
                f"StandardScaler applied to {len(cols_to_scale)} numeric column(s) "
                f"(fit on train only): {', '.join(cols_to_scale[:5])}"
                f"{'…' if len(cols_to_scale) > 5 else ''}."
            )
            self.engineering_log.append(msg)
            context.log_decision("FeatureEngineer", "standard_scale", msg)
        return X_train, X_test

    def _generate_features(
        self,
        X_train: pd.DataFrame,
        X_test: pd.DataFrame,
        y_train: pd.Series,
        task: str,
        context: PipelineContext,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Adaptive feature generation based on task type.
        Scaling has already happened, so polynomial values are bounded.
        """
        num_train = X_train.select_dtypes(include=[np.number])
        # Exclude flag cols from generation
        exclude = {"outlier_iqr", "outlier_iso"}
        gen_cols = [c for c in num_train.columns if c not in exclude]

        if task == "regression":
            X_train, X_test = self._regression_features(
                X_train, X_test, y_train, gen_cols, context
            )
        else:
            X_train, X_test = self._classification_features(
                X_train, X_test, y_train, gen_cols, context
            )
        return X_train, X_test

    def _regression_features(
        self,
        X_train: pd.DataFrame,
        X_test: pd.DataFrame,
        y_train: pd.Series,
        gen_cols: list[str],
        context: PipelineContext,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Polynomial (degree-2) on top-k correlated numerics, log transforms on skewed."""
        # ── Log transform skewed features (skewness > 1 on train) ──
        for col in gen_cols[:]:
            skew = float(X_train[col].skew())
            if abs(skew) > 1.0 and (X_train[col] > -1).all():
                new_col = f"log1p_{col}"
                X_train[new_col] = np.log1p(X_train[col] - X_train[col].min())
                X_test[new_col]  = np.log1p(
                    X_test[col] - X_train[col].min()  # use TRAIN min to prevent leakage
                )
                self.feature_lineage.append({
                    "name": new_col, "parents": [col],
                    "transform": "log1p", "reason": f"skewness={skew:.2f}",
                })
                msg = f"log1p('{col}') → '{new_col}' (skewness={skew:.2f})."
                self.engineering_log.append(msg)
                context.log_decision("FeatureEngineer", "log_transform", msg, col)

        # ── Polynomial degree-2 on top correlated numerics ──
        if len(gen_cols) >= 2:
            corr = X_train[gen_cols].corrwith(y_train).abs().sort_values(ascending=False)
            top_poly_cols = corr.head(_MAX_POLY_COLS).index.tolist()

            poly = PolynomialFeatures(degree=2, include_bias=False, interaction_only=False)
            poly_train = poly.fit_transform(X_train[top_poly_cols])
            poly_test  = poly.transform(X_test[top_poly_cols])
            poly_names = poly.get_feature_names_out(top_poly_cols)

            # Only add new columns (exclude originals already present)
            new_poly_names = [n for n in poly_names if n not in X_train.columns]
            poly_df_train = pd.DataFrame(poly_train, columns=poly_names, index=X_train.index)
            poly_df_test  = pd.DataFrame(poly_test,  columns=poly_names, index=X_test.index)

            X_train = pd.concat(
                [X_train, poly_df_train[new_poly_names]], axis=1
            )
            X_test = pd.concat(
                [X_test, poly_df_test[new_poly_names]], axis=1
            )

            context.engineering_artifacts["poly_transformer"]  = poly
            context.engineering_artifacts["poly_cols"]         = top_poly_cols
            context.engineering_artifacts["poly_feature_names"] = new_poly_names

            for pname in new_poly_names:
                parents = pname.replace("^", "**").split(" ")
                self.feature_lineage.append({
                    "name": pname, "parents": parents,
                    "transform": "polynomial_deg2",
                    "reason": f"top-{_MAX_POLY_COLS} correlated with target",
                })

            msg = (
                f"Polynomial (degree-2) on top-{len(top_poly_cols)} correlated numerics → "
                f"{len(new_poly_names)} new interaction/power features."
            )
            self.engineering_log.append(msg)
            context.log_decision("FeatureEngineer", "polynomial_features", msg)

        return X_train, X_test

    def _classification_features(
        self,
        X_train: pd.DataFrame,
        X_test: pd.DataFrame,
        y_train: pd.Series,
        gen_cols: list[str],
        context: PipelineContext,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Interaction terms between top classification features."""
        if len(gen_cols) < 2:
            return X_train, X_test

        # Use top-6 high-variance numeric columns for interaction terms
        stds = X_train[gen_cols].std().sort_values(ascending=False)
        top_cols = stds.head(6).index.tolist()

        added = 0
        for i, c1 in enumerate(top_cols):
            for c2 in top_cols[i + 1:]:
                new_col = f"{c1}_x_{c2}"
                X_train[new_col] = X_train[c1] * X_train[c2]
                X_test[new_col]  = X_test[c1]  * X_test[c2]
                self.feature_lineage.append({
                    "name": new_col, "parents": [c1, c2],
                    "transform": "interaction_multiply",
                    "reason": "top-6 variance classification features interaction",
                })
                added += 1
                if added >= 5:   # cap to avoid explosion
                    break
            if added >= 5:
                break

        if added:
            msg = f"Added {added} interaction features (product of top-6 numeric pairs)."
            self.engineering_log.append(msg)
            context.log_decision("FeatureEngineer", "interaction_terms", msg)

        return X_train, X_test

    def _select_features(
        self,
        X_train: pd.DataFrame,
        X_test: pd.DataFrame,
        y_train: pd.Series,
        task: str,
        context: PipelineContext,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Three-stage feature selection:
        1. Variance threshold (removes near-constant columns)
        2. Correlation deduplication (remove one of any pair |r| > 0.95)
        3. Mutual information (keep top N)
        All selection decisions made using TRAIN only, applied consistently to both.
        """
        # Ensure both splits have same columns and are numeric
        X_train = X_train.select_dtypes(include=[np.number]).fillna(0)
        X_test  = X_test.reindex(columns=X_train.columns, fill_value=0).fillna(0)

        n_before = X_train.shape[1]

        # ── Stage 1: Variance threshold ────────────────────────────────────────
        vt = VarianceThreshold(threshold=_VARIANCE_THRESH)
        try:
            vt.fit(X_train)
            kept_mask = vt.get_support()
            kept_cols = X_train.columns[kept_mask].tolist()
            dropped_var = n_before - len(kept_cols)
            X_train = X_train[kept_cols]
            X_test  = X_test[kept_cols]
            context.engineering_artifacts["variance_threshold"] = vt
            if dropped_var:
                msg = f"VarianceThreshold: removed {dropped_var} near-zero-variance feature(s)."
                self.engineering_log.append(msg)
                context.log_decision("FeatureEngineer", "variance_filter", msg)
        except Exception:
            pass

        # ── Stage 2: Correlation deduplication ────────────────────────────────
        corr_matrix = X_train.corr().abs()
        upper = corr_matrix.where(
            np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
        )
        to_drop_corr = [
            col for col in upper.columns
            if any(upper[col] > _CORR_THRESH)
        ]
        if to_drop_corr:
            X_train.drop(columns=to_drop_corr, inplace=True)
            X_test.drop( columns=to_drop_corr, inplace=True)
            msg = (
                f"Correlation deduplication (|r|>{_CORR_THRESH}): "
                f"removed {len(to_drop_corr)} redundant feature(s)."
            )
            self.engineering_log.append(msg)
            context.log_decision("FeatureEngineer", "corr_dedup", msg)

        # ── Stage 3: Mutual Information selection ─────────────────────────────
        if X_train.shape[1] > _MI_TOP_N:
            try:
                y_arr = y_train.values.ravel()
                # Encode target if classification and string
                if task == "classification" and y_arr.dtype == object:
                    from sklearn.preprocessing import LabelEncoder
                    y_arr = LabelEncoder().fit_transform(y_arr.astype(str))

                mi_fn = (
                    mutual_info_classif if task == "classification"
                    else mutual_info_regression
                )
                mi_scores = mi_fn(
                    X_train.fillna(0), y_arr, random_state=42, n_neighbors=5
                )
                mi_series = pd.Series(mi_scores, index=X_train.columns)
                top_mi = mi_series.nlargest(_MI_TOP_N).index.tolist()

                # Always preserve outlier flag cols if present
                for fc in ["outlier_iqr", "outlier_iso"]:
                    if fc in X_train.columns and fc not in top_mi:
                        top_mi.append(fc)

                X_train = X_train[top_mi]
                X_test  = X_test.reindex(columns=top_mi, fill_value=0)

                context.engineering_artifacts["mi_scores"] = mi_series.to_dict()
                msg = (
                    f"Mutual Information: kept top {_MI_TOP_N}/{X_train.shape[1] + len(mi_scores) - len(top_mi)} "
                    "features by MI score with target."
                )
                self.engineering_log.append(msg)
                context.log_decision("FeatureEngineer", "mutual_info_select", msg)
            except Exception as exc:
                self.engineering_log.append(
                    f"Mutual Information selection skipped ({exc}). Using all remaining features."
                )

        n_after = X_train.shape[1]
        self.engineering_log.append(
            f"Feature selection complete: {n_before} → {n_after} features."
        )
        return X_train, X_test

    # ──────────────────────────────────────────────────────────────────────────
    # XAI
    # ──────────────────────────────────────────────────────────────────────────

    def _generate_xai(self, report: dict) -> str:
        log_text  = "\n".join(report.get("engineering_log", [])) or "No transformations needed."
        orig_cols = len(report.get("original_columns", []))
        fin_cols  = len(report.get("final_columns", []))
        
        prompt = (
            f"You are a Feature Engineering Agent. Explain these transformation decisions "
            f"in a concise, professional paragraph (max 200 words). Use plain language.\n\n"
            f"Principles (do NOT contradict):\n"
            f"- Label/ordinal encoding keeps the same column count.\n"
            f"- One-hot encoding increases columns.\n"
            f"- Scaling happened BEFORE polynomial expansion to prevent overflow.\n"
            f"- All transformers were fit on training data only.\n\n"
            f"Original columns: {orig_cols} → Final columns: {fin_cols}\n\n"
            f"Transformations applied:\n{log_text}\n\n"
            f"Explain WHY each transformation was chosen and how it helps model learning. "
            f"Do NOT invent or alter any numbers."
        )
        res = self._llm(prompt, max_tokens=300)
        
        if "⚠️ AI service error" in res:
            # Fallback
            res = (
                f"Our feature engineering pipeline transformed {orig_cols} original columns into {fin_cols} optimized features. "
                "Categorical encoding strategies (binary, one-hot, or target encoding) were automatically selected based on "
                "column cardinality. To maximize model performance, we applied standard scaling followed by "
                "interaction term generation and log-transforms for skewed numeric data. Final selection via "
                "Mutual Information ensured only the most predictive features were retained for model training."
            )
        return res
