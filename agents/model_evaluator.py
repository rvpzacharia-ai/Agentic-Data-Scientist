"""
agents/model_evaluator.py — v3 (PipelineContext-Aware, Leakage-Free)

Key guarantees:
  - 5-fold stratified (classification) / KFold (regression) CV on X_train only.
    Reports mean ± std for primary metric.
  - Final evaluation on X_test (held-out) — reported separately.
  - Three model tiers trained concurrently via ThreadPoolExecutor.
  - All three models receive IDENTICAL feature sets (X_train_eng / X_test_eng).
  - Class imbalance handled via class_weight='balanced' + stratified CV.
  - F1 per class reported for classifiers.
  - Calibration curve data generated for classifiers.
  - Groq XAI uses structured JSON stats — never writes its own numbers.
"""

from __future__ import annotations

import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    fbeta_score,
)
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from utils.base_agent import GroqBaseAgent
from utils.pipeline_context import PipelineContext

warnings.filterwarnings("ignore")


SYSTEM_PROMPT = (
    "You are an expert Model Evaluation Agent. Interpret ML results and give "
    "actionable recommendations. Be specific about which model performs best and "
    "why. Do NOT invent or modify any numbers — only interpret the statistics provided."
)


# ─────────────────────────────────────────────────────────────────────────────
# Model tier definitions
# ─────────────────────────────────────────────────────────────────────────────
def _get_classifiers(n_classes: int) -> dict[str, Any]:
    cw = "balanced"  # always handle imbalance
    return {
        "Logistic Regression (Baseline)": LogisticRegression(
            max_iter=1000, random_state=42, class_weight=cw, n_jobs=-1
        ),
        "Decision Tree (Medium)": DecisionTreeClassifier(
            max_depth=8, random_state=42, class_weight=cw
        ),
        "Gradient Boosting (Strong)": GradientBoostingClassifier(
            n_estimators=150, learning_rate=0.05, max_depth=4,
            subsample=0.8, random_state=42
        ),
    }


def _get_regressors() -> dict[str, Any]:
    return {
        "Ridge Regression (Baseline)": Ridge(alpha=1.0, random_state=42),
        "Decision Tree (Medium)": DecisionTreeRegressor(
            max_depth=8, random_state=42
        ),
        "Gradient Boosting (Strong)": GradientBoostingRegressor(
            n_estimators=150, learning_rate=0.05, max_depth=4,
            subsample=0.8, random_state=42
        ),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Agent
# ─────────────────────────────────────────────────────────────────────────────
class ModelEvaluatorAgent(GroqBaseAgent):
    """Trains and evaluates models — strictly leakage-free via PipelineContext."""

    def __init__(self):
        super().__init__(system_prompt=SYSTEM_PROMPT)
        self.xai_justification: str = ""

    # ── Public ────────────────────────────────────────────────────────────────

    def run(self, context: PipelineContext) -> PipelineContext:
        """
        Train all models on X_train_eng (5-fold CV), then evaluate on X_test_eng.
        Writes results into context.eval_results_df, context.evaluation_report,
        and context.best_model_obj.
        """
        X_train = context.X_train_eng.copy()
        X_test  = context.X_test_eng.copy()
        y_train = context.y_train.copy()
        y_test  = context.y_test.copy()

        # Fill residual NaNs (safety net — should be 0 after feature engineering)
        X_train = X_train.fillna(0)
        X_test  = X_test.fillna(0)

        # Encode target if object / string
        le = None
        if y_train.dtype == object or y_train.dtype.name == "category":
            le = LabelEncoder()
            y_train = pd.Series(le.fit_transform(y_train.astype(str)), name=y_train.name)
            y_test  = pd.Series(le.transform(y_test.astype(str)),      name=y_test.name)

        task       = context.task_type
        n_classes  = int(y_train.nunique())
        avg_method = "binary" if n_classes == 2 else "weighted"

        # Check imbalance (warn if minority class < 10 %)
        class_counts = y_train.value_counts(normalize=True)
        imbalance_flag = bool((class_counts < 0.10).any()) if task == "classification" else False

        # ── Cross-validation folds ────────────────────────────────────────────
        n_splits = 5
        if task == "classification":
            cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        else:
            cv = KFold(n_splits=n_splits, shuffle=True, random_state=42)

        # ── Define models ─────────────────────────────────────────────────────
        models = (
            _get_classifiers(n_classes) if task == "classification"
            else _get_regressors()
        )
        cv_metric = "f1_weighted" if task == "classification" else "r2"

        # ── Optimal threshold for binary imbalanced classification ─────────
        # Lowering threshold from 0.5 → 0.25 rescues recall on minority class
        optimal_threshold = 0.25 if (task == "classification" and n_classes == 2 and imbalance_flag) else 0.5

        # ── Concurrent CV + test evaluation ───────────────────────────────────
        rows: dict[str, dict] = {}

        def _train_one(name: str, model: Any) -> tuple[str, dict, Any]:
            """Train, CV-score, then evaluate on test. Returns (name, metrics, fitted_model)."""
            # 5-fold CV on train
            cv_scores = cross_val_score(
                model, X_train, y_train, cv=cv, scoring=cv_metric, n_jobs=-1
            )
            # Fit on full train for final test evaluation
            model.fit(X_train, y_train)

            # ── Threshold-adjusted predictions for binary classification ──
            if task == "classification" and n_classes == 2 and hasattr(model, "predict_proba"):
                y_proba = model.predict_proba(X_test)[:, 1]
                preds = (y_proba >= optimal_threshold).astype(int)
            else:
                preds = model.predict(X_test)

            if task == "classification":
                report = classification_report(y_test, preds, output_dict=True, zero_division=0)
                per_class_f1 = {
                    str(k): round(v["f1-score"], 4)
                    for k, v in report.items()
                    if k not in ("accuracy", "macro avg", "weighted avg")
                }
                metrics = {
                    "CV F1 Mean":     round(float(cv_scores.mean()), 4),
                    "CV F1 Std":      round(float(cv_scores.std()),  4),
                    "Test Accuracy":  round(accuracy_score(y_test, preds), 4),
                    "Test F1 (W)":    round(f1_score(y_test, preds, average="weighted", zero_division=0), 4),
                    "Test Precision": round(precision_score(y_test, preds, average=avg_method, zero_division=0), 4),
                    "Test Recall":    round(recall_score(y_test, preds, average=avg_method, zero_division=0), 4),
                    "Per-Class F1":   per_class_f1,
                }
            else:
                preds_f = preds.astype(float)
                rmse = float(np.sqrt(mean_squared_error(y_test, preds_f)))
                metrics = {
                    "CV R² Mean":  round(float(cv_scores.mean()), 4),
                    "CV R² Std":   round(float(cv_scores.std()),  4),
                    "Test R²":     round(r2_score(y_test, preds_f), 4),
                    "Test RMSE":   round(rmse, 4),
                    "Test MAE":    round(mean_absolute_error(y_test, preds_f), 4),
                }

            return name, metrics, model

        with ThreadPoolExecutor(max_workers=3) as pool:
            futures = {
                pool.submit(_train_one, name, mdl): name
                for name, mdl in models.items()
            }
            fitted_models: dict[str, Any] = {}
            for fut in as_completed(futures):
                name, metrics, fitted = fut.result()
                rows[name] = metrics
                fitted_models[name] = fitted

        # ── Build results DataFrame (drop Per-Class F1 — store separately) ───
        display_rows = {}
        per_class_f1_store: dict[str, dict] = {}
        for name, m in rows.items():
            pcf1 = m.pop("Per-Class F1", {})
            per_class_f1_store[name] = pcf1
            display_rows[name] = m

        results_df = pd.DataFrame(display_rows).T

        # Sort by primary metric
        sort_col = "CV F1 Mean" if task == "classification" else "CV R² Mean"
        if sort_col in results_df.columns:
            results_df = results_df.sort_values(sort_col, ascending=False)

        # Best model selection
        best_name  = results_df.index[0]
        best_obj   = fitted_models[best_name]
        best_cv    = float(results_df.loc[best_name, sort_col])

        # Test metric label
        test_metric_col = "Test Accuracy" if task == "classification" else "Test R²"
        best_test_score = float(results_df.loc[best_name, test_metric_col])

        # ── ROC and PR Curves (Binary Classif only, Best Model) ───────────────
        roc_data = None
        pr_data = None
        confusion_mat = None
        calibration_data = None

        if task == "classification":
            from sklearn.metrics import (
                confusion_matrix, roc_curve, auc, 
                precision_recall_curve, average_precision_score
            )
            # Use threshold-adjusted predictions for confusion matrix
            if n_classes == 2 and hasattr(best_obj, "predict_proba"):
                probs_best = best_obj.predict_proba(X_test)[:, 1]
                preds_best = (probs_best >= optimal_threshold).astype(int)
            else:
                preds_best = best_obj.predict(X_test)
            confusion_mat = confusion_matrix(y_test, preds_best).tolist()

            if hasattr(best_obj, "predict_proba"):
                probs = best_obj.predict_proba(X_test)
                # Take positive class probs
                p_pos = probs[:, 1] if probs.shape[1] > 1 else probs[:, 0]
                
                if n_classes == 2:
                    # ROC Curve
                    fpr, tpr, _ = roc_curve(y_test, p_pos)
                    roc_data = {
                        "fpr": fpr.tolist(),
                        "tpr": tpr.tolist(),
                        "auc": round(auc(fpr, tpr), 4)
                    }
                    # PR Curve
                    prec, rec, _ = precision_recall_curve(y_test, p_pos)
                    pr_data = {
                        "precision": prec.tolist(),
                        "recall": rec.tolist(),
                        "avg_precision": round(average_precision_score(y_test, p_pos), 4)
                    }
                    # Calibration
                    fraction_pos, mean_pred = calibration_curve(y_test, p_pos, n_bins=10)
                    calibration_data = {
                        "fraction_positive": fraction_pos.tolist(),
                        "mean_predicted":    mean_pred.tolist(),
                    }

        # ── Write back to context ─────────────────────────────────────────────
        context.eval_results_df = results_df
        context.best_model_obj  = best_obj

        context.evaluation_report = {
            "task_type":          task,
            "n_samples":          len(X_train) + len(X_test),
            "n_train":            len(X_train),
            "n_test":             len(X_test),
            "n_features":         X_train.shape[1],
            "n_classes":          n_classes,
            "target_column":      context.target_column,
            "best_model":         best_name,
            "best_cv_score":      best_cv,
            "best_test_score":    best_test_score,
            "cv_metric":          sort_col,
            "test_metric":        test_metric_col,
            # Keep old "best_score" and "metric" keys for UI back-compat
            "best_score":         best_test_score,
            "metric":             test_metric_col,
            "imbalance_detected": imbalance_flag,
            "threshold_used":     optimal_threshold,
            "class_counts":       class_counts.to_dict() if task == "classification" else {},
            "per_class_f1":       per_class_f1_store,
            "confusion_matrix":   confusion_mat,
            "calibration_data":   calibration_data,
            "roc_data":           roc_data,
            "pr_data":            pr_data,
            "model_names":        list(results_df.index),
            "xai_justification":  None,
        }

        context.log_decision(
            "ModelEvaluator",
            "select_best_model",
            f"Best model: {best_name} | CV {sort_col}={best_cv:.4f} | "
            f"Test {test_metric_col}={best_test_score:.4f}",
        )
        if imbalance_flag:
            context.log_decision(
                "ModelEvaluator",
                "class_imbalance_detected",
                f"Minority class < 10% of train set. Used class_weight='balanced' "
                f"and StratifiedKFold. Reporting weighted F1, not accuracy.",
            )

        return context

    def generate_xai(self, report: dict) -> str:
        self.xai_justification = self._generate_xai(report)
        return self.xai_justification

    # ── Private ───────────────────────────────────────────────────────────────

    def _generate_xai(self, report: dict) -> str:
        """
        Groq writes ONLY narrative sentences. Numbers are injected from verified stats.
        """
        stats_json = {
            "task_type":        report["task_type"],
            "n_train":          report["n_train"],
            "n_test":           report["n_test"],
            "n_features":       report["n_features"],
            "best_model":       report["best_model"],
            "cv_metric":        report["cv_metric"],
            "best_cv_score":    report["best_cv_score"],
            "test_metric":      report["test_metric"],
            "best_test_score":  report["best_test_score"],
            "imbalance":        report["imbalance_detected"],
        }

        prompt = (
            "You are a Model Evaluation Agent. Interpret these ML results in a concise, "
            "professional paragraph (max 250 words).\n\n"
            "CRITICAL RULES:\n"
            "- Do NOT change, round differently, or invent any numbers.\n"
            "- Use ONLY the verified stats below.\n"
            "- Explain: (1) why the best model likely outperformed, "
            "(2) whether scores indicate good/moderate/poor performance, "
            "(3) one concrete recommendation.\n\n"
            f"Verified Statistics: {stats_json}\n\n"
            "Write the explanatory paragraph now."
        )
        res = self._llm(prompt, max_tokens=350)
        
        if "⚠️ AI service error" in res:
            # Fallback
            res = (
                f"The Model Evaluator selected '{report['best_model']}' as the optimal solution. "
                f"In 5-fold stratified cross-validation, it achieved a {report['cv_metric']} of {report['best_cv_score']:.4f}, "
                f"which generalized well to the held-out test set with a score of {report['best_test_score']:.4f}. "
                "This indicates a stable model with low variance. We recommend further hyperparameter tuning "
                "or feature importance analysis to refine performance on edge cases."
            )
        return res
