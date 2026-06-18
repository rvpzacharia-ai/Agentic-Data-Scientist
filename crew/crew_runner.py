"""
crew/crew_runner.py — v3 (PipelineContext Architecture)

Orchestrates agents in strict order:
  Raw Data → Stratified Split → DataCleaner → FeatureEngineer → ModelEvaluator
ThreadPoolExecutor is scoped ONLY to concurrent model training inside ModelEvaluator.
All other agents run sequentially to preserve data integrity.
"""

import logging
import traceback

import pandas as pd
from sklearn.model_selection import train_test_split

from utils.pipeline_context import PipelineContext
from utils.validators import validate_cleaning, validate_engineering, validate_evaluation

logger = logging.getLogger(__name__)


def run_crew_pipeline(df: pd.DataFrame, target_col: str, status_callback=None):
    """
    Run the full pipeline using PipelineContext.

    Execution order (strict):
      1. Build context + stratified split
      2. DataCleanerAgent   → validate_cleaning
      3. FeatureEngineerAgent → validate_engineering
      4. ModelEvaluatorAgent  → validate_evaluation (ThreadPool inside)
      5. Return result dict for Streamlit
    """

    def _cb(msg: str):
        if status_callback:
            status_callback(msg)

    try:
        # ── 1. Build Context ──────────────────────────────────────────────────
        _cb("🤖 Initialising PipelineContext …")

        context = PipelineContext(
            filename=getattr(df, "name", "dataset.csv"),
            target_column=target_col,
        )

        y_raw = df[target_col]
        X_raw = df.drop(columns=[target_col])

        # Auto-detect task type
        if y_raw.dtype == object or y_raw.dtype.name == "category":
            is_classification = True
        else:
            is_classification = y_raw.nunique() <= 20

        context.task_type = "classification" if is_classification else "regression"

        # ── Stratified split (guards against class imbalance) ────────────────
        split_kwargs = dict(test_size=0.2, random_state=42)
        if is_classification:
            # Only stratify when every class has ≥2 members
            min_count = y_raw.value_counts().min()
            if min_count >= 2:
                split_kwargs["stratify"] = y_raw

        X_train, X_test, y_train, y_test = train_test_split(
            X_raw, y_raw, **split_kwargs
        )

        context.X_train_raw = X_train.reset_index(drop=True)
        context.X_test_raw  = X_test.reset_index(drop=True)
        context.y_train     = y_train.reset_index(drop=True)
        context.y_test      = y_test.reset_index(drop=True)

        _cb(
            f"✅ Split complete — train: {len(X_train):,} rows | "
            f"test: {len(X_test):,} rows | task: {context.task_type}"
        )

        # ── 2. Data Cleaner ───────────────────────────────────────────────────
        _cb("🧹 Data Cleaner Agent — imputing & flagging (train-only fit) …")
        from agents.data_cleaner import DataCleanerAgent
        cleaner = DataCleanerAgent()
        context = cleaner.run(context)
        validate_cleaning(context)

        _cb("🧠 Generating Cleaning XAI …")
        cleaner.generate_xai(context.cleaning_report)
        context.cleaning_report["xai_justification"] = cleaner.xai_justification

        # ── 3. Feature Engineer ───────────────────────────────────────────────
        _cb("⚙️ Feature Engineer Agent — encoding & scaling (train-only fit) …")
        from agents.feature_engineer import FeatureEngineerAgent
        engineer = FeatureEngineerAgent()
        context = engineer.run(context)
        validate_engineering(context)

        _cb("🧠 Generating Engineering XAI …")
        engineer.generate_xai(context.engineering_report)
        context.engineering_report["xai_justification"] = engineer.xai_justification

        # ── 4. Model Evaluator (ThreadPool for concurrent training) ───────────
        _cb("📊 Model Evaluator — 5-fold CV + parallel model training …")
        from agents.model_evaluator import ModelEvaluatorAgent
        evaluator = ModelEvaluatorAgent()
        context = evaluator.run(context)
        validate_evaluation(context)

        _cb("🧠 Generating Evaluation XAI …")
        evaluator.generate_xai(context.evaluation_report)
        context.evaluation_report["xai_justification"] = evaluator.xai_justification

        _cb("🎉 Pipeline complete!")

        # ── 5. Build response dict for UI ─────────────────────────────────────
        # Stitch train+test back together **for display only** — never for fitting
        train_idx = context.X_train_clean.index if context.X_train_clean is not None else range(len(context.X_train_raw))
        test_idx  = context.X_test_clean.index  if context.X_test_clean  is not None else range(len(context.X_test_raw))

        cleaned_display = pd.concat(
            [context.X_train_clean, context.X_test_clean], axis=0
        ).reset_index(drop=True)
        cleaned_display[target_col] = pd.concat(
            [context.y_train, context.y_test], axis=0
        ).reset_index(drop=True)

        engineered_display = pd.concat(
            [context.X_train_eng, context.X_test_eng], axis=0
        ).reset_index(drop=True)
        engineered_display[target_col] = pd.concat(
            [context.y_train, context.y_test], axis=0
        ).reset_index(drop=True)

        return {
            "success": True,
            "cleaned_df": cleaned_display,
            "engineered_df": engineered_display,
            "cleaning_report": context.cleaning_report,
            "engineering_report": context.engineering_report,
            "evaluation_report": context.evaluation_report,
            "eval_results_df": context.eval_results_df,
            "best_model_obj": context.best_model_obj,
            "feature_names": list(context.X_train_eng.columns),
            "confusion_matrix": context.evaluation_report.get("confusion_matrix"),
            "decision_log": context.decision_log,
            "crew_output": "PipelineContext v3 — leakage-free execution.",
        }

    except AssertionError as ae:
        # Validation failures are surfaced directly — they are meaningful errors
        _cb(f"🛑 Validation failed: {ae}")
        return {
            "success": False,
            "error": f"Validation error: {ae}",
            "traceback": traceback.format_exc(),
        }
    except Exception as e:
        logger.error(traceback.format_exc())
        _cb(f"⚠️ Pipeline error: {e}")
        return {
            "success": False,
            "error": str(e),
            "traceback": traceback.format_exc(),
        }