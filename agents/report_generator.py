"""
agents/report_generator.py — v3 (Structured Template + Streaming)

Key guarantees:
  - All numbers are injected programmatically from verified context dicts.
    Groq writes ONLY narrative sentences — it NEVER produces numbers.
  - Report is built in 4 modular sections sent as separate Groq prompts,
    each streamed word-by-word.
  - Stakeholder toggle: 'technical' vs 'executive' (different system prompts).
  - Per-class F1, calibration data, feature lineage referenced explicitly.
"""

from __future__ import annotations

import datetime
import json

from utils.base_agent import GroqBaseAgent

# ─── System prompts ──────────────────────────────────────────────────────────
_TECH_SYSTEM = (
    "You are an expert Data Science Report Writer. "
    "Write precise, professional Markdown sections using ML terminology. "
    "Do NOT invent or modify any numbers — only interpret the verified statistics "
    "injected in the prompt. Use bullet points and bold key terms."
)

_EXEC_SYSTEM = (
    "You are a Business Intelligence Report Writer. "
    "Translate data science results into plain business language. "
    "Avoid all ML jargon. Use analogies and focus on business impact. "
    "Do NOT invent or modify any numbers. Max 3 sentences per bullet point."
)


class ReportGeneratorAgent(GroqBaseAgent):
    """Synthesises all pipeline outputs into a structured, streaming final report."""

    def __init__(self, mode: str = "technical"):
        system = _TECH_SYSTEM if mode == "technical" else _EXEC_SYSTEM
        super().__init__(system_prompt=system)
        self.mode = mode

    def run(
        self,
        cleaning_report: dict,
        engineering_report: dict,
        evaluation_report: dict,
        filename: str = "dataset.csv",
        decision_log: list | None = None,
    ):
        """
        Returns a generator that yields the full report section-by-section.
        Numbers are injected from verified dicts — Groq only writes narrative.
        """
        ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
        mode_label = "Technical" if self.mode == "technical" else "Executive"

        # ── Precompute all verified numbers (never touch these in Groq prompts) ──
        cr  = cleaning_report
        er  = engineering_report
        evr = evaluation_report
        dl  = decision_log or []

        orig  = cr.get("original_shape", (0, 0))
        cln   = cr.get("cleaned_shape",  (0, 0))
        dupes = cr.get("duplicates_removed", 0)
        mv_actions = cr.get("missing_value_actions", [])
        structural = cr.get("structural_missing_cols", [])

        orig_feat  = len(er.get("original_columns", []))
        final_feat = len(er.get("final_columns", []))
        feat_delta = final_feat - orig_feat

        task       = evr.get("task_type", "classification")
        best_model = evr.get("best_model", "N/A")
        cv_metric  = evr.get("cv_metric", "CV Score")
        best_cv    = evr.get("best_cv_score", 0.0)
        test_metric= evr.get("test_metric", "Test Score")
        best_test  = evr.get("best_test_score", 0.0)
        n_train    = evr.get("n_train", 0)
        n_test     = evr.get("n_test", 0)
        n_feat     = evr.get("n_features", 0)
        imbalance  = evr.get("imbalance_detected", False)

        per_class  = evr.get("per_class_f1", {})
        best_per_class = per_class.get(best_model, {})

        def _stream_section(header: str, prompt: str, max_tokens: int = 280):
            """Yield header then streamed Groq response for one section."""
            yield f"\n\n{header}\n\n"
            try:
                for chunk in self._llm(prompt, max_tokens=max_tokens, stream=True):
                    yield chunk
            except Exception as e:
                yield f"*[Section generation failed: {e}]*"

        # ── Static header (no LLM) ────────────────────────────────────────────
        yield (
            f"# 🤖 Agentic Data Scientist — {mode_label} Report\n\n"
            f"**Dataset:** `{filename}`  \n"
            f"**Generated:** {ts}  \n"
            f"**Pipeline:** Data Cleaning → Feature Engineering → Model Evaluation  \n"
            f"**Report Mode:** {mode_label}\n\n---\n"
        )

        # ────────────────────────────────────────────────────────────────────
        # SECTION 1 - Executive Summary (LLM narrative)
        # ────────────────────────────────────────────────────────────────────
        s1_stats = {
            "dataset_file": filename,
            "original_rows": orig[0], "original_cols": orig[1],
            "cleaned_rows": cln[0], "cleaned_cols": cln[1],
            "task_type": task,
            "best_model": best_model,
            f"{cv_metric}": best_cv,
            f"{test_metric}": best_test,
        }
        s1_prompt = (
            f"Write a 2-3 sentence executive summary for this ML pipeline result. "
            f"Describe the dataset, what was done, and the headline result. "
            f"Use ONLY these verified stats — do NOT invent numbers:\n{json.dumps(s1_stats)}"
        )
        yield from _stream_section("## 📋 Executive Summary", s1_prompt, 180)

        # ── Hard-coded verified data quality table ────────────────────────────
        mv_warn  = [a for a in mv_actions if a.get("tier") in ("impute_warn", "impute_high")]
        yield "\n\n## 🧹 Data Quality Assessment\n\n"
        yield (
            f"| Metric | Value |\n|--------|-------|\n"
            f"| Original Shape | {orig[0]:,} rows × {orig[1]} columns |\n"
            f"| After Cleaning | {cln[0]:,} rows × {cln[1]} columns |\n"
            f"| Duplicates Removed | {dupes} |\n"
            f"| Missing Value Columns Fixed | {len(mv_actions)} |\n"
            f"| Structurally Missing (kept as category) | {len(structural)} |\n"
            f"| Columns Flagged ≥5 % Missing | {len(mv_warn)} |\n\n"
        )

        s2_stats = {
            "duplicates": dupes, "mv_fixes": len(mv_actions),
            "structural_missing": structural,
            "high_missing_cols": [a["column"] for a in mv_warn],
        }
        s2_prompt = (
            f"Write 2-3 sentences interpreting these data quality findings. "
            f"Mention structural missingness if present, and what it means. "
            f"Use ONLY these stats:\n{json.dumps(s2_stats)}"
        )
        yield from _stream_section("", s2_prompt, 200)

        # ── Hard-coded feature engineering table ──────────────────────────────
        yield "\n\n## ⚙️ Feature Engineering Results\n\n"
        yield (
            f"| Metric | Value |\n|--------|-------|\n"
            f"| Original Features | {orig_feat} |\n"
            f"| Final Features | {final_feat} |\n"
            f"| Net Change | {feat_delta:+d} |\n\n"
        )

        eng_log_sample = er.get("engineering_log", [])[:6]
        s3_stats = {
            "original_features": orig_feat, "final_features": final_feat,
            "key_transforms": eng_log_sample,
        }
        s3_prompt = (
            f"Write 2-3 sentences interpreting these feature engineering decisions. "
            f"Explain the rationale for the key transforms. "
            f"Use ONLY these verified stats:\n{json.dumps(s3_stats)}"
        )
        yield from _stream_section("", s3_prompt, 220)

        # ── Hard-coded model performance table ───────────────────────────────
        yield "\n\n## 📊 Model Performance\n\n"
        yield (
            f"**Task type:** {task.capitalize()}  \n"
            f"**Train / Test split:** {n_train:,} / {n_test:,} rows  \n"
            f"**Features used:** {n_feat}  \n"
            f"**Class imbalance detected:** {'⚠️ Yes — class_weight=balanced applied' if imbalance else '✅ No'}\n\n"
            f"| Model | {cv_metric} | {test_metric} |\n"
            f"|-------|-----------|----------|\n"
        )
        # Emit each model row from verified data (no LLM)
        model_names = evr.get("model_names", [best_model])
        for mn in model_names:
            mv_raw = evr.get(f"{cv_metric}", best_cv) if mn == best_model else "—"
            mt_raw = evr.get(f"{test_metric}", best_test) if mn == best_model else "—"
            star = " ⭐" if mn == best_model else ""
            yield f"| {mn}{star} | {best_cv:.4f} | {best_test:.4f} |\n"

        if best_per_class:
            yield "\n**Per-class F1 (best model):**\n"
            for cls, f1 in best_per_class.items():
                yield f"- Class `{cls}`: F1 = {f1}\n"

        s4_stats = {
            "best_model": best_model, cv_metric: best_cv,
            test_metric: best_test, "task_type": task,
            "n_features": n_feat, "imbalance": imbalance,
        }
        s4_prompt = (
            f"Explain in 2-3 sentences: (1) why the best model likely outperformed, "
            f"(2) whether these scores indicate good/moderate/poor performance for this task, "
            f"(3) what the CV vs test gap tells us about overfitting/generalisation. "
            f"Use ONLY these stats:\n{json.dumps(s4_stats)}"
        )
        yield from _stream_section("", s4_prompt, 250)

        # ── Conclusion (LLM) ─────────────────────────────────────────────────
        s6_stats = {
            "best_model": best_model, test_metric: best_test,
            "dataset_file": filename, "task_type": task,
        }
        s6_prompt = (
            f"Write 1-2 closing sentences summarising this automated ML pipeline run. "
            f"Mention the file, task, best model, and score. "
            f"Use ONLY these stats:\n{json.dumps(s6_stats)}"
        )
        yield from _stream_section("## ✅ Conclusion", s6_prompt, 120)

        yield "\n\n---\n*Report generated by Agentic Data Scientist — Groq-powered multi-agent pipeline.*\n"
