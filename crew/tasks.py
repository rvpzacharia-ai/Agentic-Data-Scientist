"""
CrewAI Tasks — Sequential Data Science Pipeline
Defines the cleaning → engineering → evaluation task chain.

FIXES APPLIED (v2):
  - engineering_task: LLM was hallucinating encoding names and column counts.
    Fix: (1) Call Get Dataset Profile BEFORE and AFTER each step to track
    exact column deltas. (2) Explicit per-strategy dimensionality rules given
    to the LLM so it cannot confuse Label / One-Hot / Ordinal. (3) Expected
    output mandates verbatim reporting from tool returns — not inference.
"""

from crewai import Task
from crew.tools.data_tools import (
    get_dataset_profile,
    fix_data_types,
    remove_duplicates,
    handle_missing_values,
    handle_outliers,
    encode_categorical_variables,
    scale_numeric_variables,
    train_and_evaluate_models,
)


def get_tasks(cleaner, engineer, evaluator):
    """Create the sequential task list for the Crew pipeline."""

    # ──────────────────────────────────────────────────────────────────────────
    # TASK 1 — Data Cleaning
    # ──────────────────────────────────────────────────────────────────────────
    cleaning_task = Task(
        description=(
            "You must clean the dataset. Follow these steps IN ORDER:\n"
            "1. Call 'Get Dataset Profile' to see the data structure\n"
            "2. Call 'Fix Data Types' to convert text-numeric columns\n"
            "3. Call 'Remove Duplicates' to drop duplicate rows\n"
            "4. Call 'Handle Missing Values' to fill or drop missing data\n"
            "5. Call 'Handle Outliers' to cap extreme values\n"
            "Return a brief summary of all actions taken."
        ),
        expected_output="A summary of data cleaning steps performed and their results.",
        agent=cleaner,
        tools=[
            get_dataset_profile,
            fix_data_types,
            remove_duplicates,
            handle_missing_values,
            handle_outliers,
        ],
    )

    # ──────────────────────────────────────────────────────────────────────────
    # TASK 2 — Feature Engineering  ← THIS WAS THE BROKEN TASK
    #
    # ROOT CAUSE OF PREVIOUS BUGS:
    #   The agent was summarising encoding methods from memory instead of
    #   reading tool return values. It confused Label/One-Hot/Ordinal and
    #   invented column counts.
    #
    # FIXES:
    #   A. Agent must call 'Get Dataset Profile' BEFORE and AFTER encoding,
    #      and BEFORE and AFTER scaling, to obtain ground-truth column counts.
    #   B. Exact dimensionality rules are spelled out so the LLM cannot
    #      confuse encoding strategies.
    #   C. The agent is explicitly told to copy column names and counts from
    #      tool OUTPUT — NEVER from its own prior knowledge.
    #   D. Expected output requires exact numbers derived only from tool calls.
    # ──────────────────────────────────────────────────────────────────────────
    engineering_task = Task(
        description=(
            "You must engineer features on the cleaned dataset.\n\n"

            "═══════════════════════════════════════════════\n"
            "ENCODING STRATEGY RULES — READ CAREFULLY\n"
            "═══════════════════════════════════════════════\n"
            "Use EXACTLY the following rules to decide which encoding to apply "
            "and to correctly report the dimensionality change:\n\n"
            "• ORDINAL ENCODING  → for ordered categories (e.g. low/medium/high).\n"
            "  Column count change: 0 (replaces original column in-place with integers).\n"
            "  Scaled afterwards: YES (it becomes a numeric column).\n\n"
            "• ONE-HOT ENCODING  → for nominal/unordered categories.\n"
            "  Column count change: (N_unique_values − 1) NEW columns added, "
            "original column REMOVED. Net = +N_unique − 1.\n"
            "  Example: 'gender' has 2 values → net +1 column. "
            "'platform_usage' has 3 values → net +2 columns.\n"
            "  Scaled afterwards: NO (binary 0/1 columns are skipped by scaler).\n\n"
            "• LABEL ENCODING    → ONLY for high-cardinality columns (>10 unique values).\n"
            "  Column count change: 0 (replaces in-place).\n"
            "  Scaled afterwards: YES.\n"
            "  IMPORTANT: Label encoding NEVER reduces dimensionality. It only "
            "converts text to integers while keeping the same number of columns.\n\n"

            "═══════════════════════════════════════════════\n"
            "REQUIRED STEPS — EXECUTE IN THIS EXACT ORDER\n"
            "═══════════════════════════════════════════════\n"
            "Step 1. Call 'Get Dataset Profile'. Record the EXACT total column count "
            "from the tool output. Call this N_before_encoding.\n\n"
            "Step 2. Call 'Encode Categorical Variables'. The tool will return a "
            "JSON result listing EACH column it processed and WHICH encoding method "
            "it applied. You MUST read these values directly from the tool output — "
            "do NOT infer or guess encoding methods from column names.\n\n"
            "Step 3. Call 'Get Dataset Profile' again immediately after encoding. "
            "Record the new total column count. Call this N_after_encoding.\n"
            "Verify: N_after_encoding − N_before_encoding must equal the sum of "
            "per-column net changes you computed from the tool output in Step 2.\n\n"
            "Step 4. Call 'Scale Numeric Variables'. The tool will return a list of "
            "EXACTLY which columns it scaled. Record this count from the tool output. "
            "Binary one-hot columns are automatically skipped by the scaler.\n\n"
            "Step 5. Call 'Get Dataset Profile' one final time. Record N_final.\n\n"

            "═══════════════════════════════════════════════\n"
            "REPORTING RULES\n"
            "═══════════════════════════════════════════════\n"
            "• ONLY report encoding method names that appear in the tool output JSON.\n"
            "• ONLY report column counts that you recorded from tool outputs in "
            "Steps 1, 3, and 5.\n"
            "• NEVER report an encoding method from memory or assumption.\n"
            "• NEVER claim label encoding reduces dimensionality.\n"
            "• Your final summary MUST include:\n"
            "  - Each categorical column processed: name, encoding applied (from tool), "
            "    unique value count, net column change.\n"
            "  - N_before_encoding, N_after_encoding, N_final (all from tool calls).\n"
            "  - Exact number of columns scaled (from scaler tool output).\n"
        ),
        expected_output=(
            "A precise feature engineering summary that contains ONLY values "
            "obtained from tool outputs (not inferred). Must include:\n"
            "1. Per-column encoding table: column name | encoding method (verbatim "
            "from tool) | unique values | net dimensionality change.\n"
            "2. Dimensionality timeline: original_cols → after_encoding_cols → "
            "final_cols (all three from Get Dataset Profile calls).\n"
            "3. Exact count of columns scaled (from Scale Numeric Variables output).\n"
            "4. Confirmation that dimensionality math is consistent "
            "(after − before = sum of net changes)."
        ),
        agent=engineer,
        tools=[
            get_dataset_profile,
            encode_categorical_variables,
            scale_numeric_variables,
        ],
    )

    # ──────────────────────────────────────────────────────────────────────────
    # TASK 3 — Model Evaluation
    # ──────────────────────────────────────────────────────────────────────────
    evaluation_task = Task(
        description=(
            "Evaluate machine learning models on the prepared dataset.\n"
            "Call 'Train and Evaluate Models' to train 3 baseline models "
            "and get performance metrics.\n"
            "Report EACH model's metrics individually in a comparison table. "
            "Every model MUST show its own unique scores — if any two models "
            "have identical scores to 4 decimal places, re-run the tool.\n"
            "Then state which model is best and why."
        ),
        expected_output=(
            "A table showing EACH model's individual metrics separately. "
            "Every model MUST have different numbers — if any two models show "
            "identical scores to 4 decimal places, re-run the tool. "
            "Then state the best model and its score."
        ),
        agent=evaluator,
        tools=[train_and_evaluate_models],
    )

    return [cleaning_task, engineering_task, evaluation_task]