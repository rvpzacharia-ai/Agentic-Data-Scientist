import pandas as pd
from typing import Optional

def validate_cleaning(context):
    """Assertions to ensure Data Cleaning didn't corrupt the data or leak."""
    if context.X_train_clean is None or context.X_test_clean is None:
        raise AssertionError("Data Cleaner failed to output cleaned datasets.")
        
    assert len(context.X_train_clean) == len(context.X_train_raw), "Cleaning removed rows from training set (leakage/data loss constraint violation)."
    assert len(context.X_test_clean) == len(context.X_test_raw), "Cleaning removed rows from test set."
    
    train_nulls = context.X_train_clean.isnull().sum().sum()
    if train_nulls > 0:
        raise AssertionError(f"Target has {train_nulls} nulls after cleaning in training set.")
        
    assert context.target_column not in context.X_train_clean.columns, "Target column leaked into training features."

def validate_engineering(context):
    """Assertions to ensure Feature Engineering applied correctly and consistently."""
    if context.X_train_eng is None or context.X_test_eng is None:
        raise AssertionError("Feature Engineering failed to output engineered datasets.")
        
    assert context.X_train_eng.shape[0] == len(context.X_train_raw), "Feature Engineering altered row counts."
    
    # Ensure test set has the EXACT same columns as train set
    train_cols = list(context.X_train_eng.columns)
    test_cols = list(context.X_test_eng.columns)
    assert train_cols == test_cols, f"Mismatch in feature columns between TRAIN and TEST.\\nMissing in train: {set(test_cols) - set(train_cols)}\\nMissing in test: {set(train_cols) - set(test_cols)}"

    # Ensure no data leakage. 
    # Not trivial to test via assert structurally, but we ensure the shapes and structures hold up.
    assert context.target_column not in context.X_train_eng.columns, "Target column leaked into engineered training features."

def validate_evaluation(context):
    """Assertions to ensure Evaluation didn't fail."""
    assert context.eval_results_df is not None and not context.eval_results_df.empty, "Model Evaluator returned empty results."
    assert context.best_model_obj is not None, "Best model object was not saved."
