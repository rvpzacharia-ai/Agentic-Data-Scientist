from dataclasses import dataclass, field
import pandas as pd
from typing import Any, Dict, List, Optional

@dataclass
class PipelineContext:
    """
    Strict Pipeline State context.
    Passes between agents. Agents mutate only their respective dictionaries and DataFrames.
    """
    # Raw Data properties
    filename: str = "dataset.csv"
    target_column: Optional[str] = None
    task_type: str = "unknown"  # 'classification' or 'regression'
    
    # Validation / Preprocessing state
    column_fingerprints: Dict[str, str] = field(default_factory=dict)
    domain_info: str = "generic"
    health_score: int = 100
    
    # The split Data
    X_train_raw: Optional[pd.DataFrame] = None
    X_test_raw: Optional[pd.DataFrame] = None
    y_train: Optional[pd.Series] = None
    y_test: Optional[pd.Series] = None
    
    # State after cleaning
    X_train_clean: Optional[pd.DataFrame] = None
    X_test_clean: Optional[pd.DataFrame] = None
    
    # State after feature engineering
    X_train_eng: Optional[pd.DataFrame] = None
    X_test_eng: Optional[pd.DataFrame] = None
    
    # Model models/artifacts
    cleaning_artifacts: Dict[str, Any] = field(default_factory=dict)  # imputers
    engineering_artifacts: Dict[str, Any] = field(default_factory=dict)  # scalers, encoders
    
    # Reports
    cleaning_report: Dict[str, Any] = field(default_factory=dict)
    engineering_report: Dict[str, Any] = field(default_factory=dict)
    evaluation_report: Dict[str, Any] = field(default_factory=dict)
    
    # Full dataframe structures for final predictions / eval
    eval_results_df: Optional[pd.DataFrame] = None
    best_model_obj: Any = None
    
    # Decision logs from each agent
    decision_log: List[Dict[str, str]] = field(default_factory=list)
    
    def log_decision(self, agent: str, decision: str, reason: str, column: Optional[str] = None):
        """Standardized decision logging across agents"""
        self.decision_log.append({
            "agent": agent,
            "decision": decision,
            "reason": reason,
            "column": column or "all"
        })
