"""
CrewAI Agents — Groq-Powered Data Science Specialists
Each agent uses the Groq LLM (llama-3.3-70b) for reasoning and tool selection.
"""

import os
from crewai import Agent
from crew.llm_config import get_llm

os.environ["OPENAI_API_KEY"] = "NA"


def get_agents(model_name: str | None = None):
    """Create and return the 3 pipeline agents."""
    llm = get_llm(model_name=model_name)

    cleaner = Agent(
        role="Data Cleaning Specialist",
        goal=(
            "Clean the dataset by fixing data types, removing duplicates, "
            "handling missing values, and capping outliers."
        ),
        backstory=(
            "You are a meticulous Data Cleaner. You MUST call every cleaning "
            "tool in order: first 'Get Dataset Profile', then 'Fix Data Types', "
            "then 'Remove Duplicates', then 'Handle Missing Values', then "
            "'Handle Outliers'. Call each tool exactly once."
        ),
        verbose=True,
        llm=llm,
        max_iter=6,
        allow_delegation=False,
    )

    engineer = Agent(
        role="Feature Engineering Specialist",
        goal=(
            "Transform the cleaned dataset by encoding categorical variables "
            "and scaling numeric features for ML readiness."
        ),
        backstory=(
            "You are an expert Feature Engineer. You MUST call the tools in "
            "order: first 'Get Dataset Profile', then 'Encode Categorical "
            "Variables', then 'Scale Numeric Variables'. Call each tool once."
        ),
        verbose=True,
        llm=llm,
        max_iter=4,
        allow_delegation=False,
    )

    evaluator = Agent(
        role="Model Evaluation Specialist",
        goal=(
            "Train baseline ML models and report their performance metrics. "
            "Identify the best model."
        ),
        backstory=(
            "You are a rigorous ML Evaluator. Call the 'Train and Evaluate "
            "Models' tool exactly once to train models and get results."
        ),
        verbose=True,
        llm=llm,
        max_iter=3,
        allow_delegation=False,
    )

    return cleaner, engineer, evaluator
