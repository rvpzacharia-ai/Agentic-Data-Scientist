# 🤖 Agentic Data Scientist

A **multi-agent AI pipeline** that automates the entire data science workflow — from data cleaning to model evaluation — powered by **CrewAI** and **Groq LLMs**.

Upload any CSV, and the system automatically detects the target column, cleans data, engineers features, trains & evaluates models, and generates a full report. All through a beautiful Streamlit UI.

---

## ✨ Features

- **Auto Target Detection** — Intelligently identifies the target column with confidence scoring
- **Domain-Aware Analysis** — Detects dataset domain (Finance, Healthcare, Telecom, etc.)
- **Dataset Health Score** — 0-100 quality assessment before pipeline runs
- **4-Agent Pipeline:**
  - 🧹 **Data Cleaner** — Tiered imputation, outlier detection (IQR + Isolation Forest), structural missingness handling
  - ⚙️ **Feature Engineer** — Scaling, polynomial features, mutual information selection, lineage tracking
  - 📊 **Model Evaluator** — 5-fold CV, concurrent 3-tier model comparison, calibration curves
  - 📝 **Report Generator** — Streamed reports with Technical/Executive modes
- **Leakage-Free** — Train/test split enforced before any transformations
- **Interactive EDA** — Adaptive visualisations based on column fingerprinting
- **Groq-Powered** — Fast inference using Llama 3.3 70B via Groq API

---

## 📁 Project Structure

```
agentic_data_scientist/
├── app.py                      # Main Streamlit application
├── requirements.txt            # Python dependencies
├── .env.example                # Environment variable template
├── .gitignore                  # Git ignore rules
├── agents/                     # Agent modules
│   ├── __init__.py
│   ├── data_cleaner.py         # Data cleaning agent
│   ├── feature_engineer.py     # Feature engineering agent
│   ├── model_evaluator.py      # Model evaluation agent
│   └── report_generator.py     # Report generation agent
├── crew/                       # CrewAI orchestration
│   ├── agents.py               # Agent definitions
│   ├── crew_runner.py          # Pipeline runner
│   ├── llm_config.py           # LLM configuration
│   ├── tasks.py                # Task definitions
│   └── tools/
│       └── data_tools.py       # Custom CrewAI tools
└── utils/                      # Utilities
    ├── __init__.py
    ├── base_agent.py           # Base agent class
    ├── pipeline_context.py     # Pipeline context manager
    ├── target_detector.py      # Auto target column detection
    └── validators.py           # Input validators
```

---

## 🚀 Quick Start

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/agentic_data_scientist.git
cd agentic_data_scientist
```

### 2. Create a virtual environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS/Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Set up environment variables

```bash
# Copy the example env file
cp .env.example .env

# Edit .env and add your Groq API key
# Get one free at https://console.groq.com/keys
```

Your `.env` file should look like:
```
GROQ_API_KEY=gsk_your_actual_api_key_here
GROQ_MODEL=llama-3.3-70b-versatile
```

### 5. Run the app

```bash
streamlit run app.py
```

The app will open at `http://localhost:8501`. Upload any CSV file and hit **🚀 Run Pipeline**!

---

## 🔑 Getting a Groq API Key

1. Go to [console.groq.com](https://console.groq.com)
2. Sign up / Log in
3. Navigate to **API Keys**
4. Create a new key (starts with `gsk_`)
5. Paste it in your `.env` file

---

## 📤 Push to GitHub

Run these commands from the project root folder:

```bash
# Initialize git (if not already done)
git init

# Add all files
git add .

# Commit
git commit -m "Initial commit: Agentic Data Scientist"

# Create repo on GitHub first, then:
git remote add origin https://github.com/YOUR_USERNAME/agentic_data_scientist.git
git branch -M main
git push -u origin main
```

> ⚠️ **Important:** The `.gitignore` is already configured to exclude `.env` (your API key), `venv/`, `__pycache__/`, CSV data files, and generated images. Your secrets are safe!

---

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| **Streamlit** | Web UI |
| **CrewAI** | Multi-agent orchestration |
| **Groq** | LLM inference (Llama 3.3 70B) |
| **scikit-learn** | ML models & evaluation |
| **Plotly** | Interactive visualisations |
| **pandas / numpy** | Data processing |

---

## 📄 License

MIT License — feel free to use, modify, and distribute.
