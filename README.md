# 🏛️ Loan Default Prediction & Explainable AI (XAI) Underwriting Engine

[![Python Version](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B.svg)](https://streamlit.io/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Machine%20Learning-F7931E.svg)](https://scikit-learn.org/)
[![Plotly](https://img.shields.io/badge/Plotly-Interactive%20Charts-3F4F75.svg)](https://plotly.com/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An enterprise-grade **Credit Risk Assessment, FICO-Calibrated Credit Scoring, and Automated Loan Underwriting Dashboard** built with **Machine Learning (Logistic Regression)**, **Explainable AI (XAI)**, and an interactive **Streamlit** dashboard.

---

## 📌 Table of Contents
- [Project Overview](#-project-overview)
- [Key Features](#-key-features)
- [System Architecture & Scoring Methodology](#-system-architecture--scoring-methodology)
- [Application Modules](#-application-modules)
- [Project Structure](#-project-structure)
- [Installation & Local Setup](#-installation--local-setup)
- [Usage Guide](#-usage-guide)
- [Model Performance & Governance](#-model-performance--governance)
- [Author & Acknowledgments](#-author--acknowledgments)

---

## 🎯 Project Overview

In commercial retail banking and non-banking financial companies (NBFCs), assessing credit default risk accurately is essential to maintaining portfolio health and optimizing capital allocation.

This project delivers an end-to-end credit risk underwriting platform that:
1. **Predicts Probability of Default (PD)** from applicant financial history and bureau data.
2. **Translates default probabilities into standard calibrated credit scores** (ranging from **300 to 900**).
3. **Explains decisions using Explainable AI (XAI)** to show positive and negative risk contributors.
4. **Calculates loan pricing and debt serviceability** (EMI, DTI, LTI ratios, and risk-adjusted APR).
5. **Provides What-If Simulation** and **Batch Portfolio Underwriting** for risk officers.

---

## 🚀 Key Features

- **⚡ Real-Time Underwriting & FICO Scoring:** Instant evaluation with interactive Plotly speedometer gauges.
- **🔍 Explainable AI (XAI) Factor Breakdown:** Feature contribution waterfall charts showing exactly why an applicant is approved or penalized.
- **👤 1-Click Persona Presets:** Pre-loaded borrower profiles (*Prime Tier-1*, *Salaried Professional*, *Stretched Retail*, *High-Risk Subprime*).
- **🔄 What-If Scenario Simulator:** Interactive sensitivity workbench to simulate score improvement with adjusted variables.
- **📊 Batch Portfolio Underwriting:** Vectorized scoring for batches of loan applicants with interactive portfolio distribution charts and CSV exports.
- **📄 Downloadable Underwriting Memorandum:** Generates formatted credit audit dossiers for underwriting compliance.
- **🎨 Modern Fintech Aesthetic:** Dark/Light mode glassmorphism UI with dynamic KPI cards.

---

## 📐 System Architecture & Scoring Methodology

The credit risk engine uses a calibrated Logistic Regression model on normalized applicant and credit bureau features.

### 1. Log-Odds Linear Formulation
$$z = \beta_0 + \sum_{i=1}^{n} \beta_i \cdot x_i$$

### 2. Default Probability (Sigmoid)
$$P(\text{Default}) = \frac{1}{1 + e^{-z}}$$

### 3. Credit Score Calibration
$$\text{Credit Score} = 300 + \big(1 - P(\text{Default})\big) \times 600$$

### 4. Credit Policy Decision Matrix
| Risk Tier | Credit Score Range | Default Probability | Underwriting Decision | Recommended Pricing (APR) |
| :--- | :--- | :--- | :--- | :--- |
| **Tier 1 (Prime)** | **750 - 900** | $< 2.5\%$ | **Approve (Fast-Track)** | $8.49\% - 10.25\%$ |
| **Tier 2 (Standard)** | **650 - 749** | $2.5\% - 8.0\%$ | **Approve (Standard)** | $10.50\% - 12.75\%$ |
| **Tier 3 (Subprime)** | **500 - 649** | $8.0\% - 25.0\%$ | **Conditional Approval** | $13.50\% - 16.50\%$ (Collateral Mandate) |
| **Tier 4 (Decline)** | **300 - 499** | $> 25.0\%$ | **Decline / High Risk** | Exceeds Risk Tolerance |

---

## 💻 Application Modules

### 1. 📋 Single Applicant Underwriting
- **Applicant & Bureau Inputs:** Age, Verified Income, Residence Type, Credit Utilization %, Delinquency Ratio %, Avg DPD, Active Loan Accounts, Requested Loan Amount, Tenure, and Facility Type.
- **Live KPI Ribbon:** Instant Loan-to-Income (LTI) ratio with dynamic risk pills, monthly cashflow, and suggested loan limits.
- **Visual Analytics:** Speedometer gauge, default risk vs. confidence donut chart, and loan amortization schedule.
- **Explainable AI Bar Chart:** Relative positive/negative factor impacts.

### 2. 🔄 What-If Scenario Simulator
- Sliders for Loan Quantum, Tenure, Utilization %, Delinquency %, and Security Type.
- Live delta comparison scorecard showing $\Delta \text{ Score}$, $\Delta \text{ Risk}$, and $\Delta \text{ EMI}$.
- Personalized actionable recommendations on how to boost the score to the next tier.

### 3. 📊 Batch Portfolio Underwriting
- Upload custom CSV or test with pre-loaded 30-applicant batch.
- Computes Total Volume, Portfolio Average Score, and Overall Approval Rate.
- Filterable data table with instant annotated CSV export.

### 4. 🧠 Model Transparency & Governance
- Mathematical formulas, feature coefficient weights, and risk policy documentation.

---

## 📂 Project Structure

```plaintext
loan-default-prediction-xai/
├── app/
│   ├── artifacts/
│   │   └── model_data.joblib          # Trained ML model & MinMaxScaler pipeline
│   ├── main.py                        # Streamlit multi-tab application UI
│   ├── prediction_helper.py           # Core prediction, XAI & batch scoring engine
│   └── sample_applicant_batch.csv     # Pre-packaged batch testing dataset
├── artifacts/
│   └── model_data.joblib              # Root copy of model artifacts
├── bureau_data.csv                    # Credit bureau historical data
├── customers.csv                      # Customer demographic data
├── loans.csv                          # Historical loan performance data
├── credit_risk_model_codebasics.ipynb # Model training & EDA Jupyter Notebook
├── requirements.txt                   # Project dependencies
├── .gitignore                         # Git ignore configurations
└── README.md                          # Documentation
```

---

## ⚙️ Installation & Local Setup

### 1. Clone the Repository
```bash
git clone https://github.com/KrishPatel1905/loan-default-prediction-xai.git
cd loan-default-prediction-xai
```

### 2. Create a Virtual Environment
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit Application
```bash
streamlit run app/main.py
```

The application will launch locally at `http://localhost:8501`.

---

## 🛠️ Technology Stack

- **Frontend & Dashboard:** Streamlit, HTML5, Custom CSS
- **Data Visualizations:** Plotly Graph Objects & Express
- **Machine Learning:** Scikit-Learn (LogisticRegression, MinMaxScaler)
- **Data Processing:** Pandas, NumPy
- **Model Serialization:** Joblib

---

## 📄 License
This project is open-source and available under the [MIT License](LICENSE).
