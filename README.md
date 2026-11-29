# Explainable AI for Deep Learning

An Explainable AI (XAI) application that uses **SHAP (SHapley Additive Explanations)** to interpret machine learning/deep learning predictions and provide human-readable explanations of model behavior.

The project includes a **Streamlit dashboard** for exploring predictions, feature importance, SHAP explanations, and multiple application use cases.

## Features

- Explainable AI using SHAP
- Global feature importance analysis
- Local/sample-level explanations
- SHAP value computation and visualization
- Interactive Streamlit dashboard
- Multiple XAI use cases
- Deep learning model integration
- Model prediction analysis
- Visual interpretation of important features

## Project Structure

```text
Explainable-AI-for-Deep-Learning/
│
├── app/
│   └── dashboard.py              # Streamlit dashboard
│
├── src/
│   ├── deep_model.py             # Deep learning model
│   └── xai_engine.py             # XAI/SHAP explanation engine
│
├── use_cases/
│   ├── finance_xai.py            # Finance use case
│   ├── government_xai.py          # Government benefits use case
│   └── healthcare_xai.py          # Healthcare use case
│
├── tests/
│   └── test_xai_engine.py        # XAI engine tests
│
├── dataset.csv                   # Dataset
├── Default.xlsx                  # Supporting dataset
├── requirements.txt              # Python dependencies
└── README.md
```

## Technologies Used

- **Python**
- **Streamlit**
- **SHAP**
- **Deep Learning**
- **Pandas**
- **NumPy**
- **Scikit-learn**
- **Matplotlib**

## Installation

### 1. Clone the repository

```bash
git clone <YOUR-GITHUB-REPOSITORY-URL>
cd Explainable-AI-for-Deep-Learning
```

### 2. Create a virtual environment

Windows:

```powershell
python -m venv .venv
```

### 3. Activate the virtual environment

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```powershell
pip install -r requirements.txt
```

## Running the Application

Start the Streamlit dashboard using:

```powershell
streamlit run app/dashboard.py
```

After starting the application, Streamlit will provide a local URL, usually:

```text
http://localhost:8501
```

Open the URL in a browser to access the dashboard.

## XAI Pipeline

The application follows the general workflow:

```text
Dataset
   ↓
Data Processing
   ↓
Deep Learning Model
   ↓
Model Prediction
   ↓
SHAP Explanation Engine
   ↓
Feature Importance
   ↓
Global & Local Explanations
   ↓
Streamlit Dashboard
```

## SHAP Explanations

The project uses SHAP to understand how individual features influence model predictions.

### Global Explanation

Global SHAP analysis identifies the features that have the greatest overall influence on the model's predictions.

The dashboard computes SHAP values across multiple samples and presents the resulting feature importance.

### Local Explanation

Local explanations show how individual features contribute to a particular prediction.

This helps users understand **why the model produced a specific result**, rather than only seeing the final prediction.

## Use Cases

The project contains separate XAI implementations for different domains.

### Finance

`use_cases/finance_xai.py`

Demonstrates how explainability can be used to understand predictions in a financial context.

### Government Benefits

`use_cases/government_xai.py`

Demonstrates how explainability can help understand predictions related to government-benefit eligibility and decision-making.

### Healthcare

`use_cases/healthcare_xai.py`

Demonstrates how XAI can help interpret predictions in healthcare-related applications.

## Model Explainability

The main XAI functionality is implemented in:

```text
src/xai_engine.py
```

The engine is responsible for generating SHAP-based explanations and calculating feature contributions.

The deep learning model is implemented in:

```text
src/deep_model.py
```

## Testing

Tests for the XAI engine are located in:

```text
tests/test_xai_engine.py
```

Run the tests using:

```powershell
pytest
```

## Performance

The project evaluates model predictions and explainability results using quantitative metrics.

For the government-benefits use case, the model achieved approximately **95.50% prediction accuracy** in the project's evaluation.

The Streamlit dashboard also performs SHAP analysis over selected samples to generate global explanations.

## Why Explainable AI?

Traditional machine learning and