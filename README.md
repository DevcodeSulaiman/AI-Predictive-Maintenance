<div align="center">

# 🏭 AI-Powered Predictive Maintenance for Industrial Equipment

### *Forecasting machine failures 7 days before they happen using IoT sensor telemetry, gradient-boosted ensembles, and threshold-optimized inference.*

[![Python](https://img.shields.io/badge/Python-3.10-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![CatBoost](https://img.shields.io/badge/CatBoost-Optimized-FFCC00?style=for-the-badge&logo=yandex&logoColor=black)](https://catboost.ai/)
[![XGBoost](https://img.shields.io/badge/XGBoost-Classifier-EB6424?style=for-the-badge)](https://xgboost.readthedocs.io/)
[![LightGBM](https://img.shields.io/badge/LightGBM-Classifier-9ACD32?style=for-the-badge)](https://lightgbm.readthedocs.io/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML%20Pipeline-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Optuna](https://img.shields.io/badge/Optuna-Tuning-3B82F6?style=for-the-badge)](https://optuna.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Gradio](https://img.shields.io/badge/Gradio-Web%20UI-F97316?style=for-the-badge)](https://www.gradio.app/)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?style=for-the-badge&logo=docker&logoColor=white)](https://www.docker.com/)

*DEPI Project – Team 2*

[Overview](#-project-overview) •
[Architecture](#-system-architecture) •
[Results](#-performance-and-results) •
[Setup](#-installation-and-setup) •
[API & Deployment](#-api-usage-and-deployment) •
[Roadmap](#-limitations--roadmap)

</div>

---

## 📋 Table of Contents

1. [Project Overview](#-project-overview)
2. [Problem Statement](#-problem-statement)
3. [Proposed Solution](#-proposed-solution)
4. [Key Features](#-key-features)
5. [Technology Stack](#-technology-stack)
6. [System Architecture](#-system-architecture)
7. [Application Workflow](#-application-workflow)
8. [Project Structure](#-project-structure)
9. [Dataset and Data Processing](#-dataset-and-data-processing)
10. [Machine Learning and AI Models](#-machine-learning-and-ai-models)
11. [Performance and Results](#-performance-and-results)
12. [Visual Analysis](#-visual-analysis)
13. [Installation and Setup](#-installation-and-setup)
14. [API Usage and Deployment](#-api-usage-and-deployment)
15. [Testing and Verification](#-testing-and-verification)
16. [Limitations & Roadmap](#-limitations--roadmap)
17. [Contributing](#-contributing)
18. [Author & Acknowledgements](#-author--acknowledgements)

---

## 🎯 Project Overview

**AI-Powered Predictive Maintenance for Industrial Equipment** is an end-to-end machine learning system that predicts whether an industrial machine will experience a failure within the next **7 days** (`Failure_Within_7_Days`). Trained on a **500,000-record** multi-machine IoT telemetry dataset spanning **33 industrial machine types**, the pipeline combines domain-driven feature engineering, class-imbalance resampling (`BorderlineSMOTE`), automated hyperparameter tuning (`Optuna`), multi-model ensembling, and F1-optimized decision thresholding.

The best-performing model—**CatBoost Optimized**—achieves **0.982 ROC-AUC**, **96.18% overall accuracy**, and **0.709 F1-score** on the imbalanced minority failure class (~5.94% positive rate) across a **75,000-sample** held-out test set. It is packaged with both a **containerized FastAPI REST API** (for real-time and batch scoring) and an **interactive Gradio UI**.

---

## ❗ Problem Statement

Unplanned downtime in manufacturing and heavy industry is extraordinarily costly:

- **Reactive Maintenance** (*run-to-failure*) leads to catastrophic breakdowns, emergency repair premiums, safety hazards, and halted production lines.
- **Preventive Maintenance** (*fixed schedules*) wastes technician hours and spare parts by servicing healthy machines too early, while still missing sudden degradation between intervals.
- **Severe Class Imbalance**: In real-world industrial fleets, healthy operating states vastly outnumber imminent failures (~15.8:1 in this dataset's test split). Standard classifiers optimizing raw accuracy easily miss failures while appearing deceptively accurate.

---

## 💡 Proposed Solution

This repository delivers a complete, reproducible pipeline that shifts maintenance from reactive/scheduled to **condition-based and predictive**:

1. **Multi-Signal Feature Engineering**: Transforms 18 raw sensor, operational, fluid, power, and maintenance-history signals plus 33 one-hot-encoded machine types into **85 model-ready features** capturing degradation rates, stress indices, overdue windows, and composite risk scores.
2. **Imbalance-Aware Training**: Applies `BorderlineSMOTE` to focus synthetic oversampling near difficult decision boundaries, paired with class-weighted learners.
3. **Model Diversity & Optimization**: Tunes **XGBoost** and **CatBoost** with **Optuna**, trains **LightGBM**, **Random Forest**, and **Isotonic-Calibrated CatBoost**, and combines the top base learners via **Soft Voting** and **Stacking** ensembles.
4. **Business-Aligned Thresholding**: Scans thresholds (`0.10` → `0.90`) on the validation set to maximize **F1-score** rather than blindly using `0.50`.
5. **Production Serving**: Packages the serialized CatBoost model, `StandardScaler`, feature schema, and optimal threshold inside a **Dockerized FastAPI service** and a **Gradio web app**.

---

## ✨ Key Features

- **End-to-End Modular ML Pipeline** (`src/main_pipeline.py`) supporting both `--mode train` and `--mode inference` CLI workflows (plus automatic Google Colab detection).
- **85-Feature Engineering Engine** covering machine age polynomials, log/sqrt/squared operational hours, fluid ratios, power consumption metrics, error densities, multi-sensor stress indices, percentile flags, and composite risk scores.
- **Resampling Benchmark** comparing `SMOTE`, `BorderlineSMOTE`, `ADASYN`, and `SMOTETomek` on minority-class separation.
- **Automated Hyperparameter Tuning** via **Optuna** targeting validation F1-score for XGBoost and CatBoost.
- **7 Trained & Evaluated Models** including individual GBDTs, Random Forest, probability calibration (`CalibratedClassifierCV`), `StackingClassifier`, and soft `VotingClassifier`.
- **Per-Model Threshold Optimization** and comprehensive error analysis (TP/FP/TN/FN counts, probability distributions, and CSV exports).
- **Containerized REST API** (`deployment/app/main.py`) with `/health`, `/predict`, and `/predict_batch` endpoints powered by FastAPI and Uvicorn.
- **Interactive Web Interface** (`deployment/app/app.py`) built with Gradio for quick manual risk checks.
- **Pre-Trained Model Artifacts** stored directly in `models/` and `deployment/artifacts/`, with an external Google Drive backup for all 7 pretrained models.

---

## 🛠️ Technology Stack

| Category | Technologies |
| :--- | :--- |
| **Language** | Python 3.10 |
| **ML & Gradient Boosting** | `catboost`, `xgboost`, `lightgbm`, `scikit-learn` (`RandomForestClassifier`, `StackingClassifier`, `VotingClassifier`, `CalibratedClassifierCV`, `LogisticRegression`, `StandardScaler`) |
| **Imbalanced Learning** | `imbalanced-learn` (`SMOTE`, `BorderlineSMOTE`, `ADASYN`, `SMOTETomek`) |
| **Hyperparameter Tuning** | `optuna` |
| **Data Processing & Math** | `pandas`, `numpy`, `scipy` (`fft` in EDA notebook) |
| **Visualization** | `matplotlib`, `seaborn` |
| **Model Serialization** | `joblib` (`.pkl`), JSON (`feature_names.json`, `model_thresholds.json`) |
| **API & Web UI** | `fastapi`, `uvicorn[standard]`, `pydantic`, `gradio` |
| **Containerization** | Docker (`python:3.10-slim`) |
| **Notebooks & EDA** | Jupyter Notebook (`notebooks/notebook.ipynb`) |

---

## 🏗️ System Architecture

```mermaid
flowchart TB
    subgraph DataLayer["Data Layer"]
        RAW["Compressed Data Splits<br/>data/*.rar (500k rows)"]
        CSV["Extracted CSVs<br/>train.csv / val.csv / test_with_target.csv"]
        RAW --> CSV
    end

    subgraph MLPipeline["Training & Evaluation Pipeline (src/)"]
        PREP["data_preparing.py<br/>Feature Engineering (85 features)<br/>Median Imputation + StandardScaler"]
        TRAIN["data_training.py<br/>BorderlineSMOTE + Optuna<br/>7 Models & Ensembles"]
        EVAL["data_evaluation.py<br/>Threshold Optimization<br/>Metrics, Plots & Error Analysis"]
        ORCH["main_pipeline.py<br/>CLI Orchestrator"]
        CSV --> PREP --> TRAIN --> EVAL
        ORCH -.-> PREP
        ORCH -.-> TRAIN
        ORCH -.-> EVAL
    end

    subgraph Artifacts["Serialized Artifacts"]
        MOD["models/ & deployment/artifacts/<br/>BEST_CatBoost_Optimized.pkl<br/>scaler.pkl<br/>feature_names.json<br/>model_thresholds.json"]
        EVAL --> MOD
    end

    subgraph Serving["Serving & Deployment Layer (deployment/)"]
        UTILS["model_utils.py<br/>Feature Alignment & Inference"]
        API["FastAPI Service (main.py)<br/>GET /health<br/>POST /predict | /predict_batch"]
        UI["Gradio Web UI (app.py)<br/>Interactive Single Prediction"]
        DOCKER["Docker Container<br/>python:3.10-slim :8080"]
        MOD --> UTILS --> API --> DOCKER
        MOD --> UI
    end

    CLIENT["Users / Industrial Systems"] -->|"JSON / HTTP :8080"| DOCKER
    CLIENT -->|"Web Browser"| UI
```

---

## 🔄 Application Workflow

```mermaid
flowchart LR
    A["1. Ingest Sensor Payload<br/>(Single dict or Batch list)"] --> B["2. Advanced Feature Engineering<br/>(Ratios, Stress Index, Risk Flags,<br/>Machine_Type One-Hot)"]
    B --> C["3. Align to 85 Expected Features<br/>(Fill missing with 0, order columns)"]
    C --> D["4. StandardScaler Transform<br/>(Using fitted scaler.pkl)"]
    D --> E["5. CatBoost Optimized Inference<br/>predict_proba()[:, 1]"]
    E --> F{"6. Threshold Check<br/>prob >= 0.51 ?"}
    F -->|"Yes (1)"| G["Failure Predicted<br/>Trigger Maintenance Alert"]
    F -->|"No (0)"| H["Healthy<br/>Continue Monitoring"]
```

---

## 📂 Project Structure

```text
AI-powered-predictive-maintenance/
│
├── data/                                    # Compressed dataset archives (extract to CSV before training)
│   ├── data.rar                             # Full 500,000-row dataset
│   ├── train.rar                            # Training split
│   ├── val.rar                              # Validation split
│   ├── test.rar                             # Unlabeled test split
│   └── test_with_target.rar                 # Labeled test split (75,000 rows)
│
├── notebooks/
│   └── notebook.ipynb                       # EDA, missing-value audit, IQR outlier analysis, PCA, FFT & time-series features
│
├── src/                                     # Modular ML pipeline
│   ├── main_pipeline.py                     # CLI orchestrator (--mode train | --mode inference)
│   ├── data_preparing.py                    # Data loading, 85-feature engineering, imputation & StandardScaler
│   ├── data_training.py                     # Resampling benchmark, Optuna tuning, 7-model training
│   ├── data_evaluation.py                   # Threshold optimization, metrics, plots & error analysis
│   ├── loading_model.py                     # PredictiveMaintenanceModel wrapper class
│   └── loading_test.py                      # Smoke-test script for loading, single/batch prediction & pipeline alignment
│
├── models/                                  # Pretrained models & metadata
│   ├── BEST_CatBoost_Optimized.pkl          # Best single model (~4.4 MB)
│   ├── CatBoost_Optimized.pkl               # Tuned CatBoost classifier
│   ├── CatBoost_Calibrated.pkl              # Isotonic-calibrated CatBoost (~17.5 MB)
│   ├── LightGBM_Optimized.pkl               # Tuned LightGBM classifier (~2.3 MB)
│   ├── XGBoost_Optimized.pkl                # Tuned XGBoost classifier (~6.4 MB)
│   ├── scaler.pkl                           # Fitted StandardScaler
│   ├── feature_names.json                   # Ordered list of 85 model input features
│   ├── model_thresholds.json                # Optimal F1 decision thresholds for all 7 models
│   └── Drive For All Pretrained Models.txt  # Google Drive link for full model archive
│
├── deployment/                              # Production serving layer
│   ├── Dockerfile                           # python:3.10-slim container exposing port 8080
│   ├── app/
│   │   ├── main.py                          # FastAPI REST API (/health, /predict, /predict_batch)
│   │   ├── model_utils.py                   # Inference feature engineering & prediction helper
│   │   ├── app.py                           # Gradio interactive web UI
│   │   └── requirements.txt                 # Minimal API runtime dependencies
│   └── artifacts/                           # Packaged inference artifacts copied into Docker image
│       ├── BEST_CatBoost_Optimized.pkl
│       ├── scaler.pkl
│       ├── feature_names.json
│       └── model_thresholds.json
│
├── visualizations/                          # Evaluation screenshots & diagnostic plots
│   ├── Screenshot 2025-11-27 012423.png     # Confusion matrices (Top 3 models)
│   ├── Screenshot 2025-11-27 012433.png     # Confusion matrices (Next 3 models)
│   ├── Screenshot 2025-11-27 012443.png     # ROC curves comparison
│   ├── Screenshot 2025-11-27 012453.png     # Precision-Recall curves comparison
│   ├── Screenshot 2025-11-27 012509.png     # Precision & Recall bar comparisons
│   ├── Screenshot 2025-11-27 012518.png     # F1-Score & ROC-AUC bar comparisons
│   ├── Screenshot 2025-11-27 012527.png     # Top 20 CatBoost feature importances
│   └── Screenshot 2025-11-27 012536.png     # Probability distributions & outcome breakdown
│
├── reports/                                 # Reserved folder for project reports
└── README.md
```

---

## 📊 Dataset and Data Processing

### Dataset Overview (Verified from `notebooks/notebook.ipynb`)

- **Total Records**: `500,000` rows × `22` columns
- **Target Variable**: `Failure_Within_7_Days` (boolean / binary classification)
  - `Remaining_Useful_Life_days` and `Machine_ID` are dropped before modeling to prevent data leakage.
- **Test Split**: `75,000` records (`70,547` No Failure / `4,453` Failure → **5.94%** positive rate, **~15.84:1** imbalance ratio).
- **Machine Types**: **33** distinct equipment classes (`3D_Printer`, `AGV`, `Automated_Screwdriver`, `Boiler`, `CMM`, `CNC_Lathe`, `CNC_Mill`, `Carton_Former`, `Compressor`, `Conveyor_Belt`, `Crane`, `Dryer`, `Forklift_Electric`, `Furnace`, `Grinder`, `Heat_Exchanger`, `Hydraulic_Press`, `Industrial_Chiller`, `Injection_Molder`, `Labeler`, `Laser_Cutter`, `Mixer`, `Palletizer`, `Pick_and_Place`, `Press_Brake`, `Pump`, `Robot_Arm`, `Shrink_Wrapper`, `Shuttle_System`, `Vacuum_Packer`, `Valve_Controller`, `Vision_System`, `XRay_Inspector`).

### Missing Values & Exploratory Findings

Four machine-specific sensor columns are naturally sparse (populated only for applicable equipment types):

| Feature | Non-Null Count | Missing Count | Handling |
| :--- | :---: | :---: | :--- |
| `Laser_Intensity` | 15,156 | 484,844 | Median-imputed in `src/data_preparing.py`; dropped in EDA outlier analysis |
| `Hydraulic_Pressure_bar` | 30,340 | 469,660 | Median-imputed in `src/data_preparing.py`; dropped in EDA outlier analysis |
| `Heat_Index` | 45,214 | 454,786 | Median-imputed in `src/data_preparing.py`; dropped in EDA outlier analysis |
| `Coolant_Flow_L_min` | 45,624 | 454,376 | Median-imputed in `src/data_preparing.py`; dropped in EDA outlier analysis |

In the EDA notebook (`notebooks/notebook.ipynb`), IQR-based outlier filtering on core continuous sensors reduced the dataset from `500,000` to `484,359` rows (e.g., `Vibration_mms` alone contained `3,449` IQR outliers).

### Feature Engineering (`85` Final Features)

Implemented in `engineer_features_advanced()` (`src/data_preparing.py` and mirrored in `deployment/app/model_utils.py`):

| Feature Group | Engineered Features |
| :--- | :--- |
| **Raw Telemetry & History (18)** | `Installation_Year`, `Operational_Hours`, `Temperature_C`, `Vibration_mms`, `Sound_dB`, `Oil_Level_pct`, `Coolant_Level_pct`, `Power_Consumption_kW`, `Last_Maintenance_Days_Ago`, `Maintenance_History_Count`, `Failure_History_Count`, `AI_Supervision`, `Error_Codes_Last_30_Days`, `Laser_Intensity`, `Hydraulic_Pressure_bar`, `Coolant_Flow_L_min`, `Heat_Index`, `AI_Override_Events` |
| **Age & Runtime Transforms (5)** | `Machine_Age`, `Machine_Age_Squared`, `Log_Operational_Hours`, `Sqrt_Operational_Hours`, `Operational_Hours_Squared` |
| **Fluid & Power Ratios (5)** | `Oil_to_Coolant_Ratio`, `Fluid_Level_Product`, `Fluid_Level_Difference`, `Power_per_Hour`, `Cumulative_Power` |
| **Maintenance & Failure Rates (4)** | `Maintenance_Rate`, `Maintenance_Intensity`, `Failure_Rate`, `Failure_Frequency` |
| **Multi-Sensor Interactions (3)** | `Stress_Index` (weighted sum: `0.40·Temp + 0.35·Vib + 0.25·Sound`), `Sensor_Product`, `Temp_Vibration_Interaction` |
| **Maintenance Urgency (3)** | `Maintenance_Recency`, `Maintenance_Overdue` (`>90` days), `Critical_Maintenance_Window` (`61–90` days) |
| **Error & AI Override Flags (5)** | `Has_Errors`, `High_Error_Rate`, `Error_Density`, `Has_AI_Override`, `High_AI_Override` |
| **Percentile Threshold Flags (7)** | `High_Temperature_Flag` (>p75), `Critical_Temperature_Flag` (>p90), `Temp_Deviation`, `High_Vibration_Flag` (>p75), `Critical_Vibration_Flag` (>p90), `Low_Oil_Flag` (<p25), `Critical_Oil_Flag` (<p10) |
| **Composite Risk (2)** | `Risk_Score` (sum of 5 binary risk flags), `High_Risk` (`Risk_Score >= 3`) |
| **Equipment Encoding (33)** | One-hot encoded `Machine_*` columns across all 33 industrial machine types |

> **Scaling**: All 85 features are standardized using `StandardScaler` fit strictly on the training set and persisted as `scaler.pkl`.

---

## 🤖 Machine Learning and AI Models

The training module (`src/data_training.py`) addresses class imbalance by oversampling the training split with **`BorderlineSMOTE`** (after benchmarking `SMOTE`, `BorderlineSMOTE`, `ADASYN`, and `SMOTETomek`), then trains **7 models**:

| Model | Key Configuration / Strategy |
| :--- | :--- |
| **CatBoost_Optimized** | Hyperparameter-tuned with Optuna (`iterations`, `depth`, `learning_rate`, `l2_leaf_reg`, `random_strength`, `bagging_temperature`), `auto_class_weights='Balanced'` |
| **CatBoost_Calibrated** | `CalibratedClassifierCV` wrapping tuned CatBoost with isotonic calibration (`cv=3`) |
| **XGBoost_Optimized** | Hyperparameter-tuned with Optuna (`n_estimators`, `max_depth`, `learning_rate`, `subsample`, `colsample_bytree`, `min_child_weight`, `gamma`, `scale_pos_weight`) |
| **LightGBM_Optimized** | `n_estimators=400`, `max_depth=12`, `learning_rate=0.03`, `num_leaves=50`, `class_weight={0: 1, 1: 15}` |
| **RandomForest_Optimized** | `n_estimators=300`, `max_depth=25`, `min_samples_split=5`, `min_samples_leaf=2`, `class_weight={0: 1, 1: 12}` |
| **Stacking_Ensemble** | `StackingClassifier` over `[xgb, cat, lgbm, rf]` with `LogisticRegression(class_weight={0: 1, 1: 10})` meta-learner (`cv=3`) |
| **Voting_Ensemble** | Soft `VotingClassifier` over `[xgb, cat, lgbm, rf]` with weights `[2, 2, 1.5, 1]` |

*All 7 pretrained models are backed up on [Google Drive](https://drive.google.com/drive/folders/1LDGlY4Bqhcyc7g-rCtGBw5am0zp7hE6T?usp=drive_link).*

---

## 📈 Performance and Results

All evaluation metrics below are verified directly against the **75,000-sample** test set evaluation plots in [`visualizations/`](visualizations/) and thresholds in [`models/model_thresholds.json`](models/model_thresholds.json).

### Model Comparison (Failure Class)

| Rank | Model | Saved Threshold | F1-Score | Precision | Recall | ROC-AUC | Accuracy | TP | FP | TN | FN |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 🥇 | **CatBoost_Optimized** | `0.51` | **0.709** | **0.648** | 0.783 | **0.982** | **96.18%** | 3,485 | 1,897 | 68,650 | 968 |
| 🥈 | CatBoost_Calibrated | `0.37` | 0.703 | 0.615 | **0.819** | 0.982 | 95.89% | 3,649 | 2,280 | 68,267 | 804 |
| 🥉 | Voting_Ensemble | `0.65` | 0.702 | 0.623 | 0.804 | 0.982 | 95.95% | 3,581 | 2,165 | 68,382 | 872 |
| 4 | LightGBM_Optimized | `0.89` | 0.702 | 0.621 | 0.806 | 0.982 | 95.93% | 3,589 | 2,187 | 68,360 | 864 |
| 5 | Stacking_Ensemble | `0.84` | 0.694 | 0.617 | 0.792 | 0.959 | 95.84% | 3,528 | 2,193 | 68,354 | 925 |
| 6 | XGBoost_Optimized | `0.48` | 0.690 | 0.632 | 0.759 | 0.981 | 95.94% | 3,381 | 1,971 | 68,576 | 1,072 |
| 7 | RandomForest_Optimized | `0.81` | — | — | **0.819** | 0.977 | — | — | — | — | — |

> *Why CatBoost_Optimized wins*: It achieves the highest **F1-score (0.709)**, highest **Precision (0.648)**, highest **Accuracy (96.18%)**, and tied-highest **ROC-AUC (0.982)** while remaining a lightweight, fast single model (~4.4 MB) suitable for low-latency serving. For safety-critical plants willing to tolerate ~383 extra false alarms in exchange for catching 164 more failures, **CatBoost_Calibrated** boosts recall to **81.9%**.

### Best Model Confusion Matrix (`CatBoost_Optimized`, n = 75,000)

| | Predicted: No Failure | Predicted: Failure | Total |
| :--- | :---: | :---: | :---: |
| **Actual: No Failure** | **68,650** (TN) | 1,897 (FP — 2.69% FPR) | 70,547 |
| **Actual: Failure** | 968 (FN — 21.74% FNR) | **3,485** (TP — 78.26% Recall) | 4,453 |
| **Total** | 69,618 | 5,382 | 75,000 |

### Top 10 Most Important Features (`CatBoost_Optimized` Native Importance)

1. `Failure_History_Count`
2. `Maintenance_History_Count`
3. `Error_Codes_Last_30_Days`
4. `High_Error_Rate`
5. `Operational_Hours_Squared`
6. `Operational_Hours`
7. `Failure_Rate`
8. `Error_Density`
9. `Sqrt_Operational_Hours`
10. `Log_Operational_Hours`

*(Full Top 20 includes `Maintenance_Rate`, `Low_Oil_Flag`, `AI_Supervision`, `Machine_Age_Squared`, `Maintenance_Overdue`, `Machine_Age`, `AI_Override_Events`, `High_Vibration_Flag`, `Installation_Year`, and `High_Temperature_Flag`.)*

---

## 🖼️ Visual Analysis

### Confusion Matrices (Top 6 Models)
![Confusion Matrices - Top 3 Models](visualizations/Screenshot%202025-11-27%20012423.png)
![Confusion Matrices - Next 3 Models](visualizations/Screenshot%202025-11-27%20012433.png)

### ROC & Precision-Recall Curves
| ROC Curves | Precision-Recall Curves |
| :---: | :---: |
| ![ROC Curves](visualizations/Screenshot%202025-11-27%20012443.png) | ![Precision-Recall Curves](visualizations/Screenshot%202025-11-27%20012453.png) |

### Metric Comparisons
![Precision and Recall Comparison](visualizations/Screenshot%202025-11-27%20012509.png)
![F1-Score and ROC-AUC Comparison](visualizations/Screenshot%202025-11-27%20012518.png)

### Feature Importance & Probability Distribution (`CatBoost_Optimized`)
| Top 20 Feature Importance | Probability Distribution by Label & Outcome |
| :---: | :---: |
| ![Top 20 Feature Importance](visualizations/Screenshot%202025-11-27%20012527.png) | ![Probability Distribution](visualizations/Screenshot%202025-11-27%20012536.png) |

---

## ⚙️ Installation and Setup

### Prerequisites

- **Python 3.10+**
- **Git**
- **Docker** (optional, for containerized API deployment)
- **7-Zip / WinRAR / `unrar`** (only needed if extracting `data/*.rar` archives to re-run training)

### 1. Clone the Repository

```bash
git clone https://github.com/DevcodeSulaiman/AI-powered-predictive-maintenance.git
cd AI-powered-predictive-maintenance
```

### 2. Create a Virtual Environment & Install Dependencies

```bash
python -m venv .venv

# Windows (PowerShell)
.venv\Scripts\Activate.ps1

# Linux / macOS
source .venv/bin/activate

# Install API / inference dependencies
pip install -r deployment/app/requirements.txt
```

To run the **full training pipeline** or **Gradio UI**, install the additional ML/UI packages:

```bash
pip install xgboost lightgbm imbalanced-learn optuna matplotlib seaborn scipy gradio
```

### 3. Extract the Dataset (For Training Only)

Extract `data/train.rar`, `data/val.rar`, and `data/test_with_target.rar` into a directory (e.g., `./extracted_data/`) so it contains:
- `train.csv`
- `val.csv`
- `test_with_target.csv`

### 4. Run the Training Pipeline

```bash
python src/main_pipeline.py \
  --mode train \
  --data_path ./extracted_data \
  --save_path ./output_models \
  --trials 20
```

Run batch inference on a new CSV using a trained output directory:

```bash
python src/main_pipeline.py \
  --mode inference \
  --model_dir ./output_models \
  --input_data ./new_machines.csv \
  --output ./predictions.csv
```

> **Note on Artifact Filenames**: `src/data_training.py`, `src/data_evaluation.py`, and `src/loading_model.py` read/write `best_model_*.pkl`, `scaler_optimized.pkl`, `model_threshold.json`, and `feature_info.json`. The pre-packaged deployment artifacts inside `models/` and `deployment/artifacts/` use the simplified names `BEST_CatBoost_Optimized.pkl`, `scaler.pkl`, `model_thresholds.json`, and `feature_names.json` (used directly by `deployment/app/model_utils.py` and `deployment/app/app.py`).

---

## 🚀 API Usage and Deployment

### Option A: Run FastAPI Locally

```bash
cd deployment
uvicorn app.main:app --host 0.0.0.0 --port 8080 --reload
```

*(Or from inside `deployment/` with `artifacts/` accessible at `./artifacts/`—note `model_utils.py` loads from relative path `artifacts/...`, which matches the Docker container's `/app/artifacts` layout.)*

### Option B: Run with Docker (Recommended)

```bash
# Build from the deployment directory
docker build -t predictive-maintenance-api ./deployment

# Run the container
docker run -d -p 8080:8080 --name pm-api predictive-maintenance-api
```

Interactive OpenAPI docs are available at `http://localhost:8080/docs`.

### Option C: Launch the Gradio Web UI

```bash
cd deployment/app
# Ensure artifacts are in the working directory or adjust paths in app.py
python app.py
```

### API Endpoints

#### `GET /health`
```bash
curl http://localhost:8080/health
```
```json
{"status": "ok"}
```

#### `POST /predict` (Single Machine)
```bash
curl -X POST http://localhost:8080/predict \
  -H "Content-Type: application/json" \
  -d '{
    "data": {
      "Machine_Type": "CNC_Lathe",
      "Installation_Year": 2018,
      "Operational_Hours": 18500,
      "Temperature_C": 84.5,
      "Vibration_mms": 14.2,
      "Sound_dB": 86.0,
      "Oil_Level_pct": 22.0,
      "Coolant_Level_pct": 35.0,
      "Power_Consumption_kW": 115.0,
      "Last_Maintenance_Days_Ago": 120,
      "Maintenance_History_Count": 14,
      "Failure_History_Count": 4,
      "AI_Supervision": 1,
      "Error_Codes_Last_30_Days": 7,
      "AI_Override_Events": 2
    }
  }'
```
Response:
```json
{
  "predictions": [1],
  "probabilities": [0.8123],
  "threshold_used": 0.5099999999999998
}
```

#### `POST /predict_batch` (Multiple Machines)
Send a JSON body with `"items": [ { ... }, { ... } ]` using the same feature keys per machine record.

---

## 🧪 Testing and Verification

A standalone smoke-test suite (`src/loading_test.py`) verifies model loading, single prediction, batch prediction, and raw-to-engineered feature alignment:

```bash
python src/loading_test.py ./output_models ./extracted_data/test_with_target.csv
```

> Expects the artifact naming produced by `src/main_pipeline.py --mode train` (`best_model_*.pkl`, `scaler_optimized.pkl`, `model_threshold.json`, `feature_info.json`).

---

## 🧭 Limitations & Roadmap

Being transparent about current engineering trade-offs helps guide production hardening:

- **Single-Sample Feature Statistics**: In `deployment/app/model_utils.py`, percentile/mean/max flags (`Stress_Index`, `High_Temperature_Flag`, `Temp_Deviation`, `High_Error_Rate`) are computed over the incoming payload dataframe rather than persisted training-set statistics. For single-row `/predict` calls, this causes relative quantiles to collapse to constant values—persisting training quantiles/medians/maxima is the top priority improvement.
- **Artifact Naming Consistency**: Unifying filenames between `src/loading_model.py` and `deployment/artifacts/` will eliminate manual mapping.
- **Gradio UI Feature Parity**: `deployment/app/app.py` uses fixed threshold cutoffs (`>70°C`, `>10 mm/s`, `>180 days`) and excludes `Machine_Type` and the 4 sparse sensors; aligning it with `model_utils.py` will improve parity with training.

### Planned Enhancements

- [ ] Persist training-set quantiles, medians, and sensor maxima for leak-free single-row inference
- [ ] Add automated `pytest` unit/integration tests and GitHub Actions CI/CD
- [ ] Add `docker-compose.yml` and pinned versions in `requirements.txt`
- [ ] Integrate **SHAP** explainability into the API response and Gradio UI
- [ ] Add real-time IoT ingestion (MQTT / OPC-UA) and alerting webhooks
- [ ] Track experiments and model versions with **MLflow**

---

## 🤝 Contributing

Contributions are welcome!

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/your-feature`
3. Commit your changes: `git commit -m "Add your feature"`
4. Push to the branch: `git push origin feature/your-feature`
5. Open a Pull Request with a clear summary of changes and verification steps

Please follow PEP 8, include docstrings and type hints, and avoid committing large raw datasets or credentials.

---

## 👤 Author & Acknowledgements

**Md Sulaiman Qamar** *(DEPI Project – Team 2)*

- 📧 Email: [sulaiman.qamar511@gmail.com](mailto:sulaiman.qamar511@gmail.com)
- 🐙 GitHub: [@DevcodeSulaiman](https://github.com/DevcodeSulaiman)
- 🌐 Portfolio: [sulaiman.vercel.app](https://sulaiman.vercel.app/)

---

<div align="center">

*If you found this project useful for industrial ML or predictive maintenance research, consider giving it a ⭐ on GitHub!*

</div>
