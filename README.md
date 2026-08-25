# Telecom Customer Churn Prediction — End-to-End Machine Learning Pipeline

An end-to-end Machine Learning pipeline for predicting telecom customer churn using the IBM Telco Customer Churn dataset. The project covers data understanding, cleaning, EDA, feature engineering, feature selection, preprocessing, model comparison, evaluation, hyperparameter tuning, threshold optimization, final model training, and a reusable prediction pipeline.

## Project Overview

Customer churn prediction is a binary classification problem where the objective is to identify customers who are likely to discontinue their telecom service.

This project implements a complete Machine Learning workflow that takes customer information as input and produces a final churn prediction:

```text
0 → No Churn
1 → Churn
```

Developed as part of the **CyberSNova Machine Learning Internship — Advanced Level, Option 1: End-to-End Machine Learning Pipeline**.

## Objectives

- Understand and analyze the telecom customer dataset.
- Clean and prepare the raw customer data.
- Perform Exploratory Data Analysis (EDA).
- Engineer meaningful features.
- Select relevant features for model development.
- Build and compare multiple classification models.
- Evaluate models using multiple performance metrics.
- Perform hyperparameter tuning using GridSearchCV and RandomizedSearchCV.
- Optimize the classification probability threshold.
- Select and train the final model.
- Build a reusable Machine Learning prediction pipeline.
- Serialize the trained pipeline for independent reuse.
- Test the serialized pipeline using a separate prediction script.

# End-to-End ML Workflow

```text
┌──────────────────────────────────────┐
│     Phase 1: Business Understanding  │
└───────────────────┬──────────────────┘
                    ↓
┌──────────────────────────────────────┐
│        Phase 2: Data Collection      │
└───────────────────┬──────────────────┘
                    ↓
┌──────────────────────────────────────┐
│        Phase 3: Data Understanding   │
└───────────────────┬──────────────────┘
                    ↓
┌──────────────────────────────────────┐
│          Phase 4: Data Cleaning      │
└───────────────────┬──────────────────┘
                    ↓
┌──────────────────────────────────────┐
│        Phase 5: Exploratory Data     │
│              Analysis (EDA)          │
└───────────────────┬──────────────────┘
                    ↓
┌──────────────────────────────────────┐
│       Phase 6: Feature Engineering   │
└───────────────────┬──────────────────┘
                    ↓
┌──────────────────────────────────────┐
│        Phase 7: Feature Selection    │
└───────────────────┬──────────────────┘
                    ↓
┌──────────────────────────────────────┐
│       Phase 8: Data Preprocessing    │
└───────────────────┬──────────────────┘
                    ↓
┌──────────────────────────────────────┐
│         Phase 9: Model Building      │
└───────────────────┬──────────────────┘
                    ↓
┌──────────────────────────────────────┐
│        Phase 10: Model Evaluation    │
└───────────────────┬──────────────────┘
                    ↓
┌──────────────────────────────────────┐
│     Phase 11: Hyperparameter Tuning  │
│          & Threshold Optimization    │
└───────────────────┬──────────────────┘
                    ↓
┌──────────────────────────────────────┐
│       Phase 12: Final Model Training │
└───────────────────┬──────────────────┘
                    ↓
┌──────────────────────────────────────┐
│       Phase 13: Prediction Pipeline  │
└───────────────────┬──────────────────┘
                    ↓
┌──────────────────────────────────────┐
│  Phase 14: Deployment / Application  │
│             Integration              │
└──────────────────────────────────────┘
```

# Dataset

The project uses the **IBM Telco Customer Churn Dataset**.

The dataset contains information related to:

- Customer demographics
- Customer account information
- Contract details
- Telecom services
- Billing information
- Customer churn status

### Dataset Characteristics

| Property | Value |
|---|---|
| Records | 7,043 customers |
| Features | 33 |
| Problem Type | Binary Classification |
| Target Variable | `Churn Label` |

### Target Variable

```text
No  → 0 → Customer did not churn
Yes → 1 → Customer churned
```

# Machine Learning Workflow

## 1. Business Understanding

The project was framed as a customer churn prediction problem. The objective is to predict whether a telecom customer is likely to discontinue their service based on demographic, service, account, contract, and billing information.

## 2. Data Collection

The publicly available IBM Telco Customer Churn dataset was selected as the primary dataset for the project. The raw dataset acts as the starting point of the Machine Learning workflow.

## 3. Data Understanding

The dataset was analyzed to understand its structure and characteristics, including dataset dimensions, feature data types, numerical and categorical variables, missing values, unique values, target distribution, and feature characteristics.

## 4. Data Cleaning

The data cleaning stage addressed data-quality issues identified during the data-understanding phase. Major operations included handling inconsistent data types, converting numerical fields where required, handling missing or inconsistent values, removing unnecessary information, and preparing the dataset for further analysis.

## 5. Exploratory Data Analysis

Exploratory Data Analysis was performed to understand the relationship between customer characteristics and churn. The analysis included churn distribution, numerical and categorical feature analysis, contract-related churn patterns, service-related churn patterns, billing-related patterns, and customer tenure analysis.

## 6. Feature Engineering

A new feature named `Additional Services Count` was created from the customer's subscribed additional services. This feature represents the number of additional services subscribed to by a customer.

## 7. Feature Selection

Relevant features were selected for model development. The final model uses **20 selected features** consisting of the required numerical and categorical variables. Irrelevant identifiers and unsuitable variables were excluded.

## 8. Data Preprocessing

The preprocessing workflow prepares selected features for Machine Learning. It handles numerical features, categorical features, categorical encoding, and feature transformation. A `ColumnTransformer` is used to maintain a consistent preprocessing workflow, which is integrated into the final prediction pipeline.

# 9. Model Building

A total of **10 classification models** were initially developed and evaluated.

### Linear Model
- Logistic Regression

### Tree-Based Models
- Decision Tree
- Random Forest
- Extra Trees

### Boosting Models
- AdaBoost
- Gradient Boosting
- HistGradientBoosting
- LightGBM
- CatBoost
- XGBoost

## 10. Model Evaluation

All 10 models were evaluated using:

- Accuracy
- Precision
- Recall
- F1-Score
- Specificity
- ROC-AUC
- PR-AUC

The following **5 models** were shortlisted for further optimization:

1. Logistic Regression
2. Gradient Boosting
3. LightGBM
4. CatBoost
5. XGBoost

## 11. Hyperparameter Tuning & Threshold Optimization

The five shortlisted models were further optimized.

```text
5 Shortlisted Models
        ↓
Select Applicable Hyperparameters
        ↓
GridSearchCV / RandomizedSearchCV
        ↓
Optimized Model Configurations
        ↓
Select 3 Best Models
        ↓
Probability Threshold Optimization
        ↓
Precision–Recall Analysis
        ↓
Select Model-Specific Threshold
        ↓
Final Model Selection
```

Both `GridSearchCV` and `RandomizedSearchCV` were used for hyperparameter optimization. After tuning, the **3 best-performing models** were selected for threshold optimization.

Since identifying actual churners is an important objective, the default probability threshold of `0.50` was analyzed and optimized. The final model was selected based on the overall performance of the optimized models and the project's emphasis on identifying churners.

# 12. Final Model Training

After model comparison, hyperparameter tuning, and threshold optimization, **XGBoost** was selected as the final model.

| Parameter | Value |
|---|---|
| Final Model | XGBoost |
| Classification Threshold | 0.25 |

The final model was evaluated once on an **untouched 10% holdout dataset**.

# Final Model Performance

| Metric | Score |
|---|---:|
| Accuracy | 73.01% |
| Precision | 49.51% |
| Recall | 80.75% |
| F1-Score | 61.38% |
| Specificity | 70.21% |
| ROC-AUC | 83.47% |
| PR-AUC | 62.85% |

The optimized threshold of **0.25** was used for the final binary classification logic.

# 13. Prediction Pipeline

The final Machine Learning workflow was converted into a reusable prediction pipeline.

```text
Raw Customer DataFrame
          ↓
Feature Engineering
          ↓
Feature Selection
          ↓
Data Preprocessing
          ↓
XGBoost Model
          ↓
Churn Probability
          ↓
Threshold = 0.25
          ↓
Final Churn Prediction
          ↓
0 = No Churn     1 = Churn
```

The pipeline contains custom components for feature engineering, feature selection, and threshold-based classification. The complete workflow is serialized so it can be reused without retraining.

# 14. Deployment / Application Integration

The final prediction pipeline can be loaded independently from the original training notebook.

```text
Serialized Prediction Pipeline
            ↓
       Load Pipeline
            ↓
    Provide Customer Data
            ↓
     Pipeline Processing
            ↓
      XGBoost Prediction
            ↓
    Threshold = 0.25
            ↓
   Final Churn Prediction
```

The prediction workflow was tested from a separate Python file to demonstrate that the trained pipeline can be reused independently of the original development environment.

# Project Structure

END-TO-END MACHINE LEARNING PIPELINE/
│
├── Artifacts/
│   │
│   ├── Custom_class/
│   │   ├── __init__.py
│   │   └── pipeline_components.py
│   │
│   ├── Final_Pipeline/
│   │   └── Final_pipeline.pkl
│   │
│   ├── Model/
│   │   └── final_xgboost_model.pkl
│   │
│   ├── additional_services_transformer.pkl
│   ├── feature_selector.pkl
│   ├── preprocessor_unscaled.pkl
│   └──  threshold_model.pkl
│   
│── catboost_info/
│
├── dataset/
│   └── Telco_customer_churn.xlsx
│
├── END - TO - END MACHINE LEARNING PIPELINE.ipynb
│
├── Prediction.ipynb
│
├── requirements.txt
│
└── README.md

# Flow of Execution

```text
1. Load Dataset
        ↓
2. Data Understanding
        ↓
3. Data Cleaning
        ↓
4. Exploratory Data Analysis
        ↓
5. Feature Engineering
        ↓
6. Feature Selection
        ↓
7. Data Preprocessing
        ↓
8. Train 10 Baseline Models
        ↓
9. Evaluate All Models
        ↓
10. Shortlist 5 Models
        ↓
11. Hyperparameter Tuning
        ↓
12. Select 3 Best Models
        ↓
13. Threshold Optimization
        ↓
14. Select Final XGBoost Model
        ↓
15. Train Final Model
        ↓
16. Create Prediction Pipeline
        ↓
17. Serialize Pipeline
        ↓
18. Load Pipeline from Prediction Script
        ↓
19. Generate Churn Prediction
```

# Running the Project

## 1. Clone the Repository

```bash
git clone <repository-url>
cd <repository-folder>
```

## 2. Install Dependencies

```bash
pip install -r requirements.txt
```

## 3. Run the Training Workflow

Open and execute the main Jupyter Notebook sequentially:

```text
notebooks/end_to_end_churn_prediction.ipynb
```

Run the workflow from data loading through final pipeline creation.

## 4. Run the Prediction Script

After the serialized prediction pipeline has been generated:

```bash
python prediction/prediction.py
```

The prediction script loads the trained pipeline and generates the final churn prediction.

# Technologies Used

- **Python**
- **Pandas**
- **NumPy**
- **Scikit-learn**
- **XGBoost**
- **LightGBM**
- **CatBoost**
- **Matplotlib**
- **Seaborn**
- **GridSearchCV**
- **RandomizedSearchCV**
- **Joblib / Pickle**
- **Jupyter Notebook**

# Key Features

- Complete end-to-end Machine Learning workflow
- 10-model baseline comparison
- 5-model shortlisting
- Hyperparameter optimization
- GridSearchCV and RandomizedSearchCV
- 3-model threshold optimization
- Precision–Recall analysis
- XGBoost final model
- Optimized classification threshold of `0.25`
- 20 final model features
- Custom feature engineering
- Reusable prediction pipeline
- Serialized pipeline artifact
- Independent prediction script

# Final Results Summary

| Metric | Result |
|---|---:|
| Final Model | XGBoost |
| Threshold | 0.25 |
| Accuracy | 73.01% |
| Precision | 49.51% |
| Recall | 80.75% |
| F1-Score | 61.38% |
| Specificity | 70.21% |
| ROC-AUC | 83.47% |
| PR-AUC | 62.85% |
| Holdout Set | 10% |

# Future Scope

Possible extensions include:

- REST API integration
- Web-based prediction interface
- Real-time customer data integration
- Model monitoring
- Automated model retraining
- SHAP-based model explainability
- Customer churn risk scoring
- Customer retention recommendation system

# Project Information

| Property | Details |
|---|---|
| Project | Telecom Customer Churn Prediction |
| Program | CyberSNova Machine Learning Internship |
| Level | Advanced Level |
| Option | Option 1 — End-to-End Machine Learning Pipeline |
| Problem Type | Binary Classification |
| Dataset | IBM Telco Customer Churn |
| Final Model | XGBoost |
| Final Threshold | 0.25 |

## Note

This repository contains the implementation and supporting files for the Machine Learning project.

Please ensure that dataset redistribution, model artifacts, and repository contents comply with the applicable dataset license and CyberSNova internship submission guidelines.
