# Customer Churn Prediction & Retention Intelligence System

An end-to-end machine learning project that predicts customer churn using the IBM Telco Customer Churn dataset. It combines exploratory data analysis, preprocessing, feature engineering, class-imbalance experiments, model comparison, hyperparameter tuning, threshold optimization, model explainability, and an interactive Streamlit application.

The application supports both single-customer predictions and batch predictions from a CSV file, with SHAP-based explanations for individual predictions.

## Project Highlights

- Analyzed the IBM Telco Customer Churn dataset containing **7,043 customer records**.
- Performed data cleaning, exploratory analysis, and data profiling.
- Built preprocessing pipelines using `ColumnTransformer`, imputers, `StandardScaler`, and `OneHotEncoder`.
- Engineered customer-level features, including:
  - `AverageCharges`
  - `ServicesCount`
  - `TenureGroup`
  - `IsMonthToMonth`
- Compared Logistic Regression, Random Forest, Decision Tree, Gradient Boosting, and XGBoost.
- Experimented with class-imbalance techniques, including class weighting, random oversampling, and SMOTE.
- Tuned model hyperparameters and selected the final Gradient Boosting + SMOTE pipeline.
- Selected the classification threshold using out-of-fold training predictions rather than tuning against the final test set.
- Integrated SHAP explanations into the Streamlit application.
- Implemented single-customer and batch CSV prediction workflows.

## Final Model

**Selected model:** Gradient Boosting with SMOTE  
**Decision threshold:** `0.47`  
**High-risk band:** predicted churn probability of `0.60` or higher

Final holdout test-set metrics at the selected threshold:

| Metric | Score |
|---|---:|
| Accuracy | 77.29% |
| Precision | 55.82% |
| Recall | 69.25% |
| F1-score | 61.81% |
| ROC-AUC | 84.15% |
| PR-AUC | 64.80% |

The threshold of `0.47` was selected using out-of-fold predictions on the training data. The final test set was kept separate for evaluation. Compared with the default `0.50` threshold, `0.47` improves recall and F1-score while accepting a small reduction in precision and accuracy.

These results represent performance on this dataset's holdout split; they do not guarantee performance on future customer populations.

## Streamlit Application

The app provides three main workflows:

1. **Project Overview** — summarizes the project, model, risk bands, and evaluation metrics.
2. **Customer Prediction** — accepts one customer's details, estimates churn probability, assigns a risk category, provides retention suggestions, and displays a SHAP waterfall explanation.
3. **Batch CSV Prediction** — validates an uploaded customer CSV, predicts churn probabilities for all rows, summarizes risk categories, and allows the results to be downloaded.

### Risk Categories

| Category | Probability |
|---|---|
| Low Risk | Below 0.47 |
| Medium Risk | 0.47 to below 0.60 |
| High Risk | 0.60 or above |

The churn classification decision uses the `0.47` threshold. The risk categories are presentation bands for interpreting the predicted probability.

## Repository Structure

```text
customer_churn/
├── data/
│   └── churn.csv
├── notebooks/
│   ├── 01_eda.ipynb
│   └── 02_data_profiling.ipynb
│   ├── 03_preprocessing.ipynb
│   ├── 04_feature_engineering.ipynb
│   ├── 05_class_imbalance.ipynb
│   ├── 06_model_comparison.ipynb
│   ├── 07_hyperparameter_tuning.ipynb
│   ├── 08_threshold_optimization.ipynb
│   └── 09_stacking.ipynb

├── models/
│   ├── gradient_boosting_tuned.joblib
│   ├── logistic_regression_tuned.joblib
│   ├── random_forest_tuned.joblib
│   └── xgboost_tuned.joblib
├── reports/
│   ├── churn_report.html

├── .streamlit/
│   └── config.toml
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```


## Dataset

This project uses the IBM Telco Customer Churn dataset. Place the source CSV at:

```text
data/churn.csv
```

The dataset is not included in this repository by default. Obtain it from its original distribution/source and make sure you comply with its terms before sharing it. The application itself loads the saved model and does not need the training CSV to make predictions.

## Setup and Run

### 1. Clone the repository

```bash
git clone <https://github.com/RagaManaswi/customer-churn-prediction.git>
cd customer_churn
```

### 2. Create and activate a virtual environment

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Run the application

```bash
python -m streamlit run app.py
```

The app expects the selected model at:

```text
models/gradient_boosting_tuned.joblib
```

Keep the model artifact and the Python package versions compatible with the environment used to train and serialize it. Scikit-learn model files are not guaranteed to be portable across arbitrary library versions.

## Reproducibility Notes

- The project uses stratified splitting and cross-validation for model development.
- Preprocessing is encapsulated in model pipelines to reduce train/test leakage.
- Resampling is performed inside the training pipeline; it is not applied to validation or test data.
- The classification threshold is selected using training-set out-of-fold predictions.
- The final test set is reserved for the reported holdout evaluation.
- SHAP explanations describe how the fitted model attributes a prediction; they do not establish causation.

## Limitations

- The model is trained on a historical, single-source telco dataset and may not generalize to other companies, regions, or time periods without validation.
- Precision and recall depend on the chosen threshold and the relative costs of false positives and false negatives.
- Retention suggestions are rule-based prompts informed by observed patterns, not guaranteed interventions or estimates of causal business impact.
- Customer churn predictions should support, not replace, business judgment.

## Future Improvements

- Add monitoring for prediction drift and changes in customer behavior.
- Validate the model on newer or external customer data.
- Evaluate retention strategies using controlled experiments and business outcome measures.
- Add automated tests for data validation, feature engineering, and prediction consistency.

## Author

Gullipalli Raga Manaswi
