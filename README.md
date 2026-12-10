# ChurnGuard: Telecom Customer Churn Prediction & Retention Advisor

Predicts which telecom customers are likely to leave, explains why, and recommends a retention action.

[![Live app](https://img.shields.io/badge/Live%20app-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://hschurnguard2.streamlit.app/)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-F7931E?logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-3.4-2E8B57)
![SHAP](https://img.shields.io/badge/Explainability-SHAP-8A2BE2)

**Live demo:** https://hschurnguard2.streamlit.app/

![ChurnGuard app: prediction for a high-risk customer](screenshots/app2_high_risk_result.png)

---

## Contents
- [The problem](#the-problem)
- [Results at a glance](#results-at-a-glance)
- [Dataset](#dataset)
- [How it works](#how-it-works)
- [Model comparison](#model-comparison)
- [Explainability](#explainability)
- [Business impact](#business-impact)
- [The web application](#the-web-application)
- [Run it yourself](#run-it-yourself)
- [Project structure](#project-structure)
- [Limitations and future work](#limitations-and-future-work)
- [References](#references)

## The problem

In a saturated telecom market, operators grow mainly by keeping customers rather than winning new ones, and retaining a customer costs far less than acquiring one. In the data used here, customers who left account for **30.5% of monthly revenue** (about $139K per month).

ChurnGuard turns customer account, service and billing data into:
1. a **churn probability** and risk level for each customer,
2. the **main reasons** behind that risk (SHAP), and
3. a **recommended retention action** for the retention team.

## Results at a glance

| Metric (test set, 1,409 unseen customers) | Value |
|---|---|
| Final model | Tuned XGBoost, decision threshold 0.421 |
| ROC-AUC | **0.845** |
| Recall (churners caught) | **0.757**, i.e. 3 of every 4 customers who leave |
| Precision | 0.537 |
| F1-score | 0.628 |
| Accuracy | 0.762 |
| Train–test ROC-AUC gap | 0.014 (no over-fitting) |
| Net benefit vs. contacting every customer | **$49,035 vs $27,524 (1.8×)** |

## Dataset

| | |
|---|---|
| Name | IBM Telco Customer Churn |
| Source | [IBM/telco-customer-churn-on-icp4d](https://github.com/IBM/telco-customer-churn-on-icp4d) (also on [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)) |
| Size | 7,043 customers × 21 columns |
| Target | `Churn` (Yes = left, No = stayed): 26.5% Yes, 73.5% No |
| Features | Demographics (gender, senior citizen, partner, dependents), account (tenure, contract, billing, payment method), services (phone, internet, security, backup, tech support, streaming), charges (monthly, total) |

The classes are imbalanced, so a model that always predicts "No" would already reach 73.5% accuracy. The project therefore focuses on **recall, precision, F1 and ROC-AUC**.

## How it works

![System architecture](figures/architecture.png)

**1. Data cleaning**
- 11 blank `TotalCharges` values belong to brand-new customers (tenure 0), so they are set to 0.
- `customerID` is dropped and the target is encoded as 1/0.

**2. Exploratory data analysis**
- Churn is 43% on month-to-month contracts vs 3% on two-year contracts.
- It is 42% for fiber-optic customers and 45% for electronic-check payers.
- Tenure is negatively correlated with churn (−0.35).

**3. Feature engineering: five new features**
- `NumAddOnServices`: number of add-on services the customer has
- `AvgMonthlySpend`: total charges ÷ tenure
- `TenureGroup`: tenure band (0–12, 13–24, 25–48, 49–72 months)
- `HasFamily`: has a partner or dependents
- `IsAutoPay`: pays automatically

**4. Leakage-safe pipeline**
- Stratified 80/20 train/test split *before* any fitting.
- Median imputation + `StandardScaler` for numeric columns; most-frequent imputation + one-hot encoding for categorical columns (53 features).
- **SMOTE** to balance the classes.
- Everything sits inside one `imblearn` pipeline, so scaling, encoding and oversampling are learned from training folds only.

**5. Modelling**
- 8 models from 7 algorithm families, evaluated with 5-fold stratified cross-validation.

**6. Tuning**
- `RandomizedSearchCV` (30 configurations × 5 folds) on four models.

**7. Selection**
- The final model is chosen by **cross-validated ROC-AUC**, not by the test set.
- The decision threshold (0.421) maximises F1 on out-of-fold training predictions.

## Model comparison

**Baseline (default settings), 5-fold CV ROC-AUC**

| Model | Family | CV ROC-AUC |
|---|---|---|
| Logistic Regression | Linear | 0.844 |
| SVM (RBF) | Kernel | 0.826 |
| Naive Bayes | Probabilistic | 0.825 |
| XGBoost | Ensemble (boosting) | 0.822 |
| Random Forest | Ensemble (bagging) | 0.820 |
| MLP | Neural network | 0.790 |
| KNN | Instance-based | 0.762 |
| Decision Tree | Tree | 0.670 |

With default settings, the tree-based models and the MLP over-fit (train ROC-AUC 0.93–1.00).

**After tuning (test metrics at threshold 0.5)**

| Tuned model | CV AUC | Test AUC | Precision | Recall | F1 | Train–test gap |
|---|---|---|---|---|---|---|
| **XGBoost (selected)** | **0.848** | **0.845** | **0.573** | 0.679 | 0.622 | 0.014 |
| Random Forest | 0.846 | 0.843 | 0.537 | 0.743 | 0.623 | 0.029 |
| MLP | 0.845 | 0.842 | 0.512 | 0.773 | 0.616 | 0.012 |
| Logistic Regression | 0.845 | 0.840 | 0.511 | 0.775 | 0.616 | 0.009 |

**Effect of tuning**
- Tuning removed the over-fitting: XGBoost's train–test gap fell from 0.162 to 0.014, and its test ROC-AUC rose from 0.820 to 0.845.
- XGBoost was selected for the best CV and test ROC-AUC and for exact, fast SHAP explanations.
- The margin over the other tuned models is small, and lowering the threshold to 0.421 raises its recall to 0.757.

## Explainability

<img src="figures/m4_shap_bar.png" alt="Mean SHAP importance" width="420" align="right">

SHAP (TreeExplainer) and permutation importance identify the same main churn drivers:
- month-to-month **contract**
- short **tenure**
- **fiber-optic** internet
- no **online security** / **tech support**
- payment by **electronic check**

In the app, SHAP is computed for every individual prediction. Only the factors that push *that* customer towards churn trigger retention recommendations.

<br clear="right">

## Business impact

Simulation on the test set, assuming a $50 offer per contacted customer, a 30% success rate and 12 months of retained revenue:

| Strategy | Net benefit |
|---|---|
| **ChurnGuard (contact flagged customers)** | **$49,035** |
| Contact every customer | $27,524 |
| Contact customers at random | $7,297 |

ChurnGuard contacts only 37% of customers but reaches 76% of those who would leave. The assumptions are parameters that a company can replace with its own costs.

## The web application

Built with **Streamlit**. The saved pipeline is loaded directly, so preprocessing in the app is identical to training.

| Tab | What it does |
|---|---|
| **Single customer** | Enter a customer's details → churn probability, risk level, revenue at risk, SHAP explanation and recommended actions. Includes high-risk and loyal example profiles. |
| **Batch scoring** | Upload a CSV of customers → ranked call list with risk levels, downloadable as CSV. A sample file is included. |
| **Model insights** | Model performance, evaluation charts and global feature importance. |

| Batch scoring | Model insights |
|---|---|
| ![Batch scoring](screenshots/app4_batch_scoring.png) | ![Model insights](screenshots/app5_model_insights.png) |

## Run it yourself

Requires **Python 3.12**.

```bash
git clone https://github.com/hshasan2004/ML_project.git
cd ML_project
pip install -r requirements.txt

# start the web app (opens http://localhost:8501)
streamlit run app.py
```

The trained model is already included in `models/`, so the app runs without retraining. To reproduce the full analysis, run the notebooks in this order: `problem_dataset` → `eda_preprocessing` → `model_development` → `tuning_evaluation` (Jupyter, VS Code or Google Colab). Each notebook is self-contained, and notebook 4 (tuning) takes about 7 minutes. Package versions are pinned in `requirements.txt` so the saved model loads correctly.

## Project structure

```
├── problem_dataset.ipynb               # problem definition, dataset, data dictionary, quality checks
├── eda_preprocessing.ipynb             # EDA, cleaning, feature engineering, pipeline, SMOTE, leakage checks
├── model_development.ipynb             # 8 baseline models, cross-validation, over-fitting analysis
├── tuning_evaluation.ipynb             # tuning, model selection, threshold, evaluation, SHAP, business impact
├── app.py                              # Streamlit web application
├── data/                               # dataset and sample customers for batch scoring
├── models/                             # trained pipeline, SHAP background, metadata, result tables
├── figures/                            # charts produced by the notebooks
├── screenshots/                        # application screenshots
├── Report_Group10_ChurnGuard.pdf       # full project report
├── Presentation_Group10_ChurnGuard.pptx
└── requirements.txt
```

## Limitations and future work
- **Data:** the dataset is a public sample from a fictional company with a single snapshot and no time dimension. Usage trends, complaints and network quality would likely improve performance beyond about 0.85 ROC-AUC.
- **Precision is moderate (0.54):** about half of the contacted customers would not have left. This is acceptable for low-cost offers.
- **Business figures** rely on assumed costs and success rates, and the recommendations are rule-based and untested in a real campaign.
- **Next steps:**
  - profit-based threshold optimisation;
  - uplift modelling and A/B tests for offers;
  - authentication and a database connection;
  - scheduled batch scoring with drift monitoring;
  - a fairness audit across age groups.

## Academic context

Developed as a course project for **CSE431 Machine Learning** (Fall 2026), Department of Computer Science & Engineering, Daffodil International University. All reported results come from running the code in this repository. Claude AI (Anthropic) was used as an assistance tool, as stated in the AI usage declaration in the project report.

## References
1. F. F. Reichheld and W. E. Sasser, "Zero defections: Quality comes to services," *Harvard Business Review*, 1990.
2. W. Verbeke et al., "New insights into churn prediction in the telecommunication sector: A profit driven data mining approach," *European Journal of Operational Research*, 2012.
3. N. V. Chawla et al., "SMOTE: Synthetic minority over-sampling technique," *Journal of Artificial Intelligence Research*, 2002.
4. T. Chen and C. Guestrin, "XGBoost: A scalable tree boosting system," *KDD*, 2016.
5. S. M. Lundberg and S.-I. Lee, "A unified approach to interpreting model predictions," *NeurIPS*, 2017.
6. J. Bergstra and Y. Bengio, "Random search for hyper-parameter optimization," *JMLR*, 2012.
7. IBM, Telco Customer Churn sample dataset, https://github.com/IBM/telco-customer-churn-on-icp4d
