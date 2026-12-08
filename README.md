# ChurnGuard: Telecom Customer Churn Prediction & Retention Advisor
CSE431 Machine Learning · Fall 2026 · Group 10 · Industry: Telecommunications

**Live app:** https://hschurnguard.streamlit.app/

| Member | Name | Student ID | File |
|---|---|---|---|
| 1 | Anika Bushra Islam | 232-15-447 | member1_problem_dataset.ipynb |
| 2 | Mohammad Hasan | 232-15-386 | member2_eda_preprocessing.ipynb |
| 3 | Md Akhlashur Rahman | 232-15-347 | member3_model_development.ipynb |
| 4 | Iqra Akter | 232-15-534 | member4_tuning_evaluation.ipynb |
| 5 | Md. Shams Tibriz Khan Turza | 232-15-423 | member5_app.py |

## Files

| File | Owner | What it is |
|---|---|---|
| `member1_problem_dataset.ipynb` | Member 1 | Industry problem, stakeholders, dataset, data dictionary |
| `member2_eda_preprocessing.ipynb` | Member 2 | EDA (charts), cleaning, feature engineering, pipeline, SMOTE, leakage |
| `member3_model_development.ipynb` | Member 3 | 8 models, 5-fold CV, test results, over-fitting check |
| `member4_tuning_evaluation.ipynb` | Member 4 | Tuning, final model, threshold, evaluation, SHAP, business impact, saves model |
| `member5_app.py` | Member 5 | Streamlit web application |
| `Report_Group10_ChurnGuard.docx` / `.pdf` | All | Report (**the PDF is the only thing you submit**) |
| `Presentation_Group10_ChurnGuard.pptx` | All | 19 slides with speaker notes (not submitted) |
| `data/`, `models/`, `figures/`, `screenshots/`, `requirements.txt` | Shared | Dataset, saved model, charts, app screenshots, package list |

## How to run

```bash
pip install -r requirements.txt
# run notebooks in order 1 -> 4 (Jupyter, VS Code or Google Colab; each runs on its own)
streamlit run member5_app.py        # opens http://localhost:8501
```
Notebook 4 takes about 7 minutes (tuning). It saves `models/churn_model.joblib`, which the app needs (already included).

## Before submitting — checklist

1. **Report:** cover page is complete (team, teacher Md. Shahriar Shakil, DIU, December 2026). If you edit the Word file, export again with *File → Save As → PDF*.
2. **Report section 15 (AI Usage Declaration):** filled in (same text as slide 18). Every member should read it and agree before submission.
3. **Slides:** names, IDs and the AI usage declaration are filled in (title slide, slide 18, and the footer of every slide).
4. Each member opens their own notebook, runs it, and reads it fully.
5. Rehearse the live demo (slide 15) at least once on the presenting laptop.

## Key numbers (must be the same in report and presentation)

| Item | Value |
|---|---|
| Dataset | 7,043 customers × 21 columns, 26.5% churn |
| Split | 5,634 train / 1,409 test (stratified, random_state 42) |
| Features after encoding | 53 |
| Best baseline | Logistic Regression, CV ROC-AUC 0.844 |
| Final model | Tuned XGBoost, threshold 0.421 |
| Final test metrics | ROC-AUC 0.845 · Recall 0.757 · Precision 0.537 · F1 0.628 · Accuracy 0.762 |
| Top churn drivers | Contract type, tenure, fiber optic, no online security / tech support, electronic check |
| Business impact | $49,035 net vs $27,524 contacting everyone (1.8×) |

---

# Member guide — what each person presents and how to answer questions

### Member 1 — Industry problem & dataset (slides 1–4, report §2, 3, 5)
**Say:** churn = customers leaving; the market is saturated, so keeping customers is cheaper than winning new ones. In our data, churners are 26.5% of customers but 30.5% of monthly revenue ($139K/month). Users: retention team, marketing, product team, management. Dataset: IBM Telco, 7,043 × 21; 11 blank TotalCharges all have tenure 0.

**Likely questions**
- *Why is this an industry problem?* Every telecom operator loses revenue to churn; targeted retention is cheaper than acquisition (Reichheld & Sasser 1990).
- *Why this dataset?* Real CRM-like structure, mixed numeric/categorical data, realistic imbalance, documented public source.
- *Why not use accuracy?* With 73.5% "No", a model that always says "No" gets 73.5% accuracy but catches zero churners.

### Member 2 — EDA & preprocessing (slides 5–7, report §6, 7)
**Say:** month-to-month 43% churn vs 3% for two-year; fiber 42%; electronic check 45%; no tech support 42%. Tenure correlation −0.35. No outliers by IQR. Created 5 features. Split before fitting, ColumnTransformer (scale + one-hot), SMOTE only on training data.

**Likely questions**
- *What is data leakage and how did you prevent it?* Information from test data reaching training. We split first, fit scaler/encoder on train only, put SMOTE inside the pipeline so it never touches validation/test data.
- *Why one-hot encoding, not label encoding?* Label encoding creates a false order (e.g., DSL < Fiber < No).
- *Why StandardScaler?* KNN, SVM, logistic regression and MLP are sensitive to feature scale.
- *What does SMOTE do?* Creates synthetic churn examples by interpolating between nearby churners, to balance classes during training.
- *Why fill TotalCharges with 0?* All 11 blanks have tenure 0: brand-new customers, not billed yet.

### Member 3 — Model development (slides 8–9, report §8, 10.1–10.2)
**Say:** 8 models, 7 families: LR (linear), Naive Bayes (probabilistic), KNN (instance), SVM (kernel), Decision Tree, Random Forest (bagging), XGBoost (boosting), MLP (neural network). Same pipeline, 5-fold stratified CV. LR best baseline (0.844). Trees/MLP over-fit (train AUC ≈ 1.0, test 0.68–0.82).

**Likely questions**
- *Bagging vs boosting?* Bagging trains trees in parallel on bootstrap samples and averages (reduces variance); boosting trains trees one after another, each fixing previous errors (reduces bias).
- *Why stratified CV?* Keeps the 26.5% churn rate in every fold, so scores are reliable.
- *Why did LR beat complex models at first?* After one-hot encoding, most churn signals are nearly additive; complex models with default settings over-fit.
- *What is ROC-AUC?* Probability that a random churner gets a higher risk score than a random non-churner (0.5 = random, 1 = perfect).

### Member 4 — Tuning, evaluation & explainability (slides 10–13, report §9, 10.3–10.4, 11)
**Say:** RandomizedSearchCV, 30 configs × 5 folds, 4 models. MLP +0.057 AUC, XGBoost +0.025, RF +0.024. Search chose simpler models (XGBoost depth 2). Final: XGBoost, selected by CV AUC (not test). Threshold 0.421 from out-of-fold predictions → recall 0.757. SHAP: contract, tenure, fiber, no security/support, e-check.

**Likely questions**
- *Why XGBoost if the other models are so close?* It is best on the selection rule (CV AUC 0.848) and also on test AUC, precision and accuracy, with a small gap; it gives exact, fast SHAP explanations. The margin is small, and we say so; Logistic Regression is the backup.
- *Why random search, not grid search?* Covers large spaces with fewer fits; usually finds equally good settings (Bergstra & Bengio 2012).
- *Why not choose the model using the test set?* That leaks test information and gives an over-optimistic score.
- *Why threshold 0.421?* It maximises F1 on out-of-fold training predictions; it catches more churners, which matters more for the business than a little accuracy.
- *What is SHAP?* Game-theory method that splits a prediction into contributions of each feature; positive = pushes towards churn.
- *How do you know tuned XGBoost does not over-fit?* Train ROC-AUC 0.859 vs test 0.845, a gap of only 0.014 (before tuning: 0.982 vs 0.820, gap 0.162). CV AUC 0.848 also matches the test score. See notebook section 5b.
- *Is the model fair?* Gender has almost no influence; senior citizens have higher risk (a limitation to audit).

### Member 5 — Application, demo & business value (slides 14–17, report §12, 13)
**Say:** Streamlit app loads the saved pipeline, so preprocessing is identical to training. Three tabs: single customer, batch CSV, model insights. Demo: high-risk example → 86.6%, very high, 4 actions; loyal example → 1.0%; batch → 7 of 25 flagged. Business: $49K vs $27.5K (1.8×).

**Demo steps:** `streamlit run member5_app.py` → *Quick-fill: High-risk example* → **Predict** → explain probability, SHAP bars, actions → *Quick-fill: Loyal example* → **Predict** → *Batch scoring* tab → **Use sample file** → download call list.

**Likely questions**
- *How does the app make the same preprocessing as training?* The whole pipeline (imputer, scaler, encoder, model) is saved in one joblib file.
- *Where do the recommendations come from?* Rules triggered only by the features that SHAP says increase that customer's risk (e.g., month-to-month contract → contract discount).
- *How would a company deploy it?* Connect to the CRM export, run batch scoring weekly, add login, monitor drift and retrain.
- *Are the business numbers real?* They are a simulation with stated assumptions ($50 offer, 30% success, 12 months value); the company can plug in its own values.
