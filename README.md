# Customer Churn Intelligence | ML Capstone

An end-to-end, business-oriented telecom retention project for data science students. All data are **synthetic**. The 3,500 historical customer records and 500 active customers are separate samples. Not intended for live customer decisions.

## Start here

Extract the whole ZIP. Use Python **3.13** (the model was trained with Python 3.13.5; exact scikit-learn, NumPy, SciPy, pandas and joblib versions are pinned). Open Git Bash inside `customer_churn_project`. The notebook relies on the Python modules and CSVs in this folder; do not move it by itself.

```bash
python --version
python -m venv .venv
source .venv/Scripts/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python smoke_test.py
python -m streamlit run app.py
```

The saved artifact is included. To reproduce all training outputs, run `python train_model.py` before the smoke test. To regenerate the synthetic data, run `python generate_data.py` first. For the notebook install `python -m pip install -r requirements-notebook.txt` and run `jupyter lab`. Open `Customer_Churn_Capstone.ipynb` and Run All.

**Training is separate from inference:** `train_model.py` writes `artifacts/churn_model.joblib` (complete fitted preprocessing + classifier + threshold) and `reports/`. `app.py` loads those files and calls `inference.py`. No API key is needed. Only load trusted joblib files.

## What the project demonstrates

- Business target: cancellation within an assumed 30-day window; class imbalance, data cleaning, missing-value imputation, encoding, EDA and cost-based decisions.
- Ten baseline/candidate models and two tuned models: dummy, logistic, tree, bagging, RF, AdaBoost, gradient boosting, voting, stacking, weighted logistic; tuned RF and GB. Select via stratified 3-fold training CV average precision. GridSearchCV and RandomizedSearchCV run on training only. Threshold selected on validation; final test held out.
- Portfolio risk overview, single customer form, batch CSV scoring/download, test metrics, confusion matrices, ROC and PR curves, model comparison, feature importance and threshold search in Streamlit.

## Actual synthetic experiment results

- Historical churn: 337/3,500 (9.63%). Active customer scoring: 166 High, 134 Medium, 200 Low. High-risk monthly billing: INR 124,750.36, **exposure only**.
- Selected model: weighted logistic, training CV AP 0.3796. Best ensemble: stacking (0.3648). The tuned forest and tuned gradient boosting improved mean CV AP over their baseline configurations. Complex models are not guaranteed winners.
- Threshold 0.45 selected by minimizing validation cost (INR 90,500 vs 102,000 at 0.50), using hypothetical FP cost INR 250 and FN cost INR 2,500. On the 700-row test, the selected policy has AP 0.3944, ROC-AUC 0.8014 and recall 73.13%; test cost INR 93,250 vs INR 87,500 at 0.50. **The tuning benefit did not generalize on this split.** Retain the validation-selected policy for a reproducible educational demonstration; do not approve for real business use. Collect fresh validation data and run a controlled retention pilot. Do not select a replacement threshold on the held-out test.
- Scores are not guaranteed calibrated probabilities; risk bands are decision rules, not measured risk buckets. Retention recommendations are heuristics, not causal attributions. Error costs are hypothetical, not realized savings.

## Local acceptance checks

Run `python smoke_test.py` (single and batch predictions, validation and artifact/report agreement). For the UI, choose the batch sample and confirm 500 rows and 166 High risk. For the single-customer form use A00001's inputs: tenure 56; monthly charge 994.41; support calls 1; late payments 0; data usage 165.2; satisfaction 4; interruptions 2; Annual; DSL; Yes. Expected score about 0.1443, Low, not flagged, Routine engagement. Upload a synthetic CSV missing Contract and confirm validation error. Inspect model-performance charts. Stop with Ctrl+C.

## Git Bash to GitHub and Streamlit Community Cloud

Create a new empty GitHub repo `customer-churn-streamlit` (do not add a README/license yet). In the extracted folder run:

```bash
git init
git add .
git status
git commit -m "Build customer churn intelligence app"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/customer-churn-streamlit.git
git push -u origin main
```

Replace `YOUR_USERNAME` with your actual username; authenticate using Git Credential Manager/browser or an appropriate secure credential method. If Git asks for identity, configure `git config user.name "Your Name"` and `git config user.email "your-email@example.com"`. Verify `app.py`, `requirements.txt`, `inference.py`, `generate_data.py`, `artifacts/`, `reports/` and `data/` are committed and visible. Do not commit .venv or credentials. This repo uses only synthetic data; never publish private customer data.

Visit https://share.streamlit.io/ and connect your GitHub account. Create an app with repository `YOUR_USERNAME/customer-churn-streamlit`, branch `main`, main file `app.py`. Select Python 3.13 if the runtime selector offers it; use the same supported Python and pinned versions locally and on cloud. Deploy, inspect logs, then open the generated URL and rerun the same local acceptance checks. Menu names and runtime availability can vary; the workflow follows the supplied PDF rather than a live UI verification.

For changes, test locally, `git add .`, `git commit -m "Update churn app"`, `git push`. If retraining, commit the updated model and reports together. Keep the same schema or update validation/UI consistently.

## Files

```
customer_churn_project/
  Customer_Churn_Capstone.ipynb     # executed teaching notebook
  generate_data.py                # data simulation
  train_model.py                   # reproducible training
  inference.py                     # shared prediction and validation
  app.py                           # Streamlit dashboard
  smoke_test.py                    # automated inference checks
  requirements.txt                 # runtime dependencies
  requirements-notebook.txt        # notebook tools
  .gitignore
  README.md
  Deployment_Guide.pdf
  data/historical_customers.csv
  data/active_customers.csv
  artifacts/churn_model.joblib
  reports/summary.json
  reports/model_comparison.csv
  reports/test_metrics.csv
  reports/threshold_validation.csv
  reports/feature_importance.csv
  reports/customer_risk.csv
  reports/priority_queue_50.csv
  reports/roc.csv
  reports/pr.csv
```

## Verification and limits

Training, all notebook code cells, saved artifact reload, report consistency and inference smoke tests were executed. Python source syntax was checked. Streamlit is not installed in the build environment; the UI is supplied but must be run locally and in Community Cloud. No GitHub repository or live cloud URL has been created. Streamlit version is constrained, not pinned to an untested specific version; after a successful local UI check, record `python -m pip show streamlit` and pin that verified version if desired.

Reference: user-provided *Streamlit + Machine Learning Complete Deployment Guide*, Sept 2026, pp. 3–11. Adapted from Iris classifier to churn, and Windows PowerShell activation replaced with Git Bash activation.
