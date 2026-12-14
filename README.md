# BNPL credit risk prediction and responsible lending analysis

CS240 course project at Thammasat University (Sep to Nov 2026). We analyzed 287,459 Buy Now Pay Later transactions to flag late payments and defaults, audit fairness across age and gender groups, and outline practical safeguards for both lenders and young consumers.

This repository is an academic, offline data analysis portfolio project. It does not run automated services, web scraping, or live credit approvals. The notebook and chart labels are in Thai from the course submission.

## My role (Team Lead, 6-person team)

I led a 6-person team (M1 to M6) across the course's 7-step data science workflow:

- Framed the problem, defined the risky target (`Late Payment` or `Defaulted`), set Recall and PR-AUC as the primary KPIs, and documented dataset limitations (Steps 0 and 1).
- Set coding standards, fixed seeds (`random_state=42`), and maintained one shared clean dataset (`df_clean`) used across EDA, modeling, charts, and the prototype.
- Made the main project decisions and tracked them in a decision log, including keeping Non-Binary rows in the data while excluding `Gender` from model training so fairness could be checked across every gender group.
- Wrote and reviewed code across the pipeline, verified end-to-end execution, wrote the audience-specific findings and recommendations (Step 6), and presented the results to about 150 instructors and classmates.

## Dataset and problem setup

The dataset comes from the [Buy Now Pay Later (BNPL) Dataset on Kaggle](https://www.kaggle.com/datasets/bhanageviraj/buy-now-pay-later-bnpl-dataset/data) (Apache 2.0 license, synthetic US market data). The raw CSV is excluded from this repository.

It contains 287,459 transactions and 13 variables covering demographics, annual income, FICO credit score, purchase category and amount, BNPL provider, device, connection type, browser, checkout time, and repayment status. Combining `Late Payment` (15.27%) and `Defaulted` (8.11%) gives a 23.38% risky rate (`is_risky = 1`), compared with 76.62% `Paid On Time`.

Exploratory analysis found 124,824 missing values across 11 columns, highest in `Annual_Income` (8.94%) and `Credit_Score` (7.03%). Transactions missing a credit score had a 36.21% risk rate vs. 22.41% when a score was present (+13.80 percentage points).

## Preprocessing and modeling

We kept all 287,459 rows (including 8,266 Non-Binary rows) instead of dropping about 19% of rows as outliers. Outliers were capped using IQR bounds (`Annual_Income` at 150,400; `Purchase_Amount` at 731.50; `Credit_Score` floor at 479), and missing values were imputed by group (`Credit_Score` median by income tier, `Checkout_Time_Seconds` median by purchase tier, `Connection_Type` and `Browser` mode by `Device_Type`, and `Gender` as `'Unknown'`).

We engineered `Amount_to_Income` (`Purchase_Amount / Annual_Income`) and `Credit_Score_Missing` (binary flag taken from the raw data before imputation). Three columns were excluded from training: `Gender` (fair lending ethics / ECOA), `BNPL_Provider` (Klarna, Afterpay, Affirm, and Sezzle had nearly identical risk rates at 23.1% to 23.5%, chi-square `p = 0.41`), and `Browser` (redundant after device-based imputation). The final feature matrix has 26 columns.

We split the data 80:20 stratified (`n_train = 229,967`, `n_test = 57,492`), compared Logistic Regression, Decision Tree, Random Forest, and XGBoost with 5-fold stratified cross-validation on train, and held out 15% of train as validation for XGBoost early stopping and depth tuning (`max_depth=3`, `learning_rate=0.03`, `scale_pos_weight`). The test set was evaluated once.

## Test-set results (n = 57,492)

| Model | Threshold | Recall | Precision | F1 | PR-AUC | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| XGBoost (selected) | 0.50 | 0.669 | 0.406 | 0.505 | 0.524 | 0.753 |
| Random Forest | 0.55 | 0.571 | 0.447 | 0.502 | 0.523 | 0.753 |
| Decision Tree | 0.55 | 0.639 | 0.413 | 0.502 | 0.501 | 0.749 |
| Logistic Regression | 0.55 | 0.601 | 0.413 | 0.489 | 0.470 | 0.737 |
| Credit-score rule (`< 580`) | - | 0.176 | 0.565 | 0.268 | 0.292 | 0.567 |
| No-skill baseline | - | 0.000 | 0.000 | 0.000 | 0.234 | 0.500 |

At threshold 0.50, XGBoost flagged 38.5% of test transactions at a 29.9% false positive rate (TN 30,884, FP 13,165, FN 4,450, TP 8,993). It caught 79.0% of defaults (ROC-AUC 0.805 for defaults) and 60.5% of late payments, whereas the simple credit-score rule (`< 580`) caught only 17.6% of risky transactions at 56.5% precision.

Before checking the test set, the team locked a target of Recall >= 0.75. Reaching 0.75 required threshold 0.42, which flagged 50.1% of all transactions with a 41.7% false positive rate. We kept threshold 0.50 to avoid roughly 5,200 extra false alerts on on-time payers in the test set while keeping default recall at 79.0%.

![XGBoost confusion matrix, ROC curve, and Precision-Recall curve on the test set](figures/V6_confusion_roc_pr.png)

The top three XGBoost feature importances were `Credit_Score` (0.420), `Checkout_Time_Seconds` (0.137), and `Credit_Score_Missing` (0.087).

![Top 10 XGBoost feature importances](figures/V7_feature_importance.png)

## Subgroup and fairness audit

In the test set, transactions from customers aged 18 to 28 (`n = 18,342`) had a 33.9% actual risk rate vs. 18.5% for ages 29+ (`n = 39,150`). In full-dataset EDA, the 18 to 28 group had a 34.2% risk rate and remained riskier than older groups even within the same credit-score bands.

![Risk rate by age group](figures/V1_age_group.png)

Risk varied by purchase category (Electronics highest at 28.5%, Groceries 19.7%, Health & Wellness 19.5%) and connection type (VPN 34.1% vs. WiFi 21.9%), while BNPL providers showed no significant difference (`p = 0.41`).

![Risk rate by purchase category, provider, and connection type](figures/V2_category_provider.png)

XGBoost flagged 68.0% of transactions in the 18 to 28 group at a 58.7% false positive rate (vs. 18.9% for ages 29+), catching 86.0% of risky transactions and 91.4% of defaults in that group. Removing `Customer_Age` from training barely changed PR-AUC (0.524 to 0.520) and only reduced the 18 to 28 false positive rate from 58.7% to 52.4%, because credit score and income correlate with age.

Across gender groups (excluded from training), selection rates stayed between 37.5% and 38.9% and false positive rates between 29.7% and 30.4%, including Non-Binary customers (`n = 1,598`, Recall 66.8%, FPR 29.7%).

Because training used `scale_pos_weight`, raw model outputs overestimate actual risk probabilities (maximum calibration gap 0.287 on test deciles). The prototype reports risk levels instead of calibrated probabilities.

## Recommendations and limitations

Lenders should use the risk score to trigger human review, lower limits, or payment reminders instead of automatic rejection, especially for ages 18 to 28 where false positive rates reach 58.7%. For consumers, the notebook includes a local Gradio risk-check prototype (`predict_risk`) so buyers can check how purchase amount compares with income before taking on BNPL installments.

The dataset is synthetic US market data (FICO scores and US BNPL providers) and has not been validated on Thai consumers. Each row is a single transaction without a customer ID or timestamp, imputation values were calculated on the full dataset before splitting, and the downloaded file has 287,459 rows while the Kaggle overview page lists about 50,000 rows.

## Repository contents and how to run

- `bnpl_credit_risk_analysis.ipynb`: cleaned 7-step notebook (anonymized to M1 to M6, with local Gradio defaults).
- `figures/`: seven Matplotlib charts (`V1` to `V7`) exported from the notebook.
- `requirements.txt`: Python dependencies.

To run locally:

1. Download `bnpl_dataset.csv` from the Kaggle dataset page and save it to `datasets/bnpl_dataset.csv`.
2. Install dependencies with `pip install -r requirements.txt`.
3. Open and run `bnpl_credit_risk_analysis.ipynb`.

## Team credit

CS240 group project at Thammasat University (6 members): M1 Team Lead / Problem Framing & Storytelling, M2 Data Quality, M3 Cleaning & Features, M4 EDA & Visualization, M5 Modeling, and M6 Evaluation & Deployment.
