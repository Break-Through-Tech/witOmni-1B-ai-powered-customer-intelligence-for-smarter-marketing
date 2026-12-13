# witOmni-1B: AI-Powered Customer Intelligence for Smarter Marketing

Predicting which e-commerce customers are most likely to buy again, so marketing and retention efforts can focus on the right people.

---

### Team Members

| Name | GitHub Handle | Contribution |
| ---- | ------------- | ------------ |
| Marissa Gonzales | @marissagonzales468 | Customer-level feature engineering, XGBoost model, logistic regression, feature importance, team communication |
| Aliyah Ismail | @AliyahIsmail | Random forest and decision tree, feature importance, prediction simulator |
| Meena Rahmani | @meena212125 | Exploratory data analysis, KNN, final presentation materials |
| Syeda Rahman | @SFR2006 | Model analysis and refinement, team communication |
| Calista Huang | @Calista-H | Data cleaning and past/future split, logistic regression, model analysis and refinement, note-taking, final presentation materials |
| Kousalya Potti | @kousalyaa13 | Logistic regression, feature importance, GitHub issues and notebook updates, final presentation materials, team communication |

**AI Studio Coach:** Bhavya Gopal | **Challenge Advisor:** Pallavi Sharma

---

## Project Highlights

- Built and compared five classification models (logistic regression, KNN, decision tree, random forest, XGBoost) to predict whether a customer will buy again after a cutoff date.
- Reached a test ROC-AUC of about 0.744 (XGBoost) and 0.736 (logistic regression) on the original features, and about 0.75 after adding customer tenure, unique products, and recent order activity.
- Found that how often and how recently a customer buys predicts a return far better than how much they spend per order.
- Showed that XGBoost's top-ranked tenth of customers returned about 95% of the time, against about 49% overall.
- Found that a simple RFM score (recency, frequency, monetary) performed close to the machine learning models (ROC-AUC about 0.73).

---

## Setup and Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/Break-Through-Tech/witOmni-1B-ai-powered-customer-intelligence-for-smarter-marketing.git
   cd witOmni-1B-ai-powered-customer-intelligence-for-smarter-marketing
   ```
2. Install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```
   The notebook uses pandas, numpy, matplotlib, seaborn, scikit-learn, XGBoost, and `ucimlrepo`.
3. Get the data. No manual download is needed. The notebook fetches the UCI Online Retail dataset directly:
   ```python
   from ucimlrepo import fetch_ucirepo
   online_retail = fetch_ucirepo(id=352)
   ```
4. Open `witOmni_1B_Notebook_Nov3.ipynb` in Jupyter or Google Colab and run the cells from top to bottom (in Colab: Runtime, then Run all). Earlier versions of the notebook are kept for history.

---

## Project Overview

This project is part of the Break Through Tech AI Studio. Our host company is witOmni, and our challenge is to use e-commerce transaction data and supervised machine learning to predict which customers are most likely to become repeat purchasers.

Knowing who is likely to return helps a business prioritize marketing, identify high-value customer segments, and design retention strategies, instead of treating every customer the same.

---

## Data Exploration

**Dataset:** the UCI Online Retail dataset: about 542,000 transactions, 8 columns, covering 2010 to 2011.

**Cleaning.** We removed about 28% of the rows:

| Step | Rows remaining | Rows removed |
| ---- | -------------- | ------------ |
| Original | 541,909 | n/a |
| Exact duplicates dropped | 536,641 | 5,268 |
| Missing CustomerID, cancellations, invalid quantity or price | 392,692 | 143,949 |
| Non-product codes (postage, fees) | 391,153 | 1,539 |

Rows without a CustomerID cannot be tied to a customer, so they cannot be used in a customer-level model.

**Prediction setup.** We split the transactions at a cutoff date (2011-10-07). Customer features are built only from purchases before the cutoff, and the label is whether the customer bought again after it. This keeps information from the future out of the inputs. The result is one row per customer (about 3,700 customers), and about half of them returned.

**Features.** Recency, purchase frequency, total spent, and average order value, plus later additions: customer tenure, average days between orders, number of unique products, orders in the last 90 days, and whether the customer is in the UK.

**Insights from EDA:**
- Recency (-0.29) and purchase frequency (+0.27) had the strongest relationship with returning.
- Total spent was weaker (+0.13), and average order value showed almost no relationship.

---

## Model Development

- **Models:** logistic regression, KNN, decision tree, random forest, and XGBoost. We started simple and moved up in complexity, so extra complexity would only be kept if it earned better results.
- **Training and testing:** an 80/20 stratified split (741 test customers), repeated 5-fold cross-validation and grid search on the training data only, and the test set used once at the end.
- **Preprocessing:** log transform and scaling for logistic regression and KNN.
- **Metrics:** ROC-AUC (how well customers are ranked), precision, recall, F1, and PR-AUC. Bootstrap confidence intervals and a paired bootstrap test were used to check whether differences between models were meaningful.

---

## Results & Key Findings

Test-set results on the original features:

| Model | ROC-AUC | 95% CI | PR-AUC | Precision | Recall | F1 |
| ----- | ------- | ------ | ------ | --------- | ------ | -- |
| XGBoost | 0.744 | (0.709, 0.776) | 0.760 | 0.704 | 0.542 | 0.612 |
| Random forest | 0.742 | (0.707, 0.775) | 0.760 | 0.699 | 0.556 | 0.619 |
| Logistic regression (log-scaled) | 0.736 | (0.702, 0.770) | 0.748 | 0.693 | 0.583 | 0.633 |
| Logistic regression (scaled) | 0.735 | (0.700, 0.770) | 0.748 | 0.703 | 0.500 | 0.584 |
| KNN | 0.735 | (0.697, 0.769) | 0.747 | 0.693 | 0.564 | 0.622 |
| Decision tree | 0.725 | (0.690, 0.758) | 0.690 | 0.711 | 0.533 | 0.610 |

**Key findings**
- **The models are close.** After tuning, all five landed within about 0.02 of each other, and XGBoost's edge over logistic regression is not statistically meaningful.
- **Better features helped more than a better model.** Adding tenure, unique products, and recent order activity lifted logistic regression from 0.736 to about 0.751 and XGBoost from 0.744 to about 0.754.
- **Simple approaches work.** An RFM score reached about 0.73, and purchase frequency alone reached about 0.71.
- **Ranking works at the extremes.** XGBoost's top-ranked tenth of customers returned about 95% of the time, against about 49% overall.
- **The cutoff is a business choice.** For XGBoost, lowering the cutoff from 0.50 to 0.36 raised recall from 0.54 to 0.84 and F1 from 0.61 to 0.70, but lowered precision from 0.70 to 0.60.

---

## Simulator

The prediction simulator is built and maintained by Aliyah Ismail in a separate repository: [witOmni-prediction-simulator-](https://github.com/AliyahIsmail/witOmni-prediction-simulator-)

*[Aliyah to complete the details below.]*

- **What it does:** [one or two sentences]
- **How to launch it:** [command, notebook cell, or link]
- **Inputs:** [what the user enters or selects]
- **Outputs:** [what the user sees]
- **Example walkthrough:** [a short example]

---

## Next Steps

- **Limitations:** the models use purchase history only, with no demographics or marketing data. The results come from one time window that includes the holiday season, and the test set is small (741 customers). The models show who is likely to return, not whether a campaign changes that.
- **With more time:** add richer behavioral features (for example, how overdue a customer is compared with their usual ordering gap, and spending trends), test several cutoff dates, and run a small A/B test of targeted outreach.
- **Other data to explore:** marketing contact history, customer demographics, and loyalty or return data.

---

## License

[Choose a license and confirm it with the Challenge Advisor, for example MIT.]

---

## References

- Dua, D. and Graff, C. UCI Machine Learning Repository: Online Retail dataset.

---

## Acknowledgements

Thank you to our AI Studio Coach, Bhavya Gopal, our Challenge Advisor, Pallavi Sharma, and everyone at Break Through Tech and witOmni who supported this project.
