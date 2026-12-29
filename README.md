# Bank Term-Deposit Subscription Prediction

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-02569B)
![XGBoost](https://img.shields.io/badge/XGBoost-189FDD)
![Kaggle](https://img.shields.io/badge/Kaggle-Playground%20S5E8-20BEFF?logo=kaggle&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

This project predicts which bank clients will subscribe to a term deposit after a direct-marketing phone campaign. It was built for Kaggle's [Playground Series S5E8](https://www.kaggle.com/competitions/playground-series-s5e8): 750,000 training rows, with ROC-AUC as the evaluation metric.

**Final model:** LightGBM with 5-fold cross-validation, reaching **0.9692 ± 0.0005 out-of-fold ROC-AUC**.

The project also includes a **leakage analysis of `duration`**, the length of the sales call. It is the strongest feature, but it is only known *after* a call has been made.

<p align="center">
  <img src="assets/model_comparison.png" alt="ROC and precision-recall curves for logistic regression, XGBoost and LightGBM" width="95%">
</p>

## Results

| Model | Validation | ROC-AUC | Avg precision |
|---|---|---|---|
| Logistic regression (one-hot + scaling) | hold-out (150k rows) | 0.942 | 0.681 |
| XGBoost (native categoricals) | hold-out | 0.968 | 0.808 |
| LightGBM (native categoricals) | hold-out | 0.969 | 0.814 |
| **LightGBM, 5-fold CV on all 750k rows** | out-of-fold | **0.9692** | – |
| LightGBM without `duration` | hold-out | 0.855 | 0.544 |

## The `duration` problem

<p align="center">
  <img src="assets/feature_importance.png" alt="Feature importance" width="48%">
  <img src="assets/cumulative_gains.png" alt="Cumulative gains chart" width="48%">
</p>

Call duration provides **more than half of the model's total gain**. Subscribers' calls have a median length of 609 seconds, compared with 123 seconds for everyone else.

The documentation of the original UCI dataset warns that duration is unknown until the call is over, and by then the outcome is effectively known too. Kaggle's test set includes it, so the competition model uses it. A bank deciding *whom to call*, however, would need a model without it:

- Removing `duration` drops ROC-AUC from **0.969 to 0.855**.
- **That pre-call model is still valuable.** Calling the top-ranked 20% of clients reaches **67% of all subscribers**, compared with 20% for random calling. That is about 3.3× more efficient.

## Key insights from the data

<p align="center">
  <img src="assets/subscription_rate_by_category.png" alt="Subscription rate by category" width="95%">
</p>

- **Previous campaign success is the strongest pre-call signal.** 76% of these clients subscribe again, against a 12% base rate.
- **Seasonality is strong.** March, September, October and December convert at 49–57% but see few calls. May is the busiest month but converts at only 7%.
- **Students (34%) and retirees (25%) are the most likely to subscribe.** Blue-collar workers are the least likely (7%).
- **More calls in one campaign means lower conversion.** Subscribers needed a median of 1 contact; non-subscribers received 2.

## What changed from the first version

- **Merged the two overlapping notebooks** (EDA only, and modelling) into one documented notebook.
- **Fixed a train/test feature mismatch.** Quantile bins (`pd.qcut`) were fitted separately on train and test, so the same bin number meant different value ranges in each. One-hot encoding was also done separately for each set. Now a single set of categories is shared, and the trees handle categorical features natively, so no binning is needed.
- **Replaced the unscaled logistic regression**, which failed to converge, with a proper scaled baseline.
- **The final model now uses all the training data.** It is a 5-fold ensemble covering every row; the original trained on only 80% of the data.
- **Added the `duration` leakage analysis and a cumulative-gains view** for the business use case.

## Project structure

```
├── bank_term_deposit_prediction.ipynb   # EDA → preprocessing → model comparison → 5-fold CV → duration analysis → submission
├── assets/                              # Figures used in this README
├── data/                                # Competition CSVs go here (not committed)
├── requirements.txt
└── LICENSE
```

## Getting started

```bash
git clone https://github.com/allyyahmad/bank-term-deposit-prediction.git
cd bank-term-deposit-prediction
pip install -r requirements.txt
kaggle competitions download -c playground-series-s5e8 -p data && unzip data/playground-series-s5e8.zip -d data
```

Then run the notebook. The full run takes about 30 minutes on an 8-core CPU, and it writes `submission.csv`.

## License

[MIT](LICENSE). The competition data is subject to Kaggle's competition rules and is not redistributed here.
