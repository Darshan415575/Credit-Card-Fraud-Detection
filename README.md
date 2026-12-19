# Credit Card Fraud Detection

Machine learning project detecting fraudulent credit card transactions on the highly imbalanced European cardholders dataset (Kaggle).

## Dataset
- **Source:** [Kaggle – Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- **Original size:** 284,807 rows, 31 columns (`Time`, PCA features `V1`–`V28`, `Amount`, `Class`)
- **After deduplication:** 283,726 rows (1,081 duplicates removed)
  - Genuine (`0`): 283,253
  - Fraud (`1`): 473 (~0.17%)
- *Note: `creditcard.csv` is not included due to GitHub's 100 MB limit. Download it from Kaggle and place it in `dataset/creditcard.csv`.*

## Approach
1. Removed duplicates and verified zero missing values.
2. Stratified 80/20 train-test split (`226,980` train / `56,746` test).
3. Fit `StandardScaler` on training data only (no data leakage).
4. Compared **SMOTE** oversampling vs. **class-weighted boosting** (`scale_pos_weight`).
5. Evaluated with **Precision, Recall, F1-Score, ROC-AUC, and PR-AUC** (accuracy alone is misleading on imbalanced data).

## Model Comparison

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **XGBoost (Weighted)** | **0.9995** | **0.9359** | **0.7684** | **0.8439** | **0.9722** | **0.8272** |
| CatBoost | 0.9986 | 0.5672 | 0.8000 | 0.6638 | 0.9543 | 0.8029 |
| XGBoost | 0.9990 | 0.6609 | 0.8000 | 0.7238 | 0.9708 | 0.7982 |
| Random Forest | 0.9992 | 0.7526 | 0.7684 | 0.7604 | 0.9673 | 0.7923 |
| ANN (MLP) | 0.9993 | 0.7978 | 0.7474 | 0.7717 | 0.9413 | 0.7710 |
| Logistic Regression | 0.9737 | 0.0530 | 0.8737 | 0.1000 | 0.9626 | 0.6750 |
| LightGBM | 0.9986 | 0.5474 | 0.7895 | 0.6466 | 0.9181 | 0.5217 |
| Decision Tree | 0.9910 | 0.1288 | 0.7579 | 0.2202 | 0.8254 | 0.3800 |
| LightGBM (Weighted) | 0.9393 | 0.0228 | 0.8421 | 0.0444 | 0.8908 | 0.0195 |

## Key Takeaways
- **XGBoost (Weighted)** outperformed all SMOTE-based models, achieving **93.6% precision** and **0.827 PR-AUC** with only 5 false alarms out of 56,651 genuine transactions.
- **Logistic Regression (SMOTE)** reached 97.4% accuracy and 0.963 ROC-AUC, yet only **5.3% precision** — highlighting why accuracy and ROC-AUC alone can be misleading for rare-event detection.
- **LightGBM (Weighted)** struggled with extreme `scale_pos_weight` (~600) under default leaf-wise settings.

## Saved Artifacts
Trained model and preprocessing objects are saved in `models/`:
- `xgb_fraud_model.pkl`
- `scaler.pkl`
- `config.pkl`
