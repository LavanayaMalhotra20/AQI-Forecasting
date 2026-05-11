# 🌫️ AQI Predictive Analysis

A multi-model machine learning pipeline for forecasting Air Quality Index (AQI) using classical ML, time series, and deep learning approaches — with SHAP-based explainability.

---

## 🧠 What it does

The notebook trains and compares four models to predict AQI for a target city (default: **Delhi**) using daily pollutant readings. It uses the past 30 days of data to forecast the next 7 days, and explains predictions using SHAP values.

---

## 📊 Models compared

| Model | Type | Notes |
|---|---|---|
| Random Forest | Ensemble (ML) | 200 estimators, uses lag + pollutant features |
| Gradient Boosting | Ensemble (ML) | Sklearn default params |
| ARIMA(5,1,0) | Time Series | Uses AQI series only, no external features |
| LSTM | Deep Learning (PyTorch) | 30-day sequences → 64 hidden units → 1 output |

Evaluated using **MAE** and **RMSE**.

---

## 🗂️ Dataset

**`city_day.csv`** — daily AQI and pollutant readings across Indian cities.

Columns used: `PM2.5`, `PM10`, `NO2`, `SO2`, `CO`, `O3`, `AQI`, `AQI_Bucket`, `City`, `Date`

> Upload the dataset manually when running in Google Colab via the `files.upload()` prompt.

---

## 🔧 Feature engineering

- **Lag features**: AQI at 1, 2, 3, and 7 days prior (`AQI_lag_1`, ..., `AQI_lag_7`)
- **Time features**: day of week, month
- **Missing values**: linear interpolation → forward fill → backward fill
- **Scaling**: MinMaxScaler (fit on training data only)

---

## 🗂️ Pipeline overview

```
Step 1  → Install dependencies
Step 2  → Import libraries & set hyperparameters
Step 3  → Upload and load city_day.csv
Step 4  → EDA — missing value heatmap, AQI distribution, correlation matrix
Step 5  → Preprocess: filter city, interpolate, add lag/time features
Step 6  → Train/test split (80/20, time-based)
Step 7  → Train Random Forest & Gradient Boosting → evaluate (MAE, RMSE)
Step 8  → Train ARIMA(5,1,0) on AQI series → evaluate
Step 9  → Create 30-day sequences → train LSTM (PyTorch)
Step 10 → SHAP explainability on Random Forest
Step 11 → Save Random Forest model as rf_model.pkl
```

---

## 🚀 Getting started

This notebook runs on **Google Colab**.

### Install dependencies

```bash
pip install shap plotly streamlit pyngrok statsmodels scikit-learn xgboost
```

PyTorch, pandas, numpy, matplotlib, and seaborn come pre-installed on Colab.

### Run the notebook

1. Open `Predictive_analysis.ipynb` in Google Colab
2. Run all cells in order
3. Upload `city_day.csv` when prompted in Step 3

To change the target city, update this line:

```python
TARGET_CITY = 'Delhi'   # Change to any city in the dataset
```

---

## ⚙️ Hyperparameters

| Parameter | Value | Description |
|---|---|---|
| `SEQ_LEN` | 30 | Days of history used per sequence (LSTM) |
| `FORECAST_DAYS` | 7 | Days to predict ahead |
| `EPOCHS` | 20 | LSTM training epochs |
| `BATCH_SIZE` | 32 | Mini-batch size |
| `LR` | 0.001 | Adam learning rate |
| `SEED` | 42 | Reproducibility seed |

---

## 📁 Output files

| File | Description |
|---|---|
| `rf_model.pkl` | Saved Random Forest model |

---

## 📚 Dependencies

- `pandas`, `numpy` — data handling
- `matplotlib`, `seaborn` — static visualisation
- `plotly` — interactive charts
- `scikit-learn` — Random Forest, Gradient Boosting, scaling, metrics
- `statsmodels` — ARIMA
- `torch` — LSTM (PyTorch)
- `shap` — feature importance explainability
- `xgboost` — available but not used in current pipeline

---

## ⚠️ Notes

- ARIMA only uses the AQI time series — it ignores pollutant features
- LSTM is trained for 10 epochs in the current code (the `EPOCHS = 20` hyperparameter is set but the loop uses 10 — adjust as needed)
- GPU is used automatically if available (`cuda`), otherwise falls back to `cpu`
- SHAP explanations are computed on the first 100 test samples for speed
