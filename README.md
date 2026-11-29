# Forecasting Jakarta's Daily Air Quality Index (ISPU) with RNN and LSTM

> **Author:** [Your Name] — [NIM]
> **Course:** [Course name] — Recurrent Neural Network project
> **Notebook:** [`ISPU_Jakarta_RNN_LSTM.ipynb`](ISPU_Jakarta_RNN_LSTM.ipynb) · [Open in Google Colab]([paste your Colab share link here])

---

## 1. Introduction

Air pollution is one of Jakarta's most persistent public-health problems. The city regularly records some of the worst air quality in Indonesia, especially during the dry season. Residents, schools, and local governments would benefit from knowing *tomorrow's* air quality in advance, for example to decide whether to limit outdoor activities or issue a health warning.

Air quality is **sequential data**: today's pollution level depends strongly on the days before it, because of weather patterns, traffic cycles, and seasonal effects. This makes it a natural fit for **Recurrent Neural Networks (RNNs)**, which process a sequence step by step while keeping a hidden state as memory.

This project:
- builds a one-day-ahead forecaster for Jakarta's daily **ISPU** (*Indeks Standar Pencemar Udara*, Air Pollution Standard Index);
- compares a **SimpleRNN** and an **LSTM** (Long Short-Term Memory) against two simple baselines;
- evaluates the models with regression metrics and with **health-category accuracy**.

## 2. Case Description

| Item | Description |
|---|---|
| **Problem type** | Univariate time-series forecasting (regression), one step ahead |
| **Input** | ISPU values of the previous **30 days**, plus the day of the year encoded as sine/cosine (season information) |
| **Output** | Predicted ISPU for the **next day** |
| **Models compared** | Persistence baseline, 7-day moving-average baseline, SimpleRNN, LSTM |
| **Success criteria** | Lower MAE/RMSE than the baselines, and correct ISPU health category |

ISPU health categories (Ministry of Environment and Forestry Regulation No. 14/2020):

| ISPU | Category | Meaning |
|---|---|---|
| 0–50 | Baik (Good) | No health effects |
| 51–100 | Sedang (Moderate) | Acceptable, sensitive groups may be affected |
| 101–199 | Tidak Sehat (Unhealthy) | Harmful to humans and sensitive groups |
| 200–299 | Sangat Tidak Sehat (Very Unhealthy) | Health risk for everyone |
| ≥ 300 | Berbahaya (Hazardous) | Serious health risk |

**Why RNN/LSTM?** A normal feedforward network treats each input independently and has no memory. An RNN passes a hidden state hₜ = tanh(Wₓ·xₜ + Wₕ·hₜ₋₁ + b) from one day to the next, so the forecast can use the recent trend. A plain RNN suffers from vanishing gradients on longer sequences. The LSTM adds forget, input, and output gates and a cell state, so useful information from earlier in the 30-day window is kept.

## 3. Data Description

- **Source:** *Air Quality Index in Jakarta (2010–2025)* on Kaggle — `senadu34/air-quality-index-in-jakarta-2010-2021`, originally from **Satu Data Jakarta**.
- **File used:** `ispu_dki_all.csv`: one row per day containing the **highest ISPU** among the 5 monitoring stations (DKI1 Bundaran HI, DKI2 Kelapa Gading, DKI3 Jagakarsa, DKI4 Lubang Buaya, DKI5 Kebon Jeruk).
- **Period:** 1 January 2010 – 28 February 2025 (**5,538 days**, 11 columns)

| Column | Description |
|---|---|
| `tanggal` | Date |
| `stasiun` | Station that recorded the day's highest index |
| `pm25`, `pm10`, `so2`, `co`, `o3`, `no2` | Sub-index of each pollutant (`pm25` only available from 2021) |
| `max` | Daily ISPU = highest sub-index → **target variable** |
| `critical` | Dominant pollutant of the day |
| `categori` | Health category |

**Data quality & preprocessing**
- 4 days are labelled `TIDAK ADA DATA` (no data), with `max = 0` or empty. These were treated as missing values and filled by **linear interpolation**.
- The calendar was checked to be complete (no skipped dates).
- ISPU was scaled to 0–1 with `MinMaxScaler` **fitted on the training set only** (prevents data leakage).
- Sliding windows of 30 days → next-day target.
- **Chronological split** (no shuffling): train 70% (2010-01-31 → 2020-08-11, 3,846 samples), validation 15% (2020-08-12 → 2022-11-20, 831 samples), test 15% (2022-11-21 → 2025-02-28, 831 samples).

**Key findings from EDA**
- Most days are **Sedang** (3,187 days) or **Tidak Sehat** (1,827 days); only 316 days were **Baik**.
- The dominant pollutant is mostly **O3** (2,970 days), followed by **PM2.5** (1,409) and **PM10** (944).
- Clear **seasonality**: October has the highest average ISPU and January the lowest (rainy season washes out pollutants).
- Strong **autocorrelation**: lag-1 = 0.735, lag-7 = 0.543, lag-30 = 0.442. Past values carry real information about the future, which motivates a sequence model.

## 4. Performance Analysis

### Model configuration

| Setting | Value |
|---|---|
| Architecture | Input (30 × 3) → SimpleRNN/LSTM (64 units) → Dropout 0.2 → Dense 32 (ReLU) → Dense 1 |
| Parameters | SimpleRNN: 6,465 · LSTM: 19,521 |
| Loss / optimizer | MSE / Adam (lr = 0.001, halved on plateau) |
| Training | max 100 epochs, batch size 32, early stopping (patience 10, best weights restored) |
| Epochs actually run | SimpleRNN: 68 · LSTM: 54 |

### Results on the test set (Nov 2022 – Feb 2025)

> Numbers below come from one run of the notebook. Re-running in Colab may give slightly different values. Replace them with your own output from the *Summary table* cell.

| Model | MAE ↓ | RMSE ↓ | R² ↑ | Category accuracy ↑ |
|---|---:|---:|---:|---:|
| Persistence (tomorrow = today) | 14.48 | 21.13 | 0.337 | 75.1% |
| 7-day moving average | 13.70 | 20.22 | 0.393 | 77.7% |
| SimpleRNN | 12.86 | 18.50 | 0.492 | 77.7% |
| **LSTM** | **12.74** | **18.21** | **0.507** | **78.9%** |

### Analysis

1. **The LSTM is the best model on every metric.** Compared with the persistence baseline, it reduces RMSE from 21.13 to 18.21 (**−13.8%**) and MAE from 14.48 to 12.74 (**−12%**). R² rises from 0.34 to 0.51. The recurrent models learn more than simply copying yesterday's value.
2. **LSTM vs SimpleRNN: the gap is small** (RMSE 18.21 vs 18.50). The input window is only 30 days, which is short enough that the SimpleRNN's vanishing gradient is not a big problem. The LSTM's gates give a modest but consistent advantage, at the cost of about 3× more parameters.
3. **Typical days are predicted well; sudden spikes are not.** The prediction curve follows the seasonal level and trend closely, but it under-predicts sharp peaks. For example, the September–October 2023 episode peaked at ISPU ≈ 287, while the LSTM predicted only about 170 for that day (its prediction rose to ~200 one day later, after the spike had already entered the input window). Spikes are often caused by external events (fires, wind direction, holidays) that are not in the input data. This is why RMSE is noticeably larger than MAE.
4. **Category confusion:** most errors happen at the Sedang/Tidak Sehat boundary (ISPU ≈ 100). 95 *Tidak Sehat* days were predicted as *Sedang*, and 63 *Sedang* days as *Tidak Sehat*. Because the model tends to under-predict high values, it is slightly **optimistic** on bad days. For a public-health warning system, this is the most important weakness.
5. **Error distribution** is centred near zero (no overall bias) but has a long negative tail, again caused by missed spikes.

### Limitations & future work
- Add **weather features** (rainfall, wind speed and direction, humidity), which are the main drivers of pollution spikes.
- Use the **five stations separately** as a multivariate input instead of only the daily maximum.
- Try **multi-day forecasting** (e.g. 3–7 days ahead), stacked/bidirectional LSTM, GRU, or a Transformer.
- Use a weighted loss or classification head to reduce under-prediction of *Tidak Sehat* days.

## 5. Coding

### How to run
1. Download the dataset from Kaggle and extract `ispu_dki_all.csv`.
2. Open `ISPU_Jakarta_RNN_LSTM.ipynb` in **Google Colab** (File → Upload notebook).
3. In section *2. Load data*, choose `DATA_SOURCE = "upload"` (file picker) or `"drive"` (file in `MyDrive/ispu/`).
4. **Runtime → Run all.** Training takes about 2 minutes on CPU; a GPU is not required.

### Libraries
`pandas`, `numpy`, `matplotlib`, `scikit-learn`, `tensorflow / keras` (all pre-installed in Colab).

### Notebook structure

| Section | Content |
|---|---|
| 1. Setup | Imports, random seeds for reproducibility |
| 2. Load data | Upload or Google Drive |
| 3. Data cleaning | Date parsing, missing-value handling, interpolation |
| 4. EDA | Time-series plot, yearly and monthly averages, categories, autocorrelation |
| 5. Sequence preparation | Seasonal features, chronological split, scaling, 30-day windows |
| 6. Build models | SimpleRNN and LSTM with identical structure |
| 7. Training | Early stopping, learning curves |
| 8. Evaluation | Baselines, MAE/RMSE/R²/category accuracy, plots, confusion matrix |
| 9. Forecast | Next-day prediction from the latest 30 days |
| 10. Conclusion | Discussion |

### Key code

**Sliding windows** (past 30 days → next day):
```python
def make_windows(start, end):
    X, y = [], []
    for t in range(max(start, WINDOW), end):
        X.append(features[t - WINDOW:t])   # 30 days × 3 features
        y.append(ispu_scaled[t])           # ISPU on the next day
    return np.array(X), np.array(y)
```

**Model** (the only difference between the two models is the recurrent layer):
```python
def build_model(kind="lstm", units=64):
    rnn_layer = layers.LSTM(units) if kind == "lstm" else layers.SimpleRNN(units)
    model = models.Sequential([
        layers.Input(shape=(WINDOW, features.shape[1])),
        rnn_layer,
        layers.Dropout(0.2),
        layers.Dense(32, activation="relu"),
        layers.Dense(1),
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="mse", metrics=["mae"])
    return model
```

**Training with early stopping:**
```python
cb = [callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True),
      callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5)]
model.fit(X_train, y_train, validation_data=(X_val, y_val),
          epochs=100, batch_size=32, callbacks=cb)
```

### Repository structure
```
├── README.md                     # this documentation
├── ISPU_Jakarta_RNN_LSTM.ipynb   # full code (Colab)
└── data/ispu_dki_all.csv         # optional: dataset copy (cite the Kaggle source)
```

## References
- Kaggle dataset: *Air Quality Index in Jakarta (2010–2025)*, senadu34, based on Satu Data Jakarta.
- Peraturan Menteri LHK No. P.14/2020 tentang Indeks Standar Pencemar Udara.
- Hochreiter, S. & Schmidhuber, J. (1997). Long Short-Term Memory. *Neural Computation*, 9(8).
