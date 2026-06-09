# Financial Analysis and Real-Time Series Forecasting Using RNN

## Project Description

This project performs an end-to-end financial analysis and stock price forecasting on **Apple Inc. (AAPL)** using a **Recurrent Neural Network (RNN)**. The historical stock data is sourced directly from **Yahoo Finance** via the `yfinance` Python library, covering a period from **January 1, 2016 to June 1, 2026** — providing over a decade of market data for robust model training and evaluation.

The core objective is to leverage deep learning (specifically SimpleRNN) to learn temporal patterns in Apple's closing prices and forecast the next **30 days** of stock prices. The project covers the complete machine learning pipeline: data acquisition, preprocessing, model building, training with early stopping, evaluation using RMSE, and future forecasting through an autoregressive prediction loop.

---

## Key Steps Performed

### 1. Data Acquisition from Yahoo Finance
- Used the `yfinance` library to download **AAPL** (Apple Inc.) stock data from `2016-01-01` to `2026-06-01`.
- Extracted the **Close** price column as the primary feature for time series forecasting.

### 2. Exploratory Data Visualization
- Plotted the full historical closing price of Apple stock to visualize long-term trends and price movement over time.

### 3. Data Preprocessing & Normalization
- Applied **MinMaxScaler** from `sklearn` to normalize the closing prices to a `[0, 1]` range, which is essential for stable and efficient RNN training.

### 4. Sequence Dataset Creation
- Implemented a custom `create_dataset()` function with a **time step (lookback window) of 60 days**, converting the time series into supervised learning sequences.
- Each input sample (`X`) is a sequence of 60 consecutive closing prices, and the target (`y`) is the price on the 61st day.

### 5. Train-Test Split
- Split the dataset into **80% training** and **20% testing** sets while maintaining temporal order (no shuffling) to preserve sequence integrity.

### 6. Data Reshaping for RNN
- Reshaped input arrays to the required 3D format: `(samples, time_steps, features)` — i.e., `(n, 60, 1)` — as required by the Keras RNN layer.

### 7. RNN Model Architecture
- Built a `Sequential` model using **Keras/TensorFlow** with the following architecture:
  - `SimpleRNN` layer with **50 units** and `tanh` activation, taking input shape `(60, 1)`
  - `Dense` output layer with **1 unit** for single-value price prediction
- Compiled with the **Adam** optimizer and **Mean Squared Error (MSE)** loss function.

### 8. Model Training with Early Stopping
- Trained the model for up to **30 epochs** with a **batch size of 32**.
- Incorporated an **EarlyStopping** callback (patience = 10, monitoring `val_loss`) to prevent overfitting and restore the best model weights automatically.

### 9. Training History Visualization
- Plotted **training vs. validation loss** curves over epochs to assess model convergence and detect overfitting.

### 10. Model Evaluation
- Generated predictions on the test set and **inverse-transformed** both predictions and actual values back to the original price scale.
- Computed **Root Mean Squared Error (RMSE)** as the primary evaluation metric to quantify prediction accuracy.
- Plotted **Actual vs. Predicted** closing prices for visual comparison of model performance.

### 11. Future Price Forecasting (Next 30 Days)
- Implemented an **autoregressive forecasting loop** where the model iteratively predicts one day at a time and feeds the prediction back as input for the next step.
- Used the last 60 days of available data as the initial seed sequence.
- Inverse-transformed the forecasted values and plotted the **30-day future price forecast** for Apple stock.

---

## Technologies & Libraries Used

| Category | Tools / Libraries |
|---|---|
| Data Acquisition | `yfinance` |
| Data Manipulation | `pandas`, `numpy` |
| Visualization | `matplotlib`, `seaborn` |
| Preprocessing | `sklearn.preprocessing.MinMaxScaler` |
| Evaluation | `sklearn.metrics.mean_squared_error` |
| Deep Learning | `TensorFlow`, `Keras` (`Sequential`, `SimpleRNN`, `Dense`, `EarlyStopping`) |

---

## Model Summary

```
Model: Sequential
_________________________________________________________________
Layer (Type)          Output Shape         Parameters
=================================================================
SimpleRNN             (None, 50)           2,600
Dense                 (None, 1)            51
=================================================================
Total params: 2,651
Trainable params: 2,651
```

---

## Data Source

> **Yahoo Finance** — Historical AAPL stock data retrieved via the `yfinance` Python API.
> Ticker: `AAPL` | Period: `2016-01-01` to `2026-06-01`

---

## Results

- **Metric Used:** Root Mean Squared Error (RMSE)
- **Forecast Horizon:** 30 days into the future
- The model captures the general trend of Apple's stock price movement, with actual vs. predicted plots showing strong alignment on the test set.
- The 30-day forecast is generated autoregressively, projecting plausible near-term price trajectories based on learned patterns.

---

## Project Workflow Diagram

```
Yahoo Finance (AAPL Data)
        │
        ▼
  Data Preprocessing
  (Close Price → MinMaxScaler)
        │
        ▼
  Sequence Generation
  (60-day lookback window)
        │
        ▼
  Train / Test Split (80/20)
        │
        ▼
  RNN Model Training
  (SimpleRNN + EarlyStopping)
        │
        ▼
  Evaluation (RMSE + Plot)
        │
        ▼
  30-Day Future Forecast
  (Autoregressive Loop)
```

---

*Project built with Python | TensorFlow/Keras | Yahoo Finance Data*
*Arvind Kumar MBA Business Analytics**
Chandigarh University Uttar Pradesh
