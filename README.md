# S&P 500 Volatility Forecasting with LSTM and GARCH Baseline

## 1. Project title
**Forecasting Next-Day S&P 500 Volatility Using an LSTM Neural Network with GARCH Baseline Comparison**

---

## 2. Project objective
This project studies whether a recurrent neural network, specifically a Long Short-Term Memory (LSTM) model, can improve next-day volatility forecasting for the S&P 500 relative to a classical econometric benchmark.

The core task is a **supervised time-series forecasting problem**:
- use historical S&P 500 information up to day \(t\)
- predict **next-day realised volatility** \(\sigma_{t+1}\)
- compare forecasts from:
  - a **GARCH(1,1)** baseline model
  - an **LSTM** neural network model

The final evaluation is conducted on a **held-out out-of-sample test set** using:
- Mean Squared Error (MSE)
- QLIKE loss
- Pearson correlation coefficient between forecast and realised volatility

---

## 3. Why this project fits the coursework
This topic matches the report brief because the coursework requires:
- a **finance application of a neural network model**
- a **clear mathematical methodology**
- a **baseline comparator**
- **results with validation and error analysis**
- a **discussion of limitations and interpretation** fileciteturn4file0L1-L20
- and a short explanation of dataset, train/validation/test split, metrics, and key findings in the video. fileciteturn4file0L20-L37

This project satisfies those requirements by using:
- **LSTM** as the neural network model
- **GARCH(1,1)** as the baseline model
- **financial volatility forecasting** as the application
- **test-set out-of-sample metrics** for validation

---

## 4. Research question
**Can an LSTM model forecast next-day S&P 500 realised volatility more accurately than a GARCH(1,1) model?**

Sub-questions:
1. Does the LSTM produce lower forecast error than GARCH according to MSE?
2. Does the LSTM produce lower forecast error than GARCH according to QLIKE?
3. Does the LSTM better track volatility trends, measured by Pearson correlation with realised volatility?

---

## 5. Data
### 5.1 Data source
Use daily S&P 500 index data, for example:
- Yahoo Finance ticker: `^GSPC`

Recommended fields:
- Date
- Open
- High
- Low
- Close
- Adjusted Close (if available)
- Volume

### 5.2 Sample period
A reasonable starting period is:
- **2010-01-01 to latest available date**

This gives enough data to cover:
- calm periods
- COVID turbulence
- high inflation / rate-hike period
- more recent market regimes

### 5.3 Return construction
Let \(P_t\) denote the closing price on day \(t\). The daily log return is:

\[
r_t = \log\left(\frac{P_t}{P_{t-1}}\right)
\]

---

## 6. Defining the volatility target
### 6.1 Realised volatility
Volatility is not directly observed from prices, so we construct a realised volatility proxy from returns.

For a rolling window of size \(m\), the annualised realised volatility is:

\[
\sigma_t^{(RV)} = \sqrt{252}\, \text{Std}(r_{t-m+1}, \dots, r_t)
\]

A standard choice is \(m=21\) trading days.

### 6.2 Forecasting target
Because the project is about **next-day volatility prediction**, define the label as:

\[
y_t = \sigma_{t+1}^{(RV)}
\]

That means features observed up to day \(t\) are used to predict the next day’s realised volatility estimate.

### 6.3 Practical note
For simplicity and interpretability, the project can use:
- **21-day rolling realised volatility**, shifted by one day forward

So in code:
- compute returns
- compute rolling volatility
- shift target by `-1`

---

## 7. Baseline model: GARCH(1,1)
### 7.1 Motivation
GARCH models are widely used in finance because they capture:
- volatility clustering
- time-varying conditional variance
- persistence in volatility dynamics

Thus GARCH is a natural baseline for volatility forecasting.

### 7.2 Model specification
Assume returns satisfy:

\[
r_t = \mu + \epsilon_t
\]

where

\[
\epsilon_t = \sigma_t z_t, \qquad z_t \sim \mathcal{N}(0,1)
\]

The GARCH(1,1) conditional variance evolves as:

\[
\sigma_t^2 = \omega + \alpha \epsilon_{t-1}^2 + \beta \sigma_{t-1}^2
\]

with constraints:
- \(\omega > 0\)
- \(\alpha \ge 0\)
- \(\beta \ge 0\)
- usually \(\alpha + \beta < 1\) for covariance stationarity

### 7.3 Forecast
The one-step-ahead forecast is:

\[
\hat{\sigma}_{t+1|t}^2 = \omega + \alpha \epsilon_t^2 + \beta \sigma_t^2
\]

Then the forecasted volatility is:

\[
\hat{\sigma}_{t+1|t} = \sqrt{\hat{\sigma}_{t+1|t}^2}
\]

### 7.4 Why it is the baseline
It is simple, interpretable, financially standard, and gives a strong comparison point against a neural network.

---

## 8. Main model: LSTM neural network
### 8.1 Motivation
Volatility is persistent and depends on historical sequences. LSTMs are well suited to sequence modelling because they can learn temporal dependence and nonlinear relationships in time series.

### 8.2 Input sequence
Construct an input sequence of length \(L\), for example 20 or 30 trading days.

For each time step, features may include:
- log return \(r_t\)
- absolute return \(|r_t|\)
- squared return \(r_t^2\)
- lagged realised volatility
- rolling mean of returns
- rolling standard deviation
- volume change (optional)

The input at time \(t\) is a matrix:

\[
X_t \in \mathbb{R}^{L \times d}
\]

where:
- \(L\) = sequence length
- \(d\) = number of features

### 8.3 LSTM equations
At each step \(t\), given input \(x_t\), previous hidden state \(h_{t-1}\), and previous cell state \(c_{t-1}\):

Forget gate:

\[
f_t = \sigma(W_f [h_{t-1}, x_t] + b_f)
\]

Input gate:

\[
i_t = \sigma(W_i [h_{t-1}, x_t] + b_i)
\]

Candidate cell state:

\[
\tilde{c}_t = \tanh(W_c [h_{t-1}, x_t] + b_c)
\]

Cell update:

\[
c_t = f_t \odot c_{t-1} + i_t \odot \tilde{c}_t
\]

Output gate:

\[
o_t = \sigma(W_o [h_{t-1}, x_t] + b_o)
\]

Hidden state:

\[
h_t = o_t \odot \tanh(c_t)
\]

Final prediction:

\[
\hat{y}_t = W_y h_t + b_y
\]

where \(\hat{y}_t\) is the predicted next-day volatility.

### 8.4 Loss function for training
Train the LSTM by minimising Mean Squared Error on the training set:

\[
\mathcal{L}_{\text{MSE}} = \frac{1}{N} \sum_{t=1}^{N} (y_t - \hat{y}_t)^2
\]

Optimiser:
- Adam

Possible hyperparameters:
- sequence length: 20 or 30
- hidden size: 32 or 64
- number of LSTM layers: 1 or 2
- dropout: 0.0 to 0.2
- batch size: 32 or 64
- learning rate: 1e-3
- epochs: 30 to 100 with early stopping

---

## 9. Experimental design
### 9.1 Chronological split
Because this is time-series data, do **not** shuffle randomly.

Use a chronological split such as:
- **Training set**: 70%
- **Validation set**: 15%
- **Test set**: 15%

The test set must be fully held out and not used for model fitting or tuning.

### 9.2 Standardisation
Fit scalers using **training data only**, then transform validation and test data with the same scaler.

### 9.3 Out-of-sample testing
The final reported metrics must come from the **test set**, since the brief asks for a clear experimental design and out-of-sample interpretation of results. fileciteturn4file0L20-L37

---

## 10. Evaluation metrics
The project compares forecasted volatility \(\hat{\sigma}_t\) with realised volatility \(\sigma_t\) on the test set.

### 10.1 Mean Squared Error (MSE)

\[
\text{MSE} = \frac{1}{N} \sum_{t=1}^{N} (\sigma_t - \hat{\sigma}_t)^2
\]

Interpretation:
- lower MSE means more accurate forecasts in squared-error sense

### 10.2 QLIKE loss
QLIKE is commonly used for volatility forecast evaluation because it penalises volatility forecast errors in a way that is robust and meaningful for variance prediction.

Using realised variance \(RV_t\) and forecasted variance \(\hat{h}_t\):

\[
\text{QLIKE} = \frac{1}{N} \sum_{t=1}^{N} \left( \log(\hat{h}_t) + \frac{RV_t}{\hat{h}_t} \right)
\]

If the project works directly with volatility rather than variance, convert as:
- \(RV_t = \sigma_t^2\)
- \(\hat{h}_t = \hat{\sigma}_t^2\)

Interpretation:
- lower QLIKE indicates better volatility forecast quality
- especially suitable for conditional variance models

### 10.3 Pearson correlation coefficient
To measure trend-following ability, compute the Pearson correlation between forecasted and realised volatility:

\[
\rho = \frac{\sum_{t=1}^{N}(\hat{\sigma}_t - \bar{\hat{\sigma}})(\sigma_t - \bar{\sigma})}{\sqrt{\sum_{t=1}^{N}(\hat{\sigma}_t - \bar{\hat{\sigma}})^2}\sqrt{\sum_{t=1}^{N}(\sigma_t - \bar{\sigma})^2}}
\]

Interpretation:
- higher Pearson correlation means the model better follows volatility movements and turning points
- this is useful even when scale errors remain

---

## 11. Hypothesis
A possible hypothesis for the report:

> The LSTM model will outperform GARCH(1,1) in forecasting next-day S&P 500 volatility because it can learn nonlinear temporal dependencies from sequences of market features, whereas GARCH uses a more restrictive variance recursion.

---

## 12. Step-by-step coding plan

### Step 1. Set up project structure
Recommended folder structure:

```text
sp500_vol_project/
│
├── README.md
├── requirements.txt
├── data/
│   ├── raw/
│   └── processed/
├── notebooks/
├── src/
│   ├── data_loader.py
│   ├── features.py
│   ├── garch_model.py
│   ├── lstm_dataset.py
│   ├── lstm_model.py
│   ├── train_lstm.py
│   ├── metrics.py
│   ├── evaluate.py
│   └── utils.py
├── outputs/
│   ├── figures/
│   ├── tables/
│   └── models/
└── main.py
```

### Step 2. Download data
Tasks:
- download S&P 500 daily data from Yahoo Finance
- save raw CSV
- inspect missing values
- keep adjusted close or close consistently

### Step 3. Construct returns and volatility target
Tasks:
- compute log returns
- compute realised volatility using rolling window
- shift the volatility series by one day to create next-day target
- remove initial missing rows from rolling windows

### Step 4. Feature engineering
Candidate features:
- lagged returns
- absolute returns
- squared returns
- lagged realised volatility
- moving average of returns
- rolling std of returns
- rolling average volume
- high-low range (optional)

### Step 5. Split train/validation/test sets chronologically
Tasks:
- choose split dates or ratios
- fit normalisation only on training data
- transform validation/test using training scaler

### Step 6. Build GARCH baseline
Tasks:
- fit GARCH(1,1) on training returns
- produce rolling or recursive one-step-ahead forecasts on validation and test periods
- convert forecast variance to forecast volatility
- align forecast dates with realised volatility target

### Step 7. Build LSTM dataset
Tasks:
- choose sequence length \(L\)
- construct supervised samples of shape `(sequence_length, num_features)`
- target is next-day realised volatility

### Step 8. Build LSTM model in PyTorch
Model suggestion:
- 1 LSTM layer
- hidden dimension 32 or 64
- linear output layer
- output one scalar forecast per sequence

### Step 9. Train the LSTM
Tasks:
- use MSE loss
- use Adam optimiser
- monitor validation loss
- use early stopping
- save best model weights

### Step 10. Evaluate both models on test set
Tasks:
- compute MSE
- compute QLIKE
- compute Pearson correlation
- produce a comparison table

### Step 11. Create figures
Recommended figures:
1. S&P 500 price over time
2. Log returns over time
3. Realised volatility over time
4. Test-period plot: realised volatility vs GARCH forecast vs LSTM forecast
5. Training/validation loss curve for the LSTM

### Step 12. Write interpretation
Tasks:
- explain whether LSTM beats GARCH on each metric
- discuss whether improved correlation means better trend tracking
- discuss where each model fails, e.g. volatility spikes

---

## 13. Suggested implementation details
### 13.1 Realised volatility window
Start with:
- `window = 21`

### 13.2 Sequence length for LSTM
Start with:
- `seq_len = 20`

### 13.3 Recommended first model setup
- one LSTM layer
- hidden size = 64
- dropout = 0.0
- linear output layer
- Adam optimiser
- learning rate = 0.001
- batch size = 32
- 50 epochs with early stopping

This keeps the model small enough for the coursework and easier to explain in the report.

---

## 14. Methodology section draft for the written report
You can adapt the following directly into the report.

### 14.1 Methodology draft
This project investigates next-day S&P 500 volatility forecasting using a Long Short-Term Memory (LSTM) neural network and compares its performance against a GARCH(1,1) baseline. Let \(P_t\) denote the daily closing price of the S&P 500 index, and let log returns be defined as \(r_t = \log(P_t/P_{t-1})\). Realised volatility is constructed from rolling historical returns and is used as the prediction target. Specifically, annualised realised volatility is computed as the rolling standard deviation of returns over a fixed window, and the next-day volatility target is defined as the one-day-ahead shifted realised volatility series.

The baseline model is a GARCH(1,1) process, where returns are modelled as \(r_t = \mu + \epsilon_t\), with \(\epsilon_t = \sigma_t z_t\) and \(z_t \sim \mathcal{N}(0,1)\). The conditional variance follows the recursion \(\sigma_t^2 = \omega + \alpha \epsilon_{t-1}^2 + \beta \sigma_{t-1}^2\). This specification captures volatility clustering and persistence, making it a natural benchmark for financial volatility forecasting.

The main model is an LSTM neural network trained on sequential market features. For each date, the model receives a window of lagged observations including returns and volatility-related predictors, and outputs a scalar estimate of next-day realised volatility. The LSTM updates its hidden and cell states using gated operations, allowing the model to retain long-range temporal information and learn nonlinear dependencies in financial time series. The network is trained by minimising mean squared error over the training set using the Adam optimiser.

The dataset is split chronologically into training, validation, and test sets to preserve time dependence and avoid look-ahead bias. Hyperparameters are selected on the validation set only. Final model comparison is conducted on the held-out test set using Mean Squared Error (MSE), QLIKE loss, and the Pearson correlation coefficient between forecasted and realised volatility. MSE measures squared forecast error, QLIKE evaluates the quality of variance forecasts, and Pearson correlation assesses how closely each model tracks the direction and trend of volatility movements.

---

## 15. Results section plan
Your results section should include:

### Table 1. Summary statistics
- mean return
- std return
- skewness
- kurtosis
- mean realised volatility

### Table 2. Main forecasting results on test set
Columns:
- Model
- MSE
- QLIKE
- Pearson correlation

Rows:
- GARCH(1,1)
- LSTM

### Figure 1
- realised volatility over time

### Figure 2
- test period forecasts: realised vs GARCH vs LSTM

### Figure 3
- LSTM training and validation loss curve

### Error analysis points
Discuss:
- which model handles spikes better
- whether one model lags turning points
- whether one model systematically underpredicts or overpredicts high volatility

This matches the report requirement for detailed results presentation, comparison with a baseline, and statistical validation with performance measures and error analysis. fileciteturn4file0L13-L18

---

## 16. Discussion section plan
In the discussion section, address:
1. Why the LSTM did or did not outperform GARCH
2. Whether nonlinear sequence learning added value
3. Whether results were robust across market regimes
4. What assumptions are restrictive
5. Main limitations:
   - realised volatility is a proxy, not latent true volatility
   - daily data may be too low-frequency
   - limited feature set
   - possible overfitting in neural networks
   - GARCH specification may be too simple
6. Future work:
   - GRU / Transformer comparison
   - EGARCH or GJR-GARCH baseline
   - VIX as an additional feature
   - multi-horizon volatility forecasting

This directly supports the brief’s requirement for critical interpretation, limitations, and future perspectives. fileciteturn4file0L16-L18

---

## 17. Suggested files to implement next
1. `src/data_loader.py`
2. `src/features.py`
3. `src/garch_model.py`
4. `src/lstm_dataset.py`
5. `src/lstm_model.py`
6. `src/train_lstm.py`
7. `src/metrics.py`
8. `src/evaluate.py`
9. `main.py`

---

## 18. Minimal requirements.txt
```text
numpy
pandas
matplotlib
scikit-learn
yfinance
torch
arch
scipy
```

---

## 19. Final deliverables
To complete the coursework submission, prepare:
1. **Written report** in PDF, maximum 5 pages
2. **1-minute video presentation**
3. **Code zip file** for transparency and reproducibility fileciteturn4file3L20-L31

---

## 20. Immediate next actions
1. Download S&P 500 daily data
2. Build realised volatility target
3. Implement GARCH baseline
4. Build LSTM dataset and model
5. Train using validation split
6. Evaluate on test set with MSE, QLIKE, and Pearson correlation
7. Create result plots and report tables

