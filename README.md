# Futures Trading Volume Monitor with BigQuery ML

> Forecasting the hourly trading volume of S&P 500, Nasdaq-100 and Bitcoin futures with SQL and ARIMA_PLUS on Google BigQuery.

![Google BigQuery](https://img.shields.io/badge/Google%20BigQuery-669DF6?logo=googlebigquery&logoColor=white)
![BigQuery ML](https://img.shields.io/badge/BigQuery%20ML-ARIMA__PLUS-4285F4)
![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-3F4F75?logo=plotly&logoColor=white)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mcvelcarrera
/trade-data-analysis/blob/main/Big_Data_Project.ipynb)

---

## Overview

This project builds an end-to-end analytics workflow on **Google BigQuery** to explore a financial firm's trade log and forecast the **hourly number of futures contracts traded per product**.

The forecasting model is an **ARIMA_PLUS** time-series model trained directly in **BigQuery ML**. Data preparation, training, evaluation and forecasting all run in SQL, next to the data, with no need to export it.

In production, the model would be retrained as new trades arrive. That would give the firm a near-real-time view of expected trading activity, which supports:

- **Liquidity provision:** anticipating how much volume each product will need to absorb.
- **Trade planning:** scheduling execution and operational resources around expected activity peaks.

---

## Dataset

**Source:** `bigquery-public-data.cymbal_investments.trade_capture_report`

This is a **simulated** trade log from a fictional firm, Cymbal Investments. Its schema follows the FIX protocol's Trade Capture Report message.

| Attribute | Value |
|---|---|
| Trades | 1,222,562 |
| Period | 18 May 2020 – 23 Nov 2020 (UTC) |
| Products | 13 futures contracts on 3 underlyings |
| Nested fields | `Sides` (trade direction and order ID) and `PartyIDs` (counterparties) |

### Contracts

Each symbol is built as **root + month code + year digit**, following the CME convention:
- **Month codes:** K = May, M = Jun, N = Jul, Q = Aug, U = Sep, V = Oct, Z = Dec
- **Year digit:** 0 = 2020

| Underlying | Root | Contracts |
|---|---|---|
| S&P 500 index | ES | ESM0, ESU0, ESZ0 |
| Nasdaq-100 index | NQ | NQM0, NQU0, NQZ0 |
| Bitcoin | BTC | BTCK0, BTCM0, BTCN0, BTCQ0, BTCU0, BTCV0, BTCZ0 |

**Main columns used:** `Symbol`, `TransactTime`, `Quantity`, `LastPx`, `StrikePrice`, `OrderID`, `TradeReportID`, `Sides.Side`.

---

## Workflow

```mermaid
flowchart LR
    A[Public dataset<br/>cymbal_investments] --> B[SQL exploration<br/>and data quality]
    B --> C[Descriptive and risk analysis<br/>VWAP, returns, volatility]
    B --> D[Hourly volume series<br/>per contract]
    D --> E[ARIMA_PLUS model<br/>BigQuery ML]
    E --> F[Evaluation<br/>in-sample fit, hold-out<br/>and naive baseline]
    E --> G[24-hour forecast<br/>ML.FORECAST]
    G --> H[Charts of the active contracts<br/>Plotly + matplotlib]
```

1. **Exploration and data quality:** date range, row counts, null checks, duplicate IDs, non-positive prices, and checks on `Quantity` and `MaturityDate`.
2. **Descriptive analysis:** activity by month (also normalized per day, because May and November are incomplete), contract, weekday and hour, plus the long vs. short split (unnesting the `Sides` field).
3. **Price and risk:** daily VWAP per contract, daily returns and return volatility. Volatility is annualized with 365 days for Bitcoin, which also trades on weekends, and 252 trading days for the equity-index futures.
4. **Forecasting:** trades are aggregated into hourly volume series per contract. A single ARIMA_PLUS model with `TIME_SERIES_ID_COL = 'Symbol'` fits all 13 series at once.
5. **Evaluation:**
   - In-sample fit: ARIMA order, detected seasonality and AIC.
   - Out-of-sample hold-out on the last 24 hours of each contract: MAE, RMSE, MAPE and sMAPE.
   - Comparison against a seasonal-naive baseline (same hour on the last day with data), evaluated on the same hold-out hours.
6. **Forecast and visualization:** 24-hour forecast for the contracts still active at the end of the sample (ESZ0, NQZ0 and BTCZ0), with 90% prediction intervals bounded at zero. It is shown in an interactive Plotly chart with a contract selector and in a static matplotlib version.

### Model definition

```sql
CREATE OR REPLACE MODEL `cymbal_forecast_models.trade_volume_forecast`
OPTIONS(
  MODEL_TYPE = 'ARIMA_PLUS',
  TIME_SERIES_TIMESTAMP_COL = 'time_hour',
  TIME_SERIES_DATA_COL = 'total_quantity',
  TIME_SERIES_ID_COL = 'Symbol',
  DATA_FREQUENCY = 'HOURLY',
  HORIZON = 24
) AS
SELECT
  TIMESTAMP_TRUNC(TransactTime, HOUR) AS time_hour,
  Symbol,
  SUM(Quantity) AS total_quantity
FROM `bigquery-public-data.cymbal_investments.trade_capture_report`
GROUP BY time_hour, Symbol;
```

---

## Key Findings

### Data quality
- There are no nulls in the key fields and no zero or negative prices.
- 9 `OrderID`s appear twice in the log.
- `Quantity` is always 1, so hourly volume equals the number of trades and the daily VWAP equals the simple average price.
- `MaturityDate` is always one minute after `TransactTime`, so the contract expiry is taken from the symbol instead.

### Trading activity
- Equity-index futures account for about **69% of all trades**. NQU0 alone represents 17%.
- No single Bitcoin contract exceeds 5.7% of trades.
- **August 2020** was the busiest month, with 229,273 trades. May and November are only partially covered by the sample, so the notebook also compares months by trades per day.
- **63.7%** of trades are LONG and 36.3% are SHORT.
- The busiest weekday–hour slots (UTC) are concentrated on Thursdays. However, the differences between the top slots are small (about 1.5%).

### Price and risk
- Bitcoin contracts are clearly the most volatile. Their daily return volatility ranges from **1.5% to 2.5%**, against **0.7% to 1.2%** for S&P 500 and Nasdaq-100 futures.
- The highest daily VWAPs belong to BTCZ0 in late November 2020 (around 18,700). This is consistent with the Bitcoin rally at the end of 2020.

### Forecasting
- ARIMA_PLUS detected **daily seasonality in 11 of the 13 series** and no drift. The selected models are mostly simple, such as ARIMA(0,1,1) and ARIMA(1,0,1).
- On the 24-hour hold-out, the average error across contracts is a **MAE of 18.1 contracts per hour** and an **sMAPE of 24.1%**.

| Hold-out result | Contract | MAE (contracts/hour) | sMAPE |
|---|---|---|---|
| Best among active contracts | **ESZ0** | 1.13 | 1.24% |
| Worst overall | **BTCU0** | 54.61 | 71.02% |

- MAPE becomes unstable for contracts close to expiry, because their real volume approaches zero. For example, BTCV0 has a MAPE of 570% but an sMAPE of only 23.8%. For this reason, sMAPE is used to compare contracts.
- Prediction intervals are wider for Bitcoin contracts, which is consistent with their higher forecast errors.
- ARIMA beats the naive baseline in 9 of the 13 contracts, but the average improvement is small (MAE of 18.14 vs. 18.40, sMAPE of 24.1% vs. 24.8%). For ESZ0 the naive forecast is actually better (MAE of 0.79 vs. 1.13), so the model only adds a modest gain over repeating the previous day's volume


![24-hour ARIMA_PLUS forecast of the active contracts](images/forecast_active_contracts.png)

---

## Tech Stack

- **Google BigQuery** (GoogleSQL)
- **BigQuery ML:** ARIMA_PLUS
- **Python:** `google-cloud-bigquery`, `pandas`, `plotly`, `matplotlib`
- **Google Colab**

### SQL techniques demonstrated

| Area | Techniques |
|---|---|
| Aggregation | `GROUP BY`, `HAVING`, `COUNTIF`, `COUNT(DISTINCT ...)` |
| Conditional logic | `CASE WHEN` |
| Window functions | `LAG() OVER (PARTITION BY ...)`, `SUM() OVER ()`, `MAX() OVER (PARTITION BY ...)` |
| Nested and repeated data | `UNNEST` |
| Query structure | Common table expressions (`WITH`) |
| Time functions | `EXTRACT`, `DATE`, `TIMESTAMP_TRUNC`, `TIMESTAMP_SUB`, `TIMESTAMP_DIFF` |
| BigQuery ML | `CREATE MODEL`, `ML.EVALUATE`, `ML.FORECAST` |

---

## Repository Structure

```
.
├── Big_Data_Project.ipynb   # Full analysis: SQL queries, ARIMA_PLUS model, evaluation and charts
├── images/
│   └── forecast_active_contracts.png   # Static forecast chart (created by the notebook)
└── README.md
```

---

## How to Run

### Prerequisites
- A Google Cloud project with **billing enabled**.
- The **BigQuery API** enabled for that project.

### Steps
1. Open the notebook in Google Colab using the badge at the top of this README.
2. Set `project_id` in the first code cells to your own project ID.
3. Run all cells. The notebook creates a `cymbal_forecast_models` dataset in the **US** multi-region (the same location as the public dataset) to store the models. The dataset has a default expiration of 30 days, so the models are deleted automatically after that. Training the ARIMA_PLUS models takes a few minutes.

> **Note:** Running the notebook incurs BigQuery query and BigQuery ML charges on your project. Check Google Cloud's current pricing before running it.

---

## Limitations

- **Simulated data:** the results describe a synthetic trade log, not real market behavior.
- **UTC timestamps:** all times are in UTC, not exchange local time.
- **Partial months:** May and November 2020 are only partially covered by the sample.
- **Single test window:** the hold-out evaluation uses one 24-hour window per contract, so the error estimates are based on a small sample.
- **Expired contracts:** the model still forecasts contracts that had already expired. These forecasts are not meaningful, so the charts only show the active contracts (ESZ0, NQZ0 and BTCZ0).

---

## Future Work

- **Robust evaluation:** use rolling-origin backtesting instead of a single hold-out window.
- **Exogenous drivers:** add variables such as realized volatility or day of week with `ARIMA_PLUS_XREG`.
- **Production pipeline:**
  - Daily retraining with BigQuery scheduled queries.
  - A Looker Studio dashboard.
  - Alerts when actual volume falls outside the 90% prediction interval.

---
*This is an academic project and does not constitute investment advice.*
