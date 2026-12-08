# Profit Forecasting with ARIMA, SARIMA and LSTM

A comparison of two statistical models (ARIMA, SARIMA) and one deep learning model (LSTM) for forecasting **monthly profit** from 2 million sales transactions.

This is an academic mini project that **reproduces the method of a published study** on a different, larger dataset. The original paper found LSTM performed best. On this dataset, **SARIMA performed best**.

| | |
|---|---|
| **Data** | 2,000,000 sales records → 129 monthly profit totals (Jan 2010 – Sep 2020) |
| **Models** | ARIMA(2,1,2), SARIMA(2,1,4)(0,1,1)<sub>12</sub>, LSTM (100 units, 12-month window) |
| **Best result** | SARIMA: **1.31% MAPE** on a 14-month hold-out test set |
| **Stack** | Python, Pandas, NumPy, Statsmodels, TensorFlow/Keras, Scikit-learn, Matplotlib, Seaborn |
| **Notebook** | [`fixed9sem.ipynb`](fixed9sem.ipynb) (built and run in Google Colab) |

---

## Based on

U. M. Sirisha, M. C. Belavagi and G. Attigeri, "Profit Prediction Using ARIMA, SARIMA and LSTM Models in Time Series Forecasting: A Comparison," *IEEE Access*, vol. 10, pp. 124715–124727, 2022. doi: [10.1109/ACCESS.2022.3224938](https://doi.org/10.1109/ACCESS.2022.3224938)

I followed the paper's workflow (stationarity tests, ACF/PACF-based parameter selection, the three model families, five-year forecasts), implemented it myself in Python, and applied it to a different public dataset.

---

## Dataset

**2m Sales Records** from Excel BI Analytics ([download link](https://excelbianalytics.com/wp/wp-content/uploads/2020/09/2m-Sales-Records.zip)). This is a public sample dataset with 2,000,000 orders and 14 columns, including Region, Country, Item Type, Order Date, Units Sold, Unit Price, Unit Cost and Total Profit.

Only **Order Date** and **Total Profit** are used. The dataset isn't included in this repository because of its size.

---

## Method

1. **Load and clean.** Dropped rows with a missing order date or profit, and converted dates to `datetime`.
2. **Aggregate.** Summed profit per day, then per month with `resample("M").sum()`, giving 129 monthly values.
3. **Handle the last month.** September 2020 was far lower than every other month. The notebook replaced it with the average of July and August 2020. See [Known limitations](#known-limitations) for why this month is low.
4. **Explore.** Plotted yearly and monthly profit, a correlation heatmap, distributions and 24-month rolling mean and standard deviation.
5. **Test stationarity.** Ran ADF and KPSS hypothesis tests before and after a log transform, first differencing and 12-month seasonal differencing. After differencing, the ADF test rejected non-stationarity (statistic −9.00, p < 0.001).
6. **Choose model orders.** Read ACF and PACF plots of the differenced series to pick ARIMA(2,1,2) and SARIMA(2,1,4)(0,1,1)<sub>12</sub>. Both are fitted on the original series, with differencing handled inside the model.
7. **Split the data in time order:**

   | Split | Months | Period |
   |---|---|---|
   | Train | 103 | Jan 2010 – Jul 2018 |
   | Validation | 12 | Aug 2018 – Jul 2019 |
   | Test | 14 | Aug 2019 – Sep 2020 |

   ARIMA and SARIMA are fitted on train + validation (115 months). The LSTM trains on the training months and uses the validation months to monitor loss.
8. **Build the LSTM.** Min-max scaling, 12-month sliding windows predicting the next month, one LSTM layer (100 units) plus a Dense output, Adam optimiser, MSE loss, 25 epochs, batch size 16. Random seeds are fixed at 42.
9. **Evaluate** each model on the 14 test months with RMSE, MAE, MAPE, MPE and min-max error. SARIMA residual diagnostics were also checked.
10. **Forecast five years ahead.** Produced 60-month forecasts with all three models (recursive forecasting for the LSTM).

---

## Results

Monthly profit is about 6 billion units, so RMSE and MAE are shown in millions.

| Model | RMSE | MAE | MAPE | MPE | Min-max error | Accuracy* |
|---|---:|---:|---:|---:|---:|---:|
| ARIMA(2,1,2) | 138.76 M | 97.71 M | 1.62% | −0.60% | 0.186 | 98.38% |
| **SARIMA(2,1,4)(0,1,1)<sub>12</sub>** | **103.61 M** | **79.85 M** | **1.31%** | 1.00% | **0.152** | **98.69%** |
| LSTM | 142.90 M | 112.87 M | 1.86% | 0.32% | 0.215 | 98.14% |

\* "Accuracy" here means 1 − MAPE, kept to compare with the original paper. MAPE, RMSE and MAE are the standard ways to measure forecast error.

SARIMA had the lowest error on every measure except MPE (bias), where it slightly under-predicts on average.

### Actual vs predicted on the test months

<p align="center">
  <img src="SARIMA-Actual%20VS%20Predicted.png" alt="SARIMA actual vs predicted on test data" width="720"><br>
  <img src="ARIMA-Actual%20VS%20Predicted.png" alt="ARIMA actual vs predicted on test data" width="720"><br>
  <img src="LSTM-%20Actual%20VS%20Predicted.png" alt="LSTM actual vs predicted on test data" width="720">
</p>

### Comparison with the original paper

| | ARIMA | SARIMA | LSTM | Best model |
|---|---:|---:|---:|---|
| Original paper (reported accuracy) | 93.84% | 94.378% | 97.01% | LSTM |
| This project (1 − MAPE) | 98.38% | 98.69% | 98.14% | SARIMA |

The datasets are different, so the numbers can't be compared directly. The ranking is what's interesting. With only 115 training months and a strong repeating yearly pattern, the seasonal statistical model beat the deep learning model.

---

## Known limitations

These matter for interpreting the results:

- **September 2020 is a partial month.** The last order in the dataset is dated 10 September 2020, so September holds only about 10 days of sales (2.05 billion, against roughly 6.2 billion in a full month). The notebook imputed it as the average of July and August. Because that month is in the test set, one of the 14 test points is an imputed value. The cleaner fix is to drop the incomplete month.
- **Most of the "seasonality" is the length of each month.** In the test period, monthly profit closely follows the number of days per month: February is always lowest, and 30-day months sit below 31-day months. Profit per day looks nearly constant, so the yearly pattern SARIMA captures is largely a calendar effect.
- **No naive baseline yet.** The models haven't been compared with a simple benchmark such as "same month last year". On a series this regular, a simple baseline may score close to SARIMA.
- **Sample data, one split.** This is a public practice dataset, results come from one chronological split, and the test set has only 14 months.

## Possible improvements

If I extended this project, I would:

- drop the incomplete September 2020 month instead of imputing it
- compare against a seasonal-naive baseline and a profit-per-day model
- use rolling-origin (walk-forward) cross-validation instead of one split
- try SARIMAX with calendar features (days in month) and tune the LSTM

---

## How to run

1. Download and unzip the [2m Sales Records dataset](https://excelbianalytics.com/wp/wp-content/uploads/2020/09/2m-Sales-Records.zip).
2. Upload the CSV to your Google Drive.
3. Open `fixed9sem.ipynb` in Google Colab and set `CSV_PATH` in the second cell to your file's path.
4. Run all cells. Colab already includes the libraries. To run locally instead:

   ```bash
   pip install pandas numpy matplotlib seaborn statsmodels scikit-learn tensorflow
   ```

## Repository contents

| File | Description |
|---|---|
| `fixed9sem.ipynb` | Full notebook: preprocessing, EDA, stationarity tests, ARIMA, SARIMA, LSTM, evaluation and 5-year forecasts |
| `*-Actual VS Predicted.png` | Test-set prediction charts for each model |

---

## Author

**Rithik V**: Integrated M.Sc. Computer Science (AI & ML), Nehru Arts and Science College Kanhangad, Kannur University. Mini project, IX semester, October 2025.

[LinkedIn](https://www.linkedin.com/in/rithik-v-11465425a/) · [GitHub](https://github.com/rithik6)
