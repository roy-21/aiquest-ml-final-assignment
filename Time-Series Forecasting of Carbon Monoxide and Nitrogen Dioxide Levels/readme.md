# Time-Series Forecasting of Carbon Monoxide and Nitrogen Dioxide Levels
This repository implements advanced time-series models to predict the future concentrations of major atmospheric pollutants, Carbon Monoxide (CO) and Nitrogen Dioxide (NO₂). The goal is to provide a reliable short-term forecast for air quality management and public health initiatives.

### Project Overview

This project aims to build predictive models to forecast daily concentrations of **CO(GT)** and **NO₂(GT)** based on historical data. The core objective is to move from reactive air quality assessment to proactive forecasting, enabling authorities to issue timely warnings and implement data-driven pollution control measures.

The pipeline involves data cleaning, exploratory analysis of temporal patterns (trend, seasonality), feature engineering, a comparison of a statistical, a machine-learning and a deep-learning model (ARIMA, Random Forest, LSTM), and performance evaluation with MAE, RMSE and MAPE.

### Dataset

The data (`airquality.csv`) has 9,357 hourly readings from March 2004 to April 2005: the pollutant columns **CO(GT)** and **NO₂(GT)**, sensor channels, and three weather columns (temperature `T`, relative humidity `RH`, absolute humidity `AH`). The hourly readings are averaged to 391 daily values, and every model is tested on the same hold-out period: the last 30 days.

### Methodology

1️⃣ **Data Preprocessing**
- Replaced the dataset's missing-value code (-200) with NaN and filled the gaps by linear interpolation
- Built a datetime index from `Date` + `Time` and averaged the hourly readings to daily values
- Clipped CO and NO₂ outliers to mean ± 3 standard deviations
- Scaled the inputs with `MinMaxScaler` for the LSTM

2️⃣ **Exploratory Data Analysis (EDA)**
- Daily trend of CO and NO₂
- Seasonal decomposition with weekly (7-day) and monthly (30-day) periods
- Correlation with the sensor and weather columns (NO₂ falls as temperature rises, r = −0.52)
- Weekly and monthly average patterns

3️⃣ **Feature Engineering**
- Lag features: 1, 2 and 7 days for both pollutants
- Calendar features: day of week, month, quarter, weekend flag
- 384 daily rows after dropping the first days, which have no lag values

4️⃣ **Models Trained**
- **ARIMA(2,1,2)**: univariate statistical baseline
- **Random Forest Regressor**: lag, calendar and weather features
- **LSTM** (Keras, 64 units): 14-day windows of the same features, early stopping on validation loss

5️⃣ **Evaluation Metrics**
- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- Mean Absolute Percentage Error (MAPE)

### 📊 Key Results (last 30 days)

| Pollutant | Model | MAE | RMSE | MAPE |
| --- | --- | --- | --- | --- |
| CO (mg/m³) | ARIMA | 0.5465 | 0.6321 | 39.40% |
| CO (mg/m³) | **Random Forest** | **0.4252** | **0.5234** | **28.37%** |
| CO (mg/m³) | LSTM | 0.5752 | 0.6480 | 42.25% |
| NO₂ (µg/m³) | ARIMA | 21.8797 | 26.7263 | 18.80% |
| NO₂ (µg/m³) | **Random Forest** | **12.7727** | **14.8678** | **9.60%** |
| NO₂ (µg/m³) | LSTM | 14.1309 | 16.7639 | 10.73% |

- **Best Model:** Random Forest, for both CO and NO₂
- **Forecast Window:** 14 days, made with the Random Forest (future weather = average of the last 7 days)

### Insights

- CO levels are higher on weekdays than at weekends, suggesting a strong link with rush-hour traffic and human activity.
- NO₂ also tends to be higher on weekdays, indicating a link to traffic and industrial/office area emissions.
- A high-risk day is defined as one in the top 10% of the history (39 days for each pollutant). The 14-day forecast has no day above that level for either CO or NO₂, so the immediate risk is low.

### Challenges Faced

- The dataset marks missing readings as -200: 1,683 hourly CO values and 1,642 hourly NO₂ values had to be filled.
- ARIMA(2,1,2) models one series on its own, without the weekly pattern or the weather, and it had the highest NO₂ error.
- After daily averaging there are only 391 rows (384 once the lag features are created), which is little data for a deep-learning model like the LSTM.

### Key Learnings

- A Random Forest with lag, calendar and weather features clearly beat univariate ARIMA (NO₂ MAE 12.77 vs 21.88).
- On this small daily dataset, the LSTM did not beat the Random Forest.
- Domain knowledge (e.g., traffic patterns, industrial activity) is essential for effective feature engineering and model interpretation.

### Public Health Recommendations (Based on Forecast)

Public health advice was generated, recommending that vulnerable groups (children, elderly, asthma/COPD patients) limit outdoor exposure, use masks, and improve indoor ventilation on high-risk days.
Stricter monitoring and real-time data–driven measures (speed limits, entry restrictions) should be applied around traffic hotspots and industrial belts.
