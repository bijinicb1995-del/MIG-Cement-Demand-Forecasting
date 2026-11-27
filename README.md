# Cement Demand Forecasting and Inventory Optimisation

### An End-to-End Data Science Project | Midlands Infrastructure Group (MIG) Ltd

## 1. Project Overview

This project focuses on developing a data-driven cement demand forecasting and inventory management solution for Midlands Infrastructure Group (MIG) Ltd.

The objective is to forecast cement demand across multiple construction sites and cement types over an eight-week planning horizon.

The solution uses historical cement consumption, planned construction pours, inventory records and weather information to analyse demand patterns, develop forecasting models, simulate inventory levels and generate reorder recommendations.

The project combines statistical forecasting, machine learning, data analysis and interactive visualisation to support operational decision-making.

---

## 2. Business Problem

Construction projects require reliable cement availability to avoid delays and maintain efficient operations.

Poor demand forecasting and inventory management can result in:

- Cement stockouts.
- Excess inventory and storage pressure.
- Potential construction delays.
- Inefficient inventory utilisation.
- Increased risk of material write-offs.
- Unnecessary procurement costs.

MIG Ltd requires a forecasting and inventory management solution that can help predict future demand and identify potential inventory risks across its construction sites.

## 3. Business Objectives

The project aims to:

1. Forecast cement demand across multiple construction sites and cement types.
2. Generate demand forecasts over an eight-week horizon.
3. Identify potential stockout and overstocking risks.
4. Improve inventory planning and utilisation.
5. Generate reorder alerts and recommended delivery quantities.
6. Support better procurement and operational decisions.

### Business Performance Targets

| Business KPI | Target |
|---|---:|
| Forecast accuracy (MAPE) | 15% or less |
| Pour readiness | At least 98% |
| Inventory utilisation improvement | 20% |
| Reduction in write-offs | 30% |

These are project objectives, not achieved results.

---

## 4. Dataset Description

The project uses a historical cement operations dataset stored in SQLite.

### Dataset Summary

| Attribute | Description |
|---|---|
| Total records | 32,880 |
| Number of columns | 13 |
| Historical period | 1 January 2022 – 31 December 2024 |
| Construction sites | 30 |
| Cement types | 3 |
| Data format | SQLite Database |
| Database file | MIG_Cement_Records.db |

### Dataset Features

| Column | Description |
|---|---|
| date | Date of the operational record |
| site_id | Construction site identifier |
| region | Site region |
| behavior | Operational behaviour category |
| cement_type | Cement category |
| planned_pour_tonnes | Planned cement requirement |
| consumed_tonnes | Actual cement consumption |
| opening_inventory_tonnes | Opening inventory |
| deliveries_tonnes | Cement deliveries |
| closing_inventory_tonnes | Closing inventory |
| rain_mm | Rainfall measurement |
| avg_temp_c | Average temperature |
| silo_capacity | Maximum silo storage capacity |

---

## 5. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| SQLite | Data storage |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical computations |
| Matplotlib | Data visualisation |
| Plotly | Interactive visualisation |
| Statsmodels | SARIMAX forecasting |
| Scikit-learn | Machine learning |
| Dash | Interactive dashboard |
| PyArrow | Parquet file processing |

---

## 6. Project Workflow

The project follows an end-to-end data science workflow.

### Phase 1: Data Ingestion

- Connected to the SQLite database.
- Retrieved historical cement operational records.
- Inspected the dataset structure.
- Reviewed data types and column information.
- Loaded the dataset into Pandas DataFrames.

### Phase 2: Data Cleaning and Validation

The dataset was examined for:

- Missing values.
- Duplicate records.
- Negative numerical values.
- Invalid consumption records.
- Inventory reconciliation issues.
- Silo capacity violations.

#### Data Quality Findings

| Validation | Finding |
|---|---|
| Missing values | 0 |
| Duplicate records | 0 |
| Negative values in tested numerical columns | 0 |
| Closing inventory above silo capacity | 11,439 records |
| Inventory reconciliation failures | 2 records |

Records exceeding silo capacity were retained for further operational analysis rather than automatically deleted.

The inventory capacity violations were treated as operational anomalies requiring investigation.

### Phase 3: Exploratory Data Analysis (EDA)

Exploratory Data Analysis was performed to understand cement consumption patterns and identify trends.

The analysis included:

- Monthly consumption trends.
- Cement consumption by type.
- Consumption across construction sites.
- Planned versus actual consumption.
- Rainfall and cement consumption relationships.

#### Cement Consumption by Type

| Cement Type | Total Consumption (tonnes) |
|---|---:|
| CEM_II | 263,418.26 |
| CEM_I | 259,954.71 |
| CEM_III | 256,656.24 |

CEM_II recorded the highest total consumption in the historical dataset.

#### Top Five Construction Sites by Consumption

| Site | Consumption (tonnes) |
|---|---:|
| SITE_025 | 33,604.06 |
| SITE_010 | 33,579.76 |
| SITE_018 | 33,348.09 |
| SITE_001 | 33,056.40 |
| SITE_021 | 33,009.68 |

#### Weather Analysis

The correlation between rainfall and cement consumption was approximately -0.1805.

This indicates a weak negative association between rainfall and consumption in the analysed dataset. It does not establish a causal relationship.

#### Visualisations

The following visualisations were generated:

- Monthly cement consumption.
- Cement consumption by type.
- Planned versus actual consumption.
- Rainfall versus cement consumption.

---

## 7. Feature Engineering

Feature engineering was performed to create additional variables that could help identify demand patterns and improve forecasting.

The following features were created:

| Feature | Description |
|---|---|
| month | Month extracted from the date |
| week_of_year | Calendar week |
| consumption_lag_1 | Previous observation's consumption |
| consumption_lag_7 | Consumption seven observations earlier |
| consumption_rolling_mean_7 | Seven-observation rolling average |

The engineered dataset was saved as:

`data/processed/cement_features.csv`

The processed feature dataset contains 32,880 records and 18 columns.

---

## 8. Key Performance Indicator (KPI) Analysis

Operational KPIs were analysed to identify inventory-related risks.

The analysis included the following working definitions:

| KPI | Definition |
|---|---|
| Stockout | Closing inventory less than or equal to zero |
| Overstocking | Closing inventory above silo capacity |
| Waste risk | Closing inventory at or above 90% of silo capacity |
| Idle | Zero cement consumption |
| Potential pour shortfall | Planned pours greater than actual consumption |
| Inventory reconciliation failure | Inventory balance difference above 0.01 |

### KPI Analysis Results

| Indicator | Records |
|---|---:|
| Stockout | 7,950 |
| Overstocking | 11,439 |
| Waste risk | 11,638 |
| Idle records | 4,003 |
| Potential pour shortfall | 13,051 |
| Inventory reconciliation failures | 2 |

These figures represent record counts, not percentages of sites or confirmed business incidents.

A planned-versus-actual consumption difference is treated as a potential shortfall, not proof that a construction pour was disrupted.

---

## 9. Demand Forecasting Models

Two forecasting approaches were developed and evaluated.

### Model 1: SARIMAX

Seasonal Autoregressive Integrated Moving Average with Exogenous Variables (SARIMAX) was implemented as a statistical forecasting baseline.

Model configuration:

- Target variable: consumed_tonnes
- Exogenous variables: planned_pour_tonnes, rain_mm, avg_temp_c
- Train-test split: Chronological 80:20
- Model order: (1, 1, 1)
- Seasonal order: (1, 0, 1, 7)

### Model 2: Random Forest Regressor

A Random Forest regression model was developed as a machine learning baseline.

Features included:

- Planned pours.
- Rainfall.
- Average temperature.
- Month.
- Week of year.
- Consumption lag features.
- Rolling average consumption.

The models were initially evaluated using SITE_001 and CEM_I.

Both models used a chronological 80:20 train-test split.

---

## 10. Model Evaluation

The models were evaluated using:

- Root Mean Squared Error (RMSE).
- Mean Absolute Percentage Error (MAPE).

### Model Comparison

| Evaluation Metric | SARIMAX | Random Forest |
|---|---:|---:|
| RMSE | 12.24 | 9.90 |
| MAPE | 39.84% | 38.01% |

### Evaluation Findings

Random Forest achieved a lower RMSE and MAPE than the SARIMAX baseline in the initial evaluation.

However, neither model achieved the target MAPE of 15%.

This indicates that further model development, feature optimisation and forecasting improvements are required.

The reported evaluation metrics are from the initial SITE_001 and CEM_I experiment and should not be interpreted as performance across all 30 sites.

---

## 11. Eight-Week Demand Forecasting

An eight-week demand forecasting process was developed across all site and cement type combinations.

### Forecasting Coverage

| Attribute | Result |
|---|---:|
| Construction sites | 30 |
| Cement types | 3 |
| Site-cement combinations | 90 |
| Forecast horizon | 8 weeks |
| Total forecast records | 720 |

Weekly demand was aggregated and stored in:

`data/processed/weekly_demand.csv`

The eight-week forecasts were generated using the SARIMAX forecasting approach and stored in:

`reports/eight_week_forecast.csv`

The eight-week forecasts are baseline projections based on historical demand. Future exogenous variables were not supplied to this forecasting stage.

---

## 12. Inventory Simulation and Optimisation

An inventory simulation was developed to estimate future stock levels using forecasted cement demand.

The simulation includes:

- Latest available closing inventory.
- Silo capacity.
- Forecasted cement consumption.
- Projected inventory levels.
- Reorder point calculations.
- Recommended delivery quantities.
- Reorder alerts.

### Reorder Logic

The simulation uses the following working assumptions:

- Reorder point is the greater of 20% of silo capacity or one week's forecast demand.
- A reorder alert is generated when projected inventory reaches or falls below the reorder point.
- Recommended delivery quantity is calculated to bring inventory towards 80% of silo capacity.

### Simulation Results

| Metric | Result |
|---|---:|
| Simulated forecast records | 720 |
| Generated reorder alerts | 422 |

The simulation assumes no future deliveries when projecting inventory and uses simplified reorder rules.

The 422 alerts are simulation outputs, not validated procurement recommendations.

The model can be improved by incorporating confirmed delivery schedules, supplier lead times, safety stock and future weather forecasts.

Output files:

- `data/processed/cement_forecast_results.csv`
- `data/processed/cement_forecast_results.parquet`

---

## 13. Interactive Dashboard

An interactive dashboard was developed using Plotly Dash.

The dashboard is designed to provide operational visibility into forecasted demand and inventory performance.

### Dashboard Components

- Construction site selection.
- Forecasted cement consumption.
- Inventory projections.
- Silo capacity monitoring.
- Reorder recommendations.
- Recommended delivery quantities.
- Inventory performance indicators.

The dashboard reads the processed KPI summary and forecast simulation data.

### Running the Dashboard

From the project root directory:

```bash
python dashboard/app.py
```

Open the following address in your browser:

```text
http://127.0.0.1:8050
```

---

## 14. Project Structure

```text
MIG_Cement/
│
├── artifacts/
│   ├── random_forest_forecast.png
│   ├── sarimax_forecast.png
│   ├── monthly_consumption.png
│   ├── cement_type_consumption.png
│   ├── planned_vs_consumed.png
│   └── rainfall_consumption.png
│
├── dashboard/
│   └── app.py
│
├── data/
│   ├── raw/
│   │   └── MIG_Cement_Records.db
│   │
│   └── processed/
│       ├── MIG_kpi_summary.csv
│       ├── cement_cleaned.csv
│       ├── cement_features.csv
│       ├── cement_forecast_results.csv
│       ├── cement_forecast_results.parquet
│       └── weekly_demand.csv
│
├── reports/
│   ├── eight_week_forecast.csv
│   └── kpi_record_flags.csv
│
├── src/
│   ├── data_loader.py
│   ├── data_cleaning.py
│   ├── eda.py
│   ├── feature_engineering.py
│   ├── kpi_analysis.py
│   ├── kpi_summary.py
│   ├── modelling.py
│   └── inventory_simulation.py
│
├── .gitignore
└── README.md
```

---

## 15. Installation and Setup

### Prerequisites

- Python 3.10 or later.
- Git.
- Visual Studio Code (recommended).

### Step 1: Clone the Repository

```bash
git clone https://github.com/bijinicb1995-del/MIG-Cement-Demand-Forecasting.git
```

### Step 2: Navigate to the Project

```bash
cd MIG-Cement-Demand-Forecasting
```

### Step 3: Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Ubuntu/Linux:

```bash
source .venv/bin/activate
```

### Step 4: Install Dependencies

```bash
pip install pandas numpy matplotlib plotly statsmodels scikit-learn dash dash-bootstrap-components pyarrow
```

### Step 5: Run the Dashboard

```bash
python dashboard/app.py
```

Open:

`http://127.0.0.1:8050`

---

## 16. Limitations

The current implementation is a baseline solution and has several limitations.

1. The initial forecasting models did not achieve the target MAPE of 15%.
2. Model evaluation was initially performed on one site and one cement type.
3. The eight-week forecasting stage does not incorporate future exogenous variables.
4. Inventory simulation assumes no future deliveries.
5. Reorder thresholds are simplified working assumptions.
6. Operational anomalies, including silo capacity violations, require further investigation.
7. Reorder alerts require validation against real procurement processes and supplier lead times.

These limitations provide opportunities for further development.

---

## 17. Future Improvements

Potential improvements include:

- Hyperparameter tuning for Random Forest and SARIMAX.
- Evaluating forecasting performance across all site and cement type combinations.
- Testing additional forecasting approaches.
- Incorporating future weather forecasts.
- Improving inventory simulation with delivery schedules and supplier lead times.
- Developing more realistic safety stock calculations.
- Adding cement type filtering to the dashboard.
- Improving dashboard reporting and operational insights.
- Monitoring forecast performance over time.

---

## 18. Conclusion

This project demonstrates an end-to-end data science workflow applied to a construction materials demand forecasting and inventory management problem.

It combines data ingestion, data cleaning, exploratory analysis, feature engineering, statistical forecasting, machine learning, KPI analysis, inventory simulation and interactive dashboard development.

The initial results provide a foundation for further forecasting improvements and more effective inventory planning across multiple construction sites and cement types.

---

## Author

**Bijini Chandrababu Bindhu**

Data Science | Machine Learning | Python | Predictive Analytics

GitHub: https://github.com/bijinicb1995-del
