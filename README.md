# ✈️ SkyPrice — Smarter Flight Fare Estimation

**An end-to-end machine learning project that estimates Indian domestic flight fares (INR) using historical flight data.**

<p align="center">
  <a href="https://skyprice-flight-fare-prediction.streamlit.app/">
    <img src="https://img.shields.io/badge/🚀_LIVE_DEMO-Try_SkyPrice-brightgreen?style=for-the-badge" alt="Live Demo">
  </a>
  <a href="https://github.com/teenujyani/SkyPrice-Flight-Fare-Prediction">
    <img src="https://img.shields.io/badge/GitHub-Repository-black?style=for-the-badge&logo=github" alt="GitHub Repository">
  </a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.14-blue?logo=python" alt="Python">
  <img src="https://img.shields.io/badge/Scikit--learn-1.9.1-orange?logo=scikitlearn" alt="Scikit-learn">
  <img src="https://img.shields.io/badge/Streamlit-Deployed-red?logo=streamlit" alt="Streamlit">
  <img src="https://img.shields.io/badge/Tests-44%20Passed-success" alt="Tests">
</p>

### 🌐 [Try SkyPrice Live](https://skyprice-flight-fare-prediction.streamlit.app/)

SkyPrice implements a complete machine learning workflow:

**Data Auditing → Exploratory Data Analysis → Feature Engineering → Model Comparison → Hyperparameter Tuning → Evaluation → Explainability → Interactive Streamlit Application**

> **Honest scope:** SkyPrice is trained on historical flight fares from March–June 2019. It does not access live airline pricing and cannot predict today's or future ticket prices. Its output is a pattern-based estimate derived from historical data.

---

## 1. Problem Statement

Given information available to a traveller about a flight, such as airline, cabin class, source, destination, journey date, departure time, arrival time, duration and number of stops, estimate its ticket price.

This is a supervised **regression problem** because the target variable, flight price, is continuous and right-skewed.

The objective is to build a reproducible prediction pipeline, compare different regression algorithms and understand which flight characteristics influence historical fares.

---

## 2. Dataset

**Source:** [Flight Fare Prediction — Kaggle](https://www.kaggle.com/datasets/nikhilmittal/flight-fare-prediction-mh)

The primary training file is `Data_Train.xlsx`.

| Property | Description |
|---|---|
| Original rows | 10,683 |
| Columns | 11 |
| Target variable | `Price` |
| Data period | March–June 2019 |
| Prediction type | Regression |
| Currency | Indian Rupees (INR) |

### Dataset Features

- Airline
- Date_of_Journey
- Source
- Destination
- Route
- Dep_Time
- Arrival_Time
- Duration
- Total_Stops
- Additional_Info
- Price

The dataset is not included in this repository. Download it from Kaggle and place it in `data/raw/`.

**Important:** Kaggle's `Test_set.xlsx` does not contain the target column `Price`. It is used only for inference, not supervised training or evaluation.

The performance metrics in this README come from a separate 20% held-out split created from `Data_Train.xlsx`.

### Data Quality Findings

The data audit identified the following issues:

- **220 exact duplicate rows:** Removed to reduce the risk of identical records appearing in both development and held-out datasets.
- **4 inconsistent records:** Three records with duration inconsistencies and one record with an implausible five-minute duration for a two-stop flight were removed.
- **Missing values:** One record with missing `Total_Stops` and `Route` was retained. Missing values are handled inside the preprocessing pipeline.
- **Inconsistent categories:** Variations such as `No info` and `No Info` were normalized.
- **Cabin information:** Cabin class embedded in airline labels was extracted during feature engineering.
- **Destination labels:** `Delhi` and `New Delhi` were retained as separate categories because their fare distributions differ.

After cleaning, the dataset contains **10,459 rows**.

A generated data-quality report is available at:

`artifacts/reports/data_quality_report.json`

### Dataset Limitations

The journey dates cover only 40 distinct dates between 1 March and 27 June 2019. Consequently, the model cannot learn annual seasonality or patterns outside this historical period.

---

## 3. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| NumPy | Numerical operations |
| Pandas | Data manipulation and cleaning |
| Scikit-learn | Preprocessing, model training, tuning and evaluation |
| SciPy | Scientific computing |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Joblib | Model serialization |
| OpenPyXL | Excel dataset loading |
| Streamlit | Interactive web application |
| Pytest | Automated testing |

The project runs on a regular CPU-based laptop. No GPU is required.

---

## 4. Project Architecture

```text
SkyPrice-Flight-Fare-Prediction/
│
├── data/
│   ├── raw/                   # Original Kaggle dataset (not committed)
│   └── processed/             # Cleaned dataset (not committed)
│
├── src/
│   ├── __init__.py
│   ├── config.py              # Configuration and paths
│   ├── data_loader.py         # Loading, auditing and cleaning
│   ├── feature_engineering.py # Custom feature transformer
│   ├── preprocessing.py       # Preprocessing pipelines
│   ├── models.py              # Candidate models and search spaces
│   ├── train.py               # Model comparison and training
│   ├── evaluate.py            # Evaluation and error analysis
│   ├── explain.py             # Permutation importance
│   ├── eda.py                 # Exploratory data analysis
│   └── predict.py             # Inference API and CLI
│
├── models/
│   ├── best_model.joblib
│   ├── model_metadata.json
│   └── reference_sample.csv
│
├── artifacts/
│   ├── plots/
│   ├── metrics/
│   └── reports/
│
├── app/
│   ├── app.py
│   └── components/
│       ├── prediction_page.py
│       ├── model_page.py
│       ├── dataset_page.py
│       ├── about_page.py
│       └── theme.py
│
├── tests/
│
├── .streamlit/
├── requirements.txt
├── pytest.ini
├── .gitignore
└── README.md
```

---

## 5. Machine Learning Workflow

### Step 1: Data Cleaning and Splitting

- Remove duplicate and documented inconsistent records.
- Retain missing values where appropriate for pipeline-based imputation.
- Split the cleaned dataset into:
  - 80% development set
  - 20% held-out test set
- Use `random_state=42` for reproducibility.

### Step 2: Model Comparison

Nine model families were evaluated using five-fold cross-validation on the development set.

All preprocessing operations are included inside Scikit-learn pipelines. This ensures that imputers, encoders and scalers are fitted separately within each training fold.

### Step 3: Hyperparameter Optimization

The three most promising ensemble models were tuned using `RandomizedSearchCV`.

- 12 randomly sampled configurations per model.
- Three-fold cross-validation.
- Model selection based on cross-validated MAE.

### Step 4: Final Model Selection

The model with the lowest cross-validated MAE was selected.

The held-out test set was reserved for final performance evaluation rather than hyperparameter selection.

### Step 5: Evaluation and Robustness

The final model was evaluated using:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R² score
- Mean Absolute Percentage Error (MAPE)
- Prediction error analysis
- Grouped cross-validation
- Route feature ablation

### Step 6: Model Persistence

The complete preprocessing and prediction pipeline is saved using Joblib.

This ensures that the application applies the same feature transformations during inference as during model training.

---

## 6. Feature Engineering

Feature engineering converts raw flight information into useful numerical and categorical features.

| Feature | Transformation |
|---|---|
| Journey Day | Extracted from journey date |
| Journey Month | Extracted from journey date |
| Journey Weekday | Extracted from journey date |
| Departure Hour | Extracted from departure time |
| Departure Minute | Extracted from departure time |
| Arrival Hour | Extracted from arrival time |
| Arrival Minute | Extracted from arrival time |
| Duration Minutes | Converted from text into total minutes |
| Total Stops | Converted into numerical values |
| Arrival Day Offset | Derived from departure time and duration |
| Airline Name | Separated from cabin information |
| Cabin Class | Extracted from airline labels and fare notes |
| Additional Info | Normalized and grouped into categories |
| Source | One-hot encoded |
| Destination | One-hot encoded |

### Arrival Day Offset

Flights can arrive on the following calendar day.

The following feature accounts for midnight crossings:

`Arrival_Day_Offset = (departure_minutes + duration_minutes) // 1440`

It is derived from departure time and duration.

### Why Route Was Dropped

The `Route` feature contains layover airport information.

Although it can improve model performance, travellers may not know the exact layover airports when initially estimating a fare.

Therefore, Route was excluded from the production prediction pipeline to make the application more practical.

This is an intentional trade-off between prediction accuracy and input usability.

---

## 7. Models Evaluated

Each candidate model was evaluated using both raw flight prices and a `log1p(price)` target transformation.

The following table shows cross-validation results on the development dataset.

| Model | Target | CV MAE (₹) | CV RMSE (₹) | CV R² |
|---|---|---:|---:|---:|
| Extra Trees | log1p(price) | 650 | 1533 | 0.892 |
| Extra Trees | price | 655 | 1539 | 0.891 |
| Random Forest | log1p(price) | 686 | 1624 | 0.878 |
| Random Forest | price | 701 | 1617 | 0.880 |
| Decision Tree | log1p(price) | 798 | 2001 | 0.816 |
| Decision Tree | price | 813 | 2248 | 0.769 |
| HistGradientBoosting | log1p(price) | 891 | 1755 | 0.858 |
| HistGradientBoosting | price | 939 | 1758 | 0.858 |
| Gradient Boosting | log1p(price) | 1220 | 2046 | 0.809 |
| Gradient Boosting | price | 1236 | 2000 | 0.817 |
| Linear Regression | log1p(price) | 1689 | 2661 | 0.677 |
| Ridge | log1p(price) | 1690 | 2664 | 0.676 |
| Lasso | log1p(price) | 1728 | 2870 | 0.624 |
| Linear Regression | price | 1743 | 2593 | 0.693 |
| Lasso | price | 1743 | 2593 | 0.693 |
| Ridge | price | 1745 | 2595 | 0.693 |
| Dummy Regressor | price | 3621 | 4736 | -0.025 |

### Why Extra Trees Performed Best

Flight fares depend on interactions between several categorical and numerical variables, including:

- Airline and cabin class
- Source and destination
- Number of stops
- Journey date
- Flight duration

Tree-based ensemble models can capture nonlinear relationships and feature interactions more effectively than basic linear models.

Extra Trees achieved the lowest cross-validated MAE among the evaluated candidates.

### Hyperparameter Optimization Results

| Model | Default CV MAE (₹) | Tuned CV MAE (₹) | Change |
|---|---:|---:|---:|
| Extra Trees | 649.7 | 655.7 | -0.9% |
| HistGradientBoosting | 890.5 | 704.9 | +20.8% |
| Random Forest | 685.8 | 698.9 | -1.9% |

The search improved HistGradientBoosting considerably but did not improve Extra Trees or Random Forest.

The default Extra Trees model with the log-transformed target retained the best cross-validation MAE and was selected.

The search was intentionally small because of CPU and execution-time limitations.

---

## 8. Final Model Performance

**Selected model:** Extra Trees Regressor with log-transformed target.

The model was evaluated on 2,092 held-out flights.

| Metric | Held-out Test | Training | Dummy Baseline |
|---|---:|---:|---:|
| MAE | ₹618 | ₹39 | ₹3,574 |
| RMSE | ₹1,392 | ₹291 | ₹4,433 |
| R² | 0.899 | 0.996 | -0.026 |
| MAPE | 6.9% | 0.4% | 49.5% |

### Additional Results

- 79% of held-out predictions were within 10% of their actual fares.
- 91% of held-out predictions were within 20% of their actual fares.
- Cross-validation MAE was approximately ₹650.
- Held-out test MAE was approximately ₹618.

### Overfitting Considerations

The very low training error indicates that fully grown Extra Trees can memorize training observations.

Therefore, training metrics should not be interpreted as evidence of real-world prediction accuracy.

The cross-validation and held-out test MAE values are more useful estimates of generalization performance.

R² measures the proportion of variance explained by the model; it is not a prediction accuracy percentage.

### Robustness Checks

| Evaluation | CV MAE (₹) | CV R² |
|---|---:|---:|
| Random-row CV | 650 | 0.892 |
| Grouped CV | 676 | 0.880 |
| Without Route | 650 | 0.892 |
| With Route | 579 | 0.903 |

Grouped cross-validation was used to examine performance on flight groups not encountered during training.

The difference between random-row and grouped CV suggests that repeated flights can make ordinary random splits somewhat optimistic.

Route improves predictive performance, but it is not included in the production interface because it is not a practical user input.

### Where the Model Struggles

The largest prediction errors tend to occur for:

- Rare and expensive fares above ₹25,000.
- Flights with three or more stops.
- Multiple-carrier itineraries.
- Categories with limited historical observations.

---

## 9. Explainability

The project uses permutation importance to investigate how individual input features influence model performance.

The following values represent the increase in MAE after permuting each input group.

| Input Feature | Increase in MAE (₹) |
|---|---:|
| Airline and Cabin | 2142 |
| Number of Stops | 1304 |
| Journey Date | 991 |
| Source and Destination | 868 |
| Additional Information | 641 |
| Duration | 471 |
| Departure Time | 305 |
| Arrival Time | 247 |

A larger increase indicates that disrupting the feature group has a greater effect on prediction performance.

The Streamlit application also provides approximate per-prediction explanations using one-at-a-time marginal effects relative to typical dataset values.

These effects are approximate because features interact and some modified combinations may be unrealistic.

**Note:** The project uses model-agnostic Scikit-learn explainability tools. SHAP was not included.

---

## 10. Streamlit Application

SkyPrice includes an interactive Streamlit application with four pages.

### 🚀 Live Demo

**[Open SkyPrice — Flight Fare Prediction](https://skyprice-flight-fare-prediction.streamlit.app/)**

The application is deployed using **Streamlit Community Cloud** and is publicly accessible.

Visitors can explore the application and try flight fare predictions without installing the project locally.

### Predict Fare

Allows users to enter flight information and receive a historical fare estimate.

### Model Insights

Displays model performance metrics, evaluation results and diagnostic visualizations.

### Dataset Insights

Provides exploratory data analysis plots and data-quality findings.

### About

Explains the project, methodology, intended use and limitations.

### Application Features

- Input validation before prediction.
- Airline and cabin combinations restricted to supported values.
- Source, destination and stops combinations checked against available data.
- Journey date restrictions based on the historical dataset.
- Warnings for combinations with limited historical support.
- Saved model loaded at application startup.
- No model retraining when users open the application.

### Deployment Details

| Property | Value |
|---|---|
| Hosting | Streamlit Community Cloud |
| Repository | [SkyPrice on GitHub](https://github.com/teenujyani/SkyPrice-Flight-Fare-Prediction) |
| Branch | `main` |
| Application entrypoint | `app/app.py` |
| Dependencies | `requirements.txt` |

The deployed application uses the pretrained model included in the repository.

---

## 11. Installation and Usage

### Prerequisites

- Python 3
- pip
- Git

### Step 1: Clone the Repository

```bash
git clone https://github.com/teenujyani/SkyPrice-Flight-Fare-Prediction.git

cd SkyPrice-Flight-Fare-Prediction
```

### Step 2: Create a Virtual Environment

Ubuntu / WSL:

```bash
python3 -m venv .venv

source .venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install --upgrade pip

pip install -r requirements.txt
```

### Step 4: Download the Dataset

Download `Data_Train.xlsx` from Kaggle and place it inside:

```text
data/raw/Data_Train.xlsx
```

The dataset is not included in this repository.

### Step 5: Run Data Auditing and Cleaning

```bash
python -m src.data_loader
```

This generates the cleaned dataset and data-quality report.

### Step 6: Run Exploratory Data Analysis

```bash
python -m src.eda
```

### Step 7: Train the Model

```bash
python -m src.train
```

Optional staged execution:

```bash
python -m src.train --stage compare

python -m src.train --stage tune

python -m src.train --stage final
```

### Step 8: Evaluate the Model

```bash
python -m src.evaluate
```

### Step 9: Launch the Application

```bash
streamlit run app/app.py
```

### Step 10: Run Tests

```bash
pytest -q
```

The current test suite contains **44 automated tests**, all passing in the local development environment.

### Batch Prediction

To generate predictions for a Kaggle-style test file:

```bash
python -m src.predict --file data/raw/Test_set.xlsx
```

These are predictions only; the file does not contain ground-truth prices.

### Pretrained Model

The repository includes a pretrained model at:

`models/best_model.joblib`

The model was trained using Scikit-learn 1.9.1.

For reproducibility, use the specified dependency versions. If the Scikit-learn version changes, verify compatibility and retrain when necessary.

---

## 12. Limitations and Future Improvements

### Current Limitations

- Training data covers only March–June 2019.
- The model does not use live airline pricing.
- Booking lead time and days-before-departure are unavailable.
- Only five source-destination pairs are represented.
- Route information is excluded from the production interface.
- Premium and Business cabin categories have very limited observations.
- The hyperparameter search was relatively small.
- Historical patterns may not represent current airline pricing behaviour.

### Future Improvements

- Add more recent and geographically diverse flight data.
- Incorporate booking lead time and days-before-departure.
- Explore XGBoost and CatBoost.
- Experiment with Optuna for hyperparameter optimization.
- Investigate SHAP for explainability.
- Explore route-aware prediction inputs.
- Expand automated testing and continuous integration.

---

## 13. Acknowledgements

- Dataset: Nikhil Mittal's Flight Fare Prediction dataset on Kaggle.
- Built using Python and the Scikit-learn ecosystem.
- Streamlit for the interactive application.

---

<p align="center">
  <b>✈️ SkyPrice — Learning patterns from historical flight fares through machine learning.</b>
  <br><br>
  <a href="https://skyprice-flight-fare-prediction.streamlit.app/">
    <b>🚀 Try the Live Demo</b>
  </a>
  <br><br>
  <a href="https://github.com/teenujyani/SkyPrice-Flight-Fare-Prediction">
    <b>View Source Code on GitHub</b>
  </a>
</p>
