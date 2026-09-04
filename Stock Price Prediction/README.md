# 📈 Stock Price Prediction using Machine Learning

## 📌 Project Overview

Stock market prediction is a challenging machine learning problem because stock prices are influenced by a large number of factors and can be highly volatile.

In this mini project, we use **Tesla stock market data** and machine learning classification models to predict a **buy signal** — whether the stock's closing price will increase on the following trading day.

The notebook demonstrates an end-to-end machine learning workflow, including:

* Dataset loading and exploration
* Data preprocessing
* Exploratory Data Analysis (EDA)
* Feature engineering
* Data normalization
* Model training
* ROC-AUC based evaluation
* Confusion matrix analysis
* Model comparison

> **Note:** This project predicts a binary signal indicating whether the next day's closing price is expected to increase. It does **not** directly predict the future stock price value.

---

## 📊 Dataset Description

The project uses **Tesla stock price data** containing daily OHLC (Open, High, Low, Close) information along with trading volume and adjusted closing price.

The notebook describes the dataset as covering Tesla stock data over the **2010–2017 period**.

### Dataset Features

| Feature     | Description                          |
| ----------- | ------------------------------------ |
| `Date`      | Trading date                         |
| `Open`      | Opening stock price                  |
| `High`      | Highest price during the trading day |
| `Low`       | Lowest price during the trading day  |
| `Close`     | Closing stock price                  |
| `Volume`    | Number of shares traded              |
| `Adj Close` | Adjusted closing price               |

The dataset contains **1,692 rows and 7 columns**. There are no missing values in the provided data.

---

## 🛠️ Technologies & Libraries Used

* **Python**
* **Pandas** — data loading and manipulation
* **NumPy** — numerical operations and feature creation
* **Matplotlib** — data visualization
* **Seaborn** — statistical visualization and correlation analysis
* **Scikit-learn** — preprocessing, model development and evaluation
* **XGBoost** — gradient boosting classification

---

## 🔄 Project Workflow

### 1️⃣ Importing Libraries & Dataset

The required Python libraries are imported and the Tesla stock dataset is loaded into a Pandas DataFrame.

Initial analysis is performed using:

* `head()`
* `shape`
* `describe()`
* `info()`
* `isnull().sum()`

The dataset contains 1,692 observations with seven original columns.

Stock market data does not contain entries for weekends and market holidays because trading does not occur on those days.

---

### 2️⃣ Exploratory Data Analysis (EDA)

EDA is performed to understand the behavior and distribution of Tesla's stock data.

#### 📈 Stock Price Trend

A line plot of the `Close` column is created to visualize Tesla's historical closing price.

The notebook observes an overall **upward trend in Tesla's stock price** during the dataset period.

#### 📊 Distribution Analysis

Distribution plots are created for:

* `Open`
* `High`
* `Low`
* `Close`
* `Volume`

The OHLC variables show significant variation across different price regions, while the volume distribution is left-skewed.

#### 📦 Outlier Analysis

Boxplots are used to identify potential outliers.

The analysis indicates that **Volume contains outliers**, while the remaining OHLC variables do not show significant outliers.

---

### 3️⃣ Data Cleaning

The `Close` and `Adj Close` columns contain identical values throughout the dataset.

Since `Adj Close` does not provide additional information in this dataset, it is removed before further analysis.

```python
df = df.drop(['Adj Close'], axis=1)
```

---

### 4️⃣ Feature Engineering

Additional features are derived from the original data to provide the models with more useful information.

#### 📅 Date Features

The `Date` column is split into:

* `day`
* `month`
* `year`

A new `is_quarter_end` feature is also created.

```python
df['is_quarter_end'] = np.where(df['month'] % 3 == 0, 1, 0)
```

The reasoning behind this feature is that companies release quarterly financial results, which can potentially influence investor behavior and stock prices.

#### 📐 Price Difference Features

Two additional features are created:

```text
open-close = Open - Close
low-high   = Low - High
```

These features represent relationships between important daily price levels.

#### 🎯 Target Variable

The most important engineered feature is the `target`.

```python
df['target'] = np.where(
    df['Close'].shift(-1) > df['Close'],
    1,
    0
)
```

The target represents:

| Target | Meaning                                |
| ------ | -------------------------------------- |
| `1`    | Next day's closing price is higher     |
| `0`    | Next day's closing price is not higher |

Therefore, the problem is formulated as a **binary classification problem**.

---

## 🔍 Feature Correlation

A correlation heatmap is used to examine relationships between the features.

The original OHLC variables naturally have high correlations with one another.

The newly engineered features are checked to ensure that they do not introduce problematic levels of correlation with existing variables.

---

## ⚙️ Data Splitting & Normalization

The following features are selected for model training:

```text
open-close
low-high
is_quarter_end
```

The features are standardized using `StandardScaler`.

The dataset is then divided into:

* **90% training data**
* **10% validation data**

A fixed `random_state=2022` is used to make the split reproducible.

```python
scaler = StandardScaler()
features = scaler.fit_transform(features)

X_train, X_valid, Y_train, Y_valid = train_test_split(
    features,
    target,
    test_size=0.1,
    random_state=2022
)
```

---

## 🤖 Machine Learning Models

Three classification models are trained and compared:

### 1. Logistic Regression

A simple linear classification model used as a baseline.

### 2. Support Vector Classifier (SVC)

An SVM classifier with a polynomial kernel is used to capture potentially non-linear relationships.

### 3. XGBoost Classifier

An implementation of gradient boosting designed to provide strong predictive performance.

The models used in the notebook are:

```python
models = [
    LogisticRegression(),
    SVC(kernel='poly', probability=True),
    XGBClassifier()
]
```

---

## 📏 Model Evaluation

Instead of evaluating the models only using hard `0/1` predictions, the project uses **ROC-AUC**.

The models are configured to produce probability estimates, which are then used to calculate the ROC-AUC score.

### ROC-AUC

ROC-AUC measures how well a classification model can distinguish between the two classes across different classification thresholds.

A higher ROC-AUC generally indicates better classification performance.

The notebook calculates ROC-AUC separately for:

* Training data
* Validation data

This also helps identify potential **overfitting**.

---

## 📊 Model Results & Observations

According to the notebook:

* **XGBoost achieved the highest performance** among the three tested models.
* However, there is a large difference between its training and validation performance, indicating potential **overfitting**.
* **Logistic Regression** has a smaller gap between training and validation performance.
* The overall predictive performance is relatively weak.

A confusion matrix is also generated for the Logistic Regression model to examine its classification results on the validation dataset.

---

## ⚠️ Key Conclusion

The final analysis shows that the tested machine learning models do not achieve substantially better performance than a roughly **50% guessing baseline** for this stock-prediction task.

This highlights an important characteristic of stock market prediction:

> Historical price information alone may not be sufficient to reliably predict future market movements.

The notebook suggests possible reasons including:

* Limited amount of data
* Limited feature set
* Simple modeling approach
* Complexity and unpredictability of stock market behavior

Therefore, the project is useful not only as a machine learning exercise but also as an example of how **a technically valid ML pipeline does not necessarily produce a practically useful predictive model**.

---

## 📁 Project Structure

```text
Stock Price Prediction/
│
├── Stock Price Prediction.ipynb
├── Tesla.csv
└── README.md
```

---

## ▶️ How to Run the Project Locally

### 1. Clone the repository

```bash
git clone <repository-url>
```

### 2. Navigate to the project directory

```bash
cd "Stock Price Prediction"
```

### 3. Install the required libraries

```bash
pip install numpy pandas matplotlib seaborn scikit-learn xgboost
```

### 4. Start Jupyter Notebook

```bash
jupyter notebook
```

### 5. Open the notebook

```text
Stock Price Prediction.ipynb
```

Make sure `Tesla.csv` is available at the path expected by the notebook.

---

## 📌 Project Type

* **Mini Machine Learning Project**
* **Binary Classification**
* **Financial / Stock Market Analysis**
* Focused on:

  * EDA
  * Feature Engineering
  * Data Preprocessing
  * Classification
  * ROC-AUC Evaluation
  * Model Comparison

---

## 🚀 Future Improvements

The current project provides a basic ML approach to stock movement prediction. It could be extended with:

* More historical stock data
* Technical indicators such as RSI, MACD and moving averages
* Lag features
* Rolling statistics
* Time-series based train/test splitting
* Hyperparameter tuning
* Cross-validation designed for time-series data
* More sophisticated feature engineering
* Additional classification models
* Better handling of class imbalance
* Feature importance analysis
* Backtesting of the generated signals
* Comparison against a simple buy-and-hold strategy
* Deployment as an interactive prediction application

---

## ✨ Conclusion

This project demonstrates a complete machine learning workflow for predicting **whether Tesla's stock price will increase on the next trading day**.

The project covers the complete process from **data exploration and feature engineering to model training and evaluation**.

The results also demonstrate an important machine learning lesson: achieving high training performance does not necessarily mean that a model will generalize well to unseen financial data.

Overall, this serves as a practical beginner-level project for understanding **classification, feature engineering, model comparison, ROC-AUC evaluation, and the challenges involved in financial prediction**.
