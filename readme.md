# Random Forest Classification

This project demonstrates how to build a **Random Forest Classification** model using Python and Scikit-learn.  
The model predicts whether a user is likely to purchase a product based on their **Age** and **Estimated Salary**.

## Project Overview

The workflow includes:

- Loading and exploring the dataset with **pandas**
- Splitting data into training and testing sets using **train_test_split**
- Applying feature scaling with **StandardScaler**
- Training a **RandomForestClassifier**
- Predicting new and test-set results
- Evaluating the model using:
  - **Confusion Matrix**
  - **Accuracy Score**
- Visualizing decision boundaries for both training and test sets using **Matplotlib**

## Technologies Used

- Python
- NumPy
- pandas
- Matplotlib
- Scikit-learn

## Machine Learning Concepts

- Classification
- Random Forest
- Ensemble Learning
- Feature Scaling
- Train/Test Split
- Confusion Matrix
- Accuracy Score
- Decision Boundary Visualization

## Dataset

The project uses the `Social_Network_Ads.csv` dataset.

### Features

| Column | Description |
|---|---|
| `Age` | Age of the user |
| `EstimatedSalary` | Estimated salary of the user |
| `Purchased` | Target variable: `0` = Not Purchased, `1` = Purchased |

Dataset size used in this project:

- **Rows:** 400
- **Columns:** 3

## Project Structure

```text
.
├── random_forest_classification.ipynb
├── random_forest_classification.py
├── Social_Network_Ads.csv
└── README.md
```

## Model Workflow

### 1. Import Libraries

The project uses NumPy, pandas, Matplotlib, and Scikit-learn.

```python
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
```

### 2. Load Dataset

```python
dataset = pd.read_csv('Social_Network_Ads.csv')
X = dataset.iloc[:, :-1].values
y = dataset.iloc[:, -1].values
```

### 3. Split Dataset

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=0
)
```

### 4. Apply Feature Scaling

```python
from sklearn.preprocessing import StandardScaler

sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)
```

### 5. Train Random Forest Classifier

```python
from sklearn.ensemble import RandomForestClassifier

classifier = RandomForestClassifier(
    n_estimators=10,
    criterion='entropy',
    random_state=0
)

classifier.fit(X_train, y_train)
```

### 6. Make Predictions

```python
y_pred = classifier.predict(X_test)
```

Example single prediction:

```python
classifier.predict(sc.transform([[30, 87000]]))
```

## Model Evaluation

The model is evaluated using a confusion matrix and accuracy score.

```python
from sklearn.metrics import confusion_matrix, accuracy_score

cm = confusion_matrix(y_test, y_pred)
accuracy = accuracy_score(y_test, y_pred)
```

Using the uploaded dataset and project settings, the model produces:

```text
Confusion Matrix:
[[63  5]
 [ 4 28]]

Accuracy Score:
0.91
```

## Visualization

The project visualizes classification regions for:

- Training set
- Test set

These plots show how the Random Forest model separates users who purchased from users who did not purchase.

## How to Run the Project

### Option 1: Run the Jupyter Notebook

Open:

```text
random_forest_classification.ipynb
```

Then run each cell in order.

### Option 2: Run the Python Script

Make sure `Social_Network_Ads.csv` is in the same folder as the Python file.

```bash
python random_forest_classification.py
```

If the script contains an absolute local file path, replace it with:

```python
dataset = pd.read_csv('Social_Network_Ads.csv')
```

## Install Dependencies

Install the required Python libraries:

```bash
pip install numpy pandas matplotlib scikit-learn
```

## Requirements

You can also create a `requirements.txt` file with:

```text
numpy
pandas
matplotlib
scikit-learn
```

Then install everything with:

```bash
pip install -r requirements.txt
```

## Key Learning Outcomes

By completing this project, you will learn how to:

- Prepare a dataset for classification
- Split data into training and testing sets
- Scale numerical features
- Train a Random Forest classification model
- Evaluate classification performance
- Plot decision boundaries for a machine learning classifier

## Tags

`numpy` `pandas` `matplotlib` `TrainTestSplit` `sklearn` `StandardScaler` `RandomForest` `RandomForestClassifier` `ConfusionMatrix` `AccuracyScore`
