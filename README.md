# Credit Card Fraud Detection ML

A machine learning pipeline for detecting fraudulent credit card transactions using scikit-learn and advanced data preprocessing techniques.

## 📋 Overview

This project implements an end-to-end machine learning solution to identify fraudulent credit card transactions. It addresses the class imbalance problem inherent in fraud detection datasets and uses Logistic Regression with SMOTE (Synthetic Minority Over-sampling Technique) to achieve high-performing fraud detection.

## ✨ Key Features

- **Data Loading & Exploration**: Efficient data loading and statistical analysis of transaction data
- **Data Preprocessing**: Standardization, normalization, and feature scaling
- **Class Imbalance Handling**: SMOTE resampling technique to balance legitimate vs. fraudulent transactions
- **Model Training**: Logistic Regression classifier optimized for fraud detection
- **Model Evaluation**: Comprehensive metrics including confusion matrix, classification report, and ROC-AUC score
- **Model Persistence**: Save and load trained models for deployment

## 📦 Requirements

- Python 3.7+
- pandas
- numpy
- scikit-learn
- matplotlib
- seaborn
- imbalanced-learn
- joblib

## 🚀 Installation

1. **Clone or download the project**
   ```bash
   cd "4 - Credit Card Fraud Detection (ML)"
   ```

2. **Install required packages**
   ```bash
   pip install -r requirements.txt
   ```

3. **Ensure the data file is present**
   - Place `creditcard.csv` in the `data/` directory

## 💻 Usage

Run the complete fraud detection pipeline:

```bash
python app.py
```

This will execute the following steps:
1. Load and explore the credit card transaction data
2. Preprocess features and target variable
3. Apply SMOTE to handle class imbalance
4. Train the Logistic Regression model
5. Evaluate model performance with detailed metrics
6. Save the trained model for future predictions

## 📁 Project Structure

```
├── app.py                       # Main pipeline entry point
├── requirements.txt             # Project dependencies
├── README.md                    # Project documentation
├── data/
│   └── creditcard.csv           # Credit card transaction dataset
├── models/                      # Directory for saved models
└── src/
    ├── __init__.py
    ├── data_loader.py           # Data loading and splitting functions
    ├── preprocessing.py         # Feature preprocessing and scaling
    ├── imbalance_handler.py    # SMOTE implementation for class balance
    ├── train.py                 # Model training logic
    ├── evaluate.py              # Model evaluation metrics
    └── utils.py                 # Utility functions (model saving/loading)
```

## 🔧 Module Descriptions

### `data_loader.py`
Handles loading the credit card CSV dataset and splitting features from target variable.

### `preprocessing.py`
Applies feature scaling and normalization to standardize input data for optimal model performance.

### `imbalance_handler.py`
Implements SMOTE (Synthetic Minority Over-sampling Technique) to balance the imbalanced fraud detection dataset.

### `train.py`
Trains a Logistic Regression classifier with optimized hyperparameters (liblinear solver, 500 max iterations).

### `evaluate.py`
Evaluates model performance using:
- Confusion Matrix
- Classification Report (Precision, Recall, F1-Score)
- ROC-AUC Score

### `utils.py`
Provides utility functions for saving and loading trained models for deployment.

## 📊 Model Details

**Algorithm**: Logistic Regression
- **Solver**: liblinear
- **Max Iterations**: 500
- **Resampling Technique**: SMOTE (to handle class imbalance)

## 📈 Evaluation Metrics

The model is evaluated using the following metrics:
- **Confusion Matrix**: Shows true positives, false positives, true negatives, and false negatives
- **Precision**: Percentage of predicted frauds that are actually fraudulent
- **Recall**: Percentage of actual frauds that were correctly identified
- **F1-Score**: Harmonic mean of precision and recall
- **ROC-AUC Score**: Area under the Receiver Operating Characteristic curve

## 🎯 Expected Output

When you run `app.py`, you'll see:
- Original class distribution of transactions
- Model training confirmation
- Confusion matrix
- Detailed classification report
- ROC-AUC score indicating model performance

## 📝 Notes

- The pipeline automatically handles class imbalance using SMOTE, which is crucial for fraud detection
- The trained model is saved in the `models/` directory for reuse
- Warnings are filtered to keep the output clean and readable

## 🔜 Future Enhancements

- Experiment with other classifiers (Random Forest, XGBoost, etc.)
- Implement hyperparameter tuning with GridSearchCV
- Add cross-validation for robust performance estimation
- Create a prediction API for real-time fraud detection
- Implement feature importance analysis

## 📄 License

This project is part of the 30-day Machine Learning Project series.

---

**Created**: February 2026  
**Purpose**: Credit Card Fraud Detection using Machine Learning
