Customer Churn Prediction

🚀 Live Demo

Try the deployed Customer Churn Prediction dashboard:

"Open Customer Churn Prediction App" (https://customerchurnprediction-uhqc5scprwblp84xsztufa.streamlit.app/)

The application predicts customer churn probability using a trained Machine Learning model and displays the customer's churn risk.

##📸 Project Screenshots

### Customer Churn Analytics Dashboard

![Dashboard](screenshots/dashboard.png)

### Customer Churn Prediction Result

![Prediction Result](screenshots/prediction_result.png)

A Machine Learning project that predicts whether a telecom customer is likely to leave a company (churn) using customer information and service details.

The project includes data analysis, preprocessing, model training, evaluation, and an interactive Streamlit dashboard.

Project Overview

Customer churn is an important problem for telecom companies. Identifying customers who may leave can help businesses understand customer behavior and plan retention strategies.

This project uses machine learning classification models to estimate customer churn probability.

Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost
- Joblib
- Streamlit

Dataset

Dataset: IBM Telco Customer Churn

- Total records: 7,043
- Original features: 20 customer-related columns plus the customer ID
- Target variable: "Churn"
- Target classes: Yes and No

The dataset contains information about customer demographics, services, contracts, payment methods, tenure, and charges.

Project Workflow

1. Data Collection
2. Data Cleaning
3. Exploratory Data Analysis (EDA)
4. Feature Engineering and Preprocessing
5. Train-Test Split
6. Model Training
7. Model Evaluation
8. Threshold Analysis
9. Model Saving
10. Streamlit Dashboard Development

Machine Learning Models

The following models were trained and compared:

- Logistic Regression
- Balanced Logistic Regression
- Random Forest
- XGBoost
- Balanced XGBoost

Balanced XGBoost was selected based on its evaluation results and ability to identify churn customers.

## Model Evaluation

The model was evaluated using an independent test dataset containing 1,409 customers.

The classification threshold was selected using validation data to optimize the F1-score and applied to the untouched test dataset.

Evaluation metrics include:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix
- ROC-AUC
- PR-AUC

### Balanced XGBoost -- Final Test Results

| Metric | Result |
| ---|---:|
| Accuracy | 78.07% |
| Classification Threshold | 0.6073 |

### Classification Report

| Metric | Stay (0) | Churn (1) |
|---|---:|---:|
| Precision | 0.88 | 0.57 |
| Recall | 0.82 | 0.68 |
| F1-score | 0.85 | 0.62 |

### Confusion Matrix

| | Predicted Stay | Predicted Churn
|
|---|---:|---:|
| Actual Stay | 844 | 191 |
| Actual Churn | 118 | 256 |

**Note:** ROC-AUC and PR-AUC are not included here because their final test-set values have not yet been verified.

Streamlit Dashboard

The project includes an interactive dashboard where users can enter customer details and receive:

- Churn probability
- Predicted customer status
- Risk-level indicator

The predictions are estimates, not guarantees of future customer behavior.

Installation and Setup

1. Clone the repository

git clone YOUR_GITHUB_REPOSITORY_URL

2. Open the project folder

cd Customer_Churn_Prediction

3. Create a virtual environment

python -m venv .venv

4. Activate the environment (Windows)

.venv\Scripts\activate

5. Install dependencies

pip install -r requirements.txt

6. Run the application

streamlit run app.py

Project Structure

Customer_Churn_Prediction/
│
├── data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
│
├── models/
├── notebooks/
├── src/
│
├── app.py
├── exploration.py
├── customer_churn_model.pkl
├── requirements.txt
├── README.md
└── .gitignore

Future Improvements

- Improve model performance through further experimentation.
- Validate the decision threshold using a separate validation set.
- Add more interactive visualizations.
- Improve the dashboard with additional analytics.
- Deploy the application online.

Disclaimer

This project is developed for educational and learning purposes. Predictions are based on historical dataset patterns and should not be treated as guaranteed outcomes.

Author

Developed as a practical Machine Learning project to build hands-on experience in data analysis, classification, model evaluation, and deployment using Streamlit.