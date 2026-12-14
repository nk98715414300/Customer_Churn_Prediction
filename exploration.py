import pandas as pd
import numpy as np
import joblib
import seaborn as sns
import matplotlib.pyplot as mlt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score,average_precision_score, precision_recall_curve
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.pipeline import Pipeline

df = pd.read_csv("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")
print("Duplicate Rows:", df.duplicated().sum())
print("First 5 rows:")
print(df.head())

print("\nDataset shape:")
print(df.shape)

print("\nDataset information:")
print(df.info())

print("\nMissing values:")
print(df.isnull().sum())

print("Empty values in TotalCharges:")

empty_values = (
    df["TotalCharges"].str.strip() == ""
).sum()

print(empty_values)

print("\nChurn Distribution:")
print(df["Churn"].value_counts())

# Find rows with empty TotalCharges

empty_rows = df[df["TotalCharges"].str.strip() == ""]

print(empty_rows[
    ["customerID", "tenure", "MonthlyCharges", "TotalCharges", "Churn"]
])

# Convert empty strings into NaN
df["TotalCharges"] = df["TotalCharges"].str.strip()

df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)

#Replace missing TotalCharges with 0
df["TotalCharges"] = df["TotalCharges"].fillna(0)

#Check results
print("Missing values after cleaning:")
print(df.isnull().sum())

print("\nTotalCharges data type:")
print(df["TotalCharges"].dtype)

print("\nCleaned dataset:")
print(df[["tenure", "MonthlyCharges", "TotalCharges"]].head())

# Contract type vs Churn
mlt.figure(figsize=(8, 5))

sns.countplot(
    data=df,
    x="Contract",
    hue="Churn"
)

mlt.title("Customer Churn by contract Type")
mlt.xlabel("Contract Type")
mlt.ylabel("Number of Customers")
mlt.show()

print(
    df.groupby("Contract")["Churn"].value_counts(normalize=True).mul(100)
)

# Monthly Charges vs Churn
mlt.figure(figsize=(8, 5))

sns.boxplot(
    data=df,
    x="Churn",
    y="MonthlyCharges"
)

mlt.title("Monthly Charges vs Customer Churn")
mlt.xlabel("Churn")
mlt.ylabel("Monthly Charges")
mlt.show()

# Tenure vs Churn
mlt.figure(figsize=(8, 5))

sns.boxplot(
    data=df,
    x="Churn",
    y="tenure"
)

mlt.title("Customer Tenure vs Churn")
mlt.xlabel("Churn")
mlt.ylabel("Tenure (Months)")
mlt.show()

# Remove customer ID
df = df.drop("customerID", axis=1)

print("Updated dataset:")
print(df.head())

print("\nUpdated shape:")
print(df.shape)

# Find categorical columns
categorical_columns = df.select_dtypes(
    include="str"
).columns

print("categorical columns:")
print(categorical_columns)

print("\nNumber of categorical columns:")
print(len(categorical_columns))

# Separate features and target

X = df.drop("Churn", axis=1)
y = df["Churn"]

print("Features shape:", X.shape)
print("Target shape:", y.shape)

print("\nTarget values:")
print(y.value_counts())

# Convert target into numerical values
y = y.map({"No": 0, "Yes": 1})

# Identify categorical and numerical columns
categorical_features = X.select_dtypes(
    include="str"
).columns

numerical_features = X.select_dtypes(
    include="number"
).columns

# First split: 80% training pool, 20% final test
X_train_pool, X_test, y_train_pool, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Second split: 75% of training pool for training, 25% for validation
X_train, X_val, y_train, y_val = train_test_split(X_train_pool, y_train_pool, test_size=0.25, random_state=42, stratify=y_train_pool)

# Create preprocessing transformer
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(),
         numerical_features),
         ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
    ]
)

# Fit only on training data
X_train_processed = preprocessor.fit_transform(X_train)

X_val_processed = preprocessor.transform(X_val)

# Transform test data without fitting again
X_test_processed = preprocessor.transform(X_test)

print("Original training shape:", X_train.shape)
print("Processed training shape:", X_train_processed.shape)

print("Original testing shape:", X_test.shape)
print("Processed testing shape:", X_test_processed.shape)


# Create model
model = LogisticRegression(max_iter=1000)

# Train model
model.fit(X_train_processed, y_train)

# Make predictions
y_pred = model.predict(X_test_processed)

# Evaluate model
print("Accuracy:", accuracy_score(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Logistic Regression with balanced  class weights

balanced_model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced"
)

# Train
balanced_model.fit(X_train_processed, y_train)

# Predict
balanced_pred = balanced_model.predict(X_test_processed)

# Evaluate
print("Balanced Model Accuracy:")
print(accuracy_score(y_test, balanced_pred))

print("\nConfusion matrix:\n", confusion_matrix(y_test, balanced_pred))
print("\nClassification Report:\n", classification_report(y_test, balanced_pred, digits=3))

# Create Random Forest model
rf_model = RandomForestClassifier(
    n_estimators=200,
    max_depth=12,
    min_samples_split=5,
    class_weight="balanced",
    n_jobs=-1
)

# Train model
rf_model.fit(X_train_processed, y_train)

# Make Predictions
rf_pred = rf_model.predict(X_test_processed)

# Evaluate
print("Random Forest Accuracy:\n", accuracy_score(y_test, rf_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, rf_pred))
print("\nClassification Report:\n", classification_report(y_test, rf_pred, digits=3))

xgb_model = XGBClassifier(
    n_estimators=200,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric="logloss",
    random_state=42
)

# Train
xgb_model.fit(X_train_processed, y_train)

# predict
xgb_pred = xgb_model.predict(X_test_processed)

# Evaluate
print("XGBoost Accuracy:\n", accuracy_score(y_test, xgb_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, xgb_pred))
print("\nClassification report:\n", classification_report(y_test, xgb_pred, digits=3))

scale_weight = (
    (y_train == 0).sum() /
    (y_train == 1).sum()
)

xgb_balanced = XGBClassifier(
    n_estimators=200,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=scale_weight,
    eval_metric="logloss",
    random_state=42
)

xgb_balanced.fit(X_train_processed, y_train)

xgb_balanced_pred = xgb_balanced.predict(X_test_processed)

print("Accuracy:\n", accuracy_score(y_test, xgb_balanced_pred))
print("\nConfusion matrix:\n", confusion_matrix(y_test, xgb_balanced_pred))
print("\nClassification Report:\n", classification_report(y_test, xgb_balanced_pred, digits=3))

# Get probability of class 1 (Churn)
xgb_val_prob = xgb_balanced.predict_proba(X_val_processed)[:, 1]

# Calculate ROC-AUC
auc_score = roc_auc_score(y_val, xgb_val_prob)

print("Balanced XGBoost ROC-AUC:", auc_score)

models = {
    "Logistic Regression": model,
    "Balanced Logistic Regression": balanced_model,
    "Random Forest": rf_model,
    "XGBoost": xgb_model,
    "Balanced XGBoost": xgb_balanced
}

for name, mode in models.items():
    probabilities = mode.predict_proba(X_test_processed)[:, 1]
    auc = roc_auc_score(y_test, probabilities)

    print(name, "ROC-AUC:", round(auc, 4))

pr_auc = average_precision_score(y_val, xgb_val_prob)
print("Balanced XGBoost PR-AUC:", pr_auc)

precision, recall, thresholds = precision_recall_curve(y_val, xgb_val_prob)

for i in range(0, len(thresholds), 100):
    print("Thresholds:", round(thresholds[i], 2), "Precision:", round(precision[i], 3), "Recall:", round(recall[i], 3))

f1_scores = (
    2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-10)
)
best_index = np.argmax(f1_scores)

print("Best Thresholds:", thresholds[best_index])
print("Best F1 Score:", f1_scores[best_index])
print("Precision:", precision[best_index])
print("Recall:", recall[best_index])

best_thresholds = thresholds[best_index]

# Final evaluation on untouched test data
xgb_test_prob = xgb_balanced.predict_proba(X_test_processed)[:, 1]

y_test_pred = (xgb_test_prob >= best_thresholds).astype(int)

print("\nFinal Test Evaluation")
print("Threshold:", best_thresholds)
print("Accuracy:", accuracy_score(y_test, y_test_pred))
print("\nConfusion matrix:", confusion_matrix(y_test, y_test_pred))
print("\nClassification Report:", classification_report(y_test,  y_test_pred))

churn_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", xgb_balanced)
])

# Train the complete pipeline using original data
churn_pipeline.fit(X_train, y_train)

print("Complete pipeline tained successfully!")

model_data = {
    "model": churn_pipeline,
    "thresholds": best_thresholds
}

joblib.dump(model_data, "customer_churn_model.pkl")

print("Model saved successfully!")

loaded_data = joblib.load("customer_churn_model.pkl")

loaded_model = loaded_data["model"]
saved_thresholds = loaded_data["thresholds"]
print("Model loaded successfully!")
print("Threshold:", saved_thresholds)


def predict_customer(customer_data):

    customer_df = pd.DataFrame([customer_data])

    probability = loaded_model.predict_proba(customer_df)[0][1]

    if probability >= saved_thresholds:
        result = "Customer may Churn"
    else:
        result = "Customer may Stay"

    print("Churn Probability:", round(probability * 100,2 ), "%")
    print("Prediction:", result)

def get_customer_details():

    print("\nEnter Customer Details")
    print("-----------------------")

    customer = {
    "gender": input("Gender (Male/Female): "),
    "SeniorCitizen": int(input("Senior Citizen (0/1): ")),
    "Partner": input("Partner (Yes/No): "),
    "Dependents": input("Dependent (Yes/No): "),
    "tenure": int(input("Tenure (months): ")),
    "PhoneService": input("Phone Service (Yes/No): "),
    "MultipleLines": input("Multiple Lines (Yes/No/No phone service): "),
    "InternetService": input("Internet Service (DSL/Fibre optic/No): "),
    "OnlineSecurity": input("Online Security (Yes/No/No internet service): "),
    "OnlineBackup": input("Online Backup (Yes/No/No internet service): "),
    "DeviceProtection": input("Device Protection (Yes/No/No internet sevice): "),
    "TechSupport": input("Tech Support (Yes/No/No internet service): "),
    "StreamingTV": input("Streaming TV (Yes/No/No internet service): "),
    "StreamingMovies": input("Streaming movies (Yes/No/No internet service): "),
    "Contract": input("Contract (month-to-month/One year/Two year): "),
    "PaperlessBilling": input("Paperless Billing (Yes/No): "),
    "PaymentMethod": input("Patment Method: "),
    "MonthlyCharges": float(input("Monthly Charges: ")),
    "TotalCharges": float(input("Total Charges: "))
    }

    return customer

customer = get_customer_details()
predict_customer(customer)