import pandas as pd
import joblib
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.ensemble import RandomForestClassifier

# from imblearn.over_sampling import SMOTE

# Load dataset
data = pd.read_csv("data/loan_default_cleaned.csv")

features = [
    "Age",
    "Income",
    "LoanAmount",
    "CreditScore",
    "MonthsEmployed",
    "NumCreditLines",
    "InterestRate",
    "LoanTerm",
    "DTIRatio"
]

X = data[features]
y = data["Default"]

# Train test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Scale features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Apply SMOTE to balance classes
# smote = SMOTE(random_state=42)
# X_train, y_train = smote.fit_resample(X_train, y_train)

# Random Forest model
model = RandomForestClassifier(
    n_estimators=300,
    max_depth=15,
    min_samples_split=10,
    min_samples_leaf=10,
    max_features="sqrt",
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

# Get probabilities
y_prob = model.predict_proba(X_test)[:, 1]

thresholds = np.arange(0.3, 0.8, 0.05)

best_low = 0.4
best_high = 0.6
best_score = 0

for low in thresholds:
    for high in thresholds:
        if low >= high:
            continue

        y_pred = []

        for p in y_prob:
            if p >= high:
                y_pred.append(1)   # Default
            elif p < low:
                y_pred.append(0)   # Recovery
            else:
                y_pred.append(0)   # treat middle as safe for evaluation

        y_pred = np.array(y_pred)

        report = classification_report(y_test, y_pred, output_dict=True)
        recall = report["1"]["recall"]

        if recall > best_score:
            best_score = recall
            best_low = low
            best_high = high

print(f"Best Low Threshold: {best_low}")
print(f"Best High Threshold: {best_high}")

#-----working on threshold tuning dynamically----------------
# Get probabilities for class 1 (Default)
# y_prob = model.predict_proba(X_test)[:, 1]

# best_threshold = 0.5
# best_score = 0

# # Tune threshold based on recall (or F1)
# for t in np.arange(0.3, 0.7, 0.05):
#     y_pred = (y_prob > t).astype(int)
    
#     report = classification_report(y_test, y_pred, output_dict=True)
    
#     recall = report["1"]["recall"]   # focus on default class
    
#     if recall > best_score:
#         best_score = recall
#         best_threshold = t

# print(f"\nBest Threshold: {best_threshold}")
#---------------------------------------------------


#---------testing different threshold values----------------
# y_prob = model.predict_proba(X_test)[:,1]

# for t in [0.4, 0.5, 0.6, 0.7]:
#     y_pred = (y_prob > t).astype(int)
    
#     print(f"\nThreshold: {t}")
#     print(confusion_matrix(y_test, y_pred))
#     print(classification_report(y_test, y_pred))
#------------
# Predictions
train_pred = model.predict(X_train)
test_pred = model.predict(X_test)

print("\nTraining Accuracy: {:.2f}%".format(accuracy_score(y_train, train_pred) * 100))
print("Testing Accuracy: {:.2f}%".format(accuracy_score(y_test, test_pred) * 100))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, test_pred))

print("\nClassification Report:")
print(classification_report(y_test, test_pred))

# Save model
joblib.dump(model, "model/loan_model.pkl")
joblib.dump(scaler, "model/scaler.pkl")
# joblib.dump(best_threshold, "model/threshold.pkl")
joblib.dump((best_low, best_high), "model/thresholds.pkl")

print("\nModel training completed successfully.")