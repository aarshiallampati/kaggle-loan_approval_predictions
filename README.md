# kaggle-loan_approval_predictions

import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# ------------------------------------------------
# 1️⃣ Load data
# ------------------------------------------------
base_path = "/kaggle/input"
folders = os.listdir(base_path)
dataset_path = None
for f in folders:
    folder_path = os.path.join(base_path, f)
    if os.path.exists(os.path.join(folder_path, "train.csv")) and os.path.exists(os.path.join(folder_path, "test.csv")):
        dataset_path = folder_path
        break

if dataset_path is None:
    raise FileNotFoundError("❌ train.csv or test.csv not found inside /kaggle/input.")

train = pd.read_csv(os.path.join(dataset_path, "train.csv"))
test = pd.read_csv(os.path.join(dataset_path, "test.csv"))

print("✅ Loaded datasets successfully!")
print("Train shape:", train.shape)
print("Test shape:", test.shape)

# ------------------------------------------------
# 2️⃣ Detect ID and target columns
# ------------------------------------------------
id_candidates = [c for c in train.columns if "id" in c.lower()]
id_col = id_candidates[0] if id_candidates else None
target_col = "Loan_Status" if "Loan_Status" in train.columns else train.columns[-1]

print(f"🆔 ID column detected: {id_col}")
print(f"🎯 Target column detected: {target_col}")

# ------------------------------------------------
# 3️⃣ Quick EDA
# ------------------------------------------------
print("\nMissing values:\n", train.isnull().sum())

# Target variable plot
if target_col in train.columns:
    plt.figure(figsize=(4,3))
    sns.countplot(x=train[target_col])
    plt.title("Loan Status Distribution")
    plt.show()

# Correlation heatmap
plt.figure(figsize=(6,4))
sns.heatmap(train.corr(numeric_only=True), annot=True, cmap="coolwarm")
plt.title("Feature Correlation Heatmap")
plt.show()

# ------------------------------------------------
# 4️⃣ Prepare data
# ------------------------------------------------
X = train.drop(columns=[c for c in [id_col, target_col] if c in train.columns], errors='ignore')
X_test = test.drop(columns=[id_col] if id_col in test.columns else [], errors='ignore')

# Impute missing values
imputer = SimpleImputer(strategy='most_frequent')
X = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)
X_test = pd.DataFrame(imputer.transform(X_test), columns=X_test.columns)

# Encode categorical features
le = LabelEncoder()
for col in X.columns:
    if X[col].dtype == 'object' or X[col].dtype == 'str':
        combined = pd.concat([X[col].astype(str), X_test[col].astype(str)], axis=0)
        le.fit(combined)
        X[col] = le.transform(X[col].astype(str))
        X_test[col] = le.transform(X_test[col].astype(str))

# Encode target
y = train[target_col]
if y.dtype == 'object':
    y = y.map({'Y': 1, 'N': 0}).fillna(0).astype(int)

# ------------------------------------------------
# 5️⃣ Split and train
# ------------------------------------------------
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42, class_weight='balanced')
model.fit(X_train, y_train)

# ------------------------------------------------
# 6️⃣ Evaluate
# ------------------------------------------------
y_pred = model.predict(X_val)
print("\n✅ Accuracy:", round(accuracy_score(y_val, y_pred)*100, 2), "%")
print("\nClassification Report:\n", classification_report(y_val, y_pred))

# Confusion Matrix
plt.figure(figsize=(4,3))
sns.heatmap(confusion_matrix(y_val, y_pred), annot=True, fmt='d', cmap='Blues')
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# ------------------------------------------------
# 7️⃣ Feature Importance
# ------------------------------------------------
importances = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
plt.figure(figsize=(8,4))
sns.barplot(x=importances[:10], y=importances.index[:10])
plt.title("Top 10 Important Features")
plt.show()

# ------------------------------------------------
# 8️⃣ Predict test data
# ------------------------------------------------
test_pred = model.predict(X_test)
predicted_status = np.where(test_pred == 1, 'Y', 'N')

# ------------------------------------------------
# 9️⃣ Create submission (Force Loan_ID column)
# ------------------------------------------------
if id_col and id_col in test.columns:
    submission = pd.DataFrame({
        "Loan_ID": test[id_col],
        "Loan_Status": predicted_status
    })
else:
    # If no ID column in test, create a dummy one so Kaggle accepts it
    submission = pd.DataFrame({
        "Loan_ID": [f"ID_{i+1}" for i in range(len(test_pred))],
        "Loan_Status": predicted_status
    })

submission.to_csv("submission.csv", index=False)
print("🎉 submission.csv created successfully!")
print(submission.head())
