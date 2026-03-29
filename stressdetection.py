# ==============================
# 1. IMPORT LIBRARIES
# ==============================
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

import matplotlib.pyplot as plt
import seaborn as sns


# ==============================
# 2. LOAD DATASET
# ==============================
df = pd.read_csv("C:/Users/Chinni/Downloads/archive/Sleep_health_and_lifestyle_dataset.csv") # <-- file name check

print("Dataset Loaded ✅")
print(df.head())


# ==============================
# 3. DATA CLEANING
# ==============================

# Drop unnecessary column
df = df.drop("Person ID", axis=1)

# Split Blood Pressure column
df[["Systolic", "Diastolic"]] = df["Blood Pressure"].str.split("/", expand=True)

df["Systolic"] = df["Systolic"].astype(int)
df["Diastolic"] = df["Diastolic"].astype(int)

df = df.drop("Blood Pressure", axis=1)

# Remove missing values
df = df.dropna()


# ==============================
# 4. ENCODE CATEGORICAL DATA
# ==============================
le = LabelEncoder()

categorical_cols = ["Gender", "Occupation", "BMI Category", "Sleep Disorder"]

for col in categorical_cols:
    df[col] = le.fit_transform(df[col])


# ==============================
# 5. FEATURES & TARGET
# ==============================
X = df.drop("Stress Level", axis=1)
y = df["Stress Level"]


# ==============================
# 6. CONVERT TARGET TO CLASSES
# ==============================
def stress_category(x):
    if x <= 3:
        return 0   # Low
    elif x <= 6:
        return 1   # Medium
    else:
        return 2   # High

y = y.apply(stress_category)


# ==============================
# 7. FEATURE SCALING
# ==============================
scaler = StandardScaler()
X = scaler.fit_transform(X)


# ==============================
# 8. TRAIN TEST SPLIT
# ==============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# ==============================
# 9. RANDOM FOREST MODEL
# ==============================
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    random_state=42
)

model.fit(X_train, y_train)


# ==============================
# 10. PREDICTIONS
# ==============================
y_pred = model.predict(X_test)


# ==============================
# 11. RESULTS
# ==============================
print("\n✅ Accuracy:", accuracy_score(y_test, y_pred))

print("\n📊 Classification Report:\n")
print(classification_report(y_test, y_pred))


# ==============================
# 12. CONFUSION MATRIX
# ==============================
cm = confusion_matrix(y_test, y_pred)

sns.heatmap(cm, annot=True, fmt='d')
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()


# ==============================
# 13. FEATURE IMPORTANCE
# ==============================
features = df.drop("Stress Level", axis=1).columns
importances = model.feature_importances_

plt.figure(figsize=(8,6))
plt.barh(features, importances)
plt.title("Feature Importance")
plt.show()


# ==============================
# 14. SAMPLE PREDICTION
# ==============================
sample = X_test[0].reshape(1, -1)
prediction = model.predict(sample)

print("\n🎯 Sample Prediction (0=Low,1=Medium,2=High):", prediction)