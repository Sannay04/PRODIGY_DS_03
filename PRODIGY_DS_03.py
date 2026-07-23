# ==========================================================
# PRODIGY INFOTECH - DATA SCIENCE INTERNSHIP
# TASK 03 - Decision Tree Classifier
# ==========================================================

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# ----------------------------------------------------------
# Locate Dataset
# ----------------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_FOLDER = os.path.join(BASE_DIR, "data")

csv_file = None

# Search inside data folder
if os.path.exists(DATA_FOLDER):
    for file in os.listdir(DATA_FOLDER):
        if file.lower().endswith(".csv") and "bank-additional-full" in file.lower():
            csv_file = os.path.join(DATA_FOLDER, file)
            break

# Search current folder if needed
if csv_file is None:
    for file in os.listdir(BASE_DIR):
        if file.lower().endswith(".csv") and "bank-additional-full" in file.lower():
            csv_file = os.path.join(BASE_DIR, file)
            break

if csv_file is None:
    raise FileNotFoundError("bank-additional-full.csv not found.")

print("Dataset Found:")
print(csv_file)

# ----------------------------------------------------------
# Load Dataset
# ----------------------------------------------------------

df = pd.read_csv(csv_file, sep=";")

print("\nDataset Loaded Successfully!")

print("\nShape :", df.shape)

print("\nFirst Five Rows")
print(df.head())

print("\nMissing Values")
print(df.isnull().sum())

# ----------------------------------------------------------
# Handle Unknown Values
# ----------------------------------------------------------

df.replace("unknown", pd.NA, inplace=True)

for col in df.columns:
    if df[col].dtype == "object":
        df[col] = df[col].fillna(df[col].mode()[0])

# ----------------------------------------------------------
# One-Hot Encoding
# ----------------------------------------------------------

df = pd.get_dummies(df, drop_first=True)

# ----------------------------------------------------------
# Features & Target
# ----------------------------------------------------------

X = df.drop("y_yes", axis=1)

y = df["y_yes"]

# ----------------------------------------------------------
# Split Dataset
# ----------------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# ----------------------------------------------------------
# Decision Tree Model
# ----------------------------------------------------------

model = DecisionTreeClassifier(
    criterion="entropy",
    max_depth=6,
    random_state=42
)

model.fit(X_train, y_train)

# ----------------------------------------------------------
# Prediction
# ----------------------------------------------------------

y_pred = model.predict(X_test)

# ----------------------------------------------------------
# Accuracy
# ----------------------------------------------------------

accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy : {:.2f}%".format(accuracy * 100))

# ----------------------------------------------------------
# Classification Report
# ----------------------------------------------------------

print("\nClassification Report\n")
print(classification_report(y_test, y_pred))

# ----------------------------------------------------------
# Confusion Matrix
# ----------------------------------------------------------

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6,5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues"
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.tight_layout()

plt.savefig("confusion_matrix.png", dpi=300)

plt.show()

# ----------------------------------------------------------
# Feature Importance
# ----------------------------------------------------------

importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

plt.figure(figsize=(12,8))

sns.barplot(
    data=importance.head(15),
    x="Importance",
    y="Feature"
)

plt.title("Top 15 Important Features")

plt.tight_layout()

plt.savefig("feature_importance.png", dpi=300)

plt.show()

# ----------------------------------------------------------
# Decision Tree
# ----------------------------------------------------------

plt.figure(figsize=(25,12))

plot_tree(
    model,
    feature_names=X.columns,
    class_names=["No", "Yes"],
    filled=True,
    rounded=True,
    fontsize=8
)

plt.tight_layout()

plt.savefig("decision_tree.png", dpi=300)

plt.show()

print("\nTask Completed Successfully!")

print("\nGenerated Files")
print("1. confusion_matrix.png")
print("2. feature_importance.png")
print("3. decision_tree.png")