import pandas as pd
import warnings
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier
)
from sklearn.metrics import accuracy_score

warnings.filterwarnings("ignore")

# ==========================
# Load Dataset
# ==========================
data = pd.read_csv("Placement.csv")

# ==========================
# Data Preprocessing
# ==========================
data = data.drop(["sl_no", "salary"], axis=1)

data["ssc_b"] = data["ssc_b"].map({
    "Central": 1,
    "Others": 0
})

data["hsc_b"] = data["hsc_b"].map({
    "Central": 1,
    "Others": 0
})

data["hsc_s"] = data["hsc_s"].map({
    "Science": 2,
    "Commerce": 1,
    "Arts": 0
})

data["degree_t"] = data["degree_t"].map({
    "Sci&Tech": 2,
    "Comm&Mgmt": 1,
    "Others": 0
})

data["specialisation"] = data[
    "specialisation"
].map({
    "Mkt&HR": 1,
    "Mkt&Fin": 0
})

data["workex"] = data["workex"].map({
    "Yes": 1,
    "No": 0
})

data["status"] = data["status"].map({
    "Placed": 1,
    "Not Placed": 0
})

# ==========================
# Features & Target
# ==========================
X = data.drop("status", axis=1)
y = data["status"]

# ==========================
# Train-Test Split
# ==========================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# ==========================
# Models
# ==========================
models = {
    "Logistic Regression":
        LogisticRegression(),

    "SVM":
        SVC(probability=True),

    "KNN":
        KNeighborsClassifier(),

    "Decision Tree":
        DecisionTreeClassifier(),

    "Random Forest":
        RandomForestClassifier(),

    "Gradient Boosting":
        GradientBoostingClassifier()
}

# ==========================
# Train & Evaluate Models
# ==========================
scores = {}

print("\nModel Accuracies:\n")

for name, model in models.items():

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    acc = accuracy_score(
        y_test,
        y_pred
    ) * 100

    scores[name] = acc

    print(f"{name}: {acc:.2f}%")

# ==========================
# Best Model Selection
# ==========================
best_model_name = max(
    scores,
    key=scores.get
)

best_model = models[
    best_model_name
]

print(
    f"\nBest Model: "
    f"{best_model_name}"
)

# ==========================
# Save Best Model
# ==========================
joblib.dump(
    best_model,
    "model_campus_placement.pkl"
)

print(
    "Best model saved successfully!"
)

# ==========================
# Load Saved Model
# ==========================
model = joblib.load(
    "model_campus_placement.pkl"
)

# ==========================
# New Student Data
# ==========================
new_data = pd.DataFrame({
    "gender": [0],
    "ssc_p": [67.0],
    "ssc_b": [0],
    "hsc_p": [91.0],
    "hsc_b": [0],
    "hsc_s": [1],
    "degree_p": [58.0],
    "degree_t": [2],
    "workex": [0],
    "etest_p": [55.0],
    "specialisation": [1],
    "mba_p": [58.8]
})

# ==========================
# Prediction
# ==========================
prediction = model.predict(
    new_data
)

# Probability
if hasattr(
    model,
    "predict_proba"
):
    probability = (
        model.predict_proba(
            new_data
        )[0][1]
    )
else:
    probability = None

# ==========================
# Final Result
# ==========================
if prediction[0] == 1:

    print("\nPlaced ✅")

    if probability is not None:
        print(
            f"Placement Probability:"
            f" {probability:.2f}"
        )

else:

    print("\nNot Placed ❌")

    if probability is not None:
        print(
            f"Placement Probability:"
            f" {probability:.2f}"
        )

        