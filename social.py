import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_curve, auc
from sklearn.preprocessing import StandardScaler

# -----------------------------
# 1. Load Dataset
# -----------------------------
data = pd.read_csv("sma.csv")

# -----------------------------
# 2. Define Features & Target
# -----------------------------
X = data.drop(columns=["SMA_Scale (Class_Lebel)", "SMA_Scale_value"])
y = data["SMA_Scale (Class_Lebel)"]

# -----------------------------
# 3. Train-Test Split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# -----------------------------
# 4. Scaling
# -----------------------------
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# -----------------------------
# 5. Define Models
# -----------------------------
lr = LogisticRegression(max_iter=1000)
dt = DecisionTreeClassifier(random_state=42)
rf = RandomForestClassifier(n_estimators=100, random_state=42)
svm = SVC(probability=True)
knn = KNeighborsClassifier()

# -----------------------------
# 6. Ensemble Model (Voting)
# -----------------------------
ensemble_model = VotingClassifier(
    estimators=[
        ('lr', lr),
        ('dt', dt),
        ('rf', rf),
        ('svm', svm),
        ('knn', knn)
    ],
    voting='hard'
)

# -----------------------------
# 7. Train Ensemble
# -----------------------------
ensemble_model.fit(X_train, y_train)

# -----------------------------
# 8. Predict
# -----------------------------
y_pred = ensemble_model.predict(X_test)

# -----------------------------
# 9. Accuracy & Report
# -----------------------------
print("Ensemble Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# -----------------------------
# 10. Confusion Matrix
# -----------------------------
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title("Confusion Matrix Heatmap")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# -----------------------------
# 11. Cross Validation
# -----------------------------
cv_scores = cross_val_score(ensemble_model, X, y, cv=5)

plt.figure()
plt.plot(cv_scores, marker='o')
plt.title("Cross-Validation Scores")
plt.ylabel("Accuracy")
plt.xlabel("Fold")
plt.show()

print("CV Mean Accuracy:", np.mean(cv_scores))

# -----------------------------
# 12. Model Comparison (Same as Figure)
# -----------------------------
models = {
    "Logistic Regression": lr,
    "Decision Tree": dt,
    "Random Forest": rf,
    "SVM": svm,
    "KNN": knn
}

scores = {}

for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    scores[name] = accuracy_score(y_test, pred)

plt.figure(figsize=(8,5))
plt.bar(scores.keys(), scores.values())
plt.title("Model Accuracy Comparison")
plt.ylabel("Accuracy")
plt.xticks(rotation=30)
plt.show()

# -----------------------------
# 13. Feature Importance (Random Forest)
# -----------------------------
rf.fit(X_train, y_train)

rf_importance = pd.Series(
    rf.feature_importances_,
    index=data.drop(columns=["SMA_Scale (Class_Lebel)", "SMA_Scale_value"]).columns
).sort_values(ascending=False)

plt.figure(figsize=(8,5))
rf_importance.head(10).plot(kind='bar')
plt.title("Top 10 Feature Importance - Random Forest")
plt.ylabel("Importance Score")
plt.show()


# -----------------------------
# 14. Feature Importance (Decision Tree)
# -----------------------------
dt.fit(X_train, y_train)

dt_importance = pd.Series(
    dt.feature_importances_,
    index=data.drop(columns=["SMA_Scale (Class_Lebel)", "SMA_Scale_value"]).columns
).sort_values(ascending=False)

plt.figure(figsize=(8,5))
dt_importance.head(10).plot(kind='bar')
plt.title("Top 10 Feature Importance - Decision Tree")
plt.ylabel("Importance Score")
plt.show()


# -----------------------------
# 15. Feature Importance (Logistic Regression)
# -----------------------------
lr.fit(X_train, y_train)

lr_importance = pd.Series(
    np.abs(lr.coef_[0]),
    index=data.drop(columns=["SMA_Scale (Class_Lebel)", "SMA_Scale_value"]).columns
).sort_values(ascending=False)

plt.figure(figsize=(8,5))
lr_importance.head(10).plot(kind='bar')
plt.title("Top 10 Feature Importance - Logistic Regression")
plt.ylabel("Coefficient Magnitude")
plt.show()