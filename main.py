import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report

# Load dataset
data = pd.read_csv("heart_dataset.csv")

print("Dataset Preview:")
print(data.head())

# Features and target
X = data[['Age', 'Sex', 'Cholesterol', 'BloodPressure']]
y = data['HeartDisease']

# Split dataset into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Initialize models
lr = LogisticRegression(max_iter=200)
knn = KNeighborsClassifier()
dt = DecisionTreeClassifier()

# Train models
lr.fit(X_train, y_train)
knn.fit(X_train, y_train)
dt.fit(X_train, y_train)

# Predictions
pred_lr = lr.predict(X_test)
pred_knn = knn.predict(X_test)
pred_dt = dt.predict(X_test)

# Accuracy comparison
print("\nAccuracy Comparison")
print("Logistic Regression:", accuracy_score(y_test, pred_lr))
print("KNN:", accuracy_score(y_test, pred_knn))
print("Decision Tree:", accuracy_score(y_test, pred_dt))

# F1 Score comparison
print("\nF1 Score Comparison")
print("Logistic Regression:", f1_score(y_test, pred_lr))
print("KNN:", f1_score(y_test, pred_knn))
print("Decision Tree:", f1_score(y_test, pred_dt))

# Confusion Matrix
print("\nConfusion Matrix - Logistic Regression")
print(confusion_matrix(y_test, pred_lr))

print("\nConfusion Matrix - KNN")
print(confusion_matrix(y_test, pred_knn))

print("\nConfusion Matrix - Decision Tree")
print(confusion_matrix(y_test, pred_dt))

# Classification Report
print("\nClassification Report - Logistic Regression")
print(classification_report(y_test, pred_lr))

print("\nClassification Report - KNN")
print(classification_report(y_test, pred_knn))

print("\nClassification Report - Decision Tree")
print(classification_report(y_test, pred_dt))