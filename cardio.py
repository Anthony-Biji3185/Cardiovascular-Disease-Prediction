import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.model_selection import cross_val_score

from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC

from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report



df = pd.read_csv(
    r"C:\Users\antho\Documents\summer vacation learning\AI Minior Project Codes\cardio_train.csv",
    sep=";"
)

df['age'] = (df['age'] / 365).astype(int)

print("\nFirst 5 Records:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nColumns:")
print(df.columns)



print("\nDataset Info:")
print(df.info())

print("\nStatistical Summary:")
print(df.describe())



print("\nMissing Values:")
print(df.isnull().sum())



print("\nDuplicate Rows:")
print(df.duplicated().sum())

df.drop_duplicates(inplace=True)



plt.figure(figsize=(6,4))
sns.countplot(x='cardio', data=df)
plt.title("Cardiovascular Disease Distribution")
plt.show()



plt.figure(figsize=(8,5))
plt.hist(df['age'], bins=20)
plt.title("Age Distribution")
plt.xlabel("Age (Years)")
plt.ylabel("Count")
plt.show()



plt.figure(figsize=(6,4))
sns.countplot(x='gender', data=df)
plt.title("Gender Distribution")
plt.show()



plt.figure(figsize=(6,4))
sns.countplot(x='cholesterol', data=df)
plt.title("Cholesterol Levels")
plt.show()



plt.figure(figsize=(6,4))
sns.countplot(x='gluc', data=df)
plt.title("Glucose Levels")
plt.show()



plt.figure(figsize=(12,8))

sns.heatmap(
    df.corr(),
    annot=True,
    cmap="coolwarm"
)

plt.title("Correlation Matrix")
plt.show()

corr_target = df.corr()['cardio'].sort_values(
    ascending=False
)

print("\nCorrelation with Target:")
print(corr_target)



X = df.drop(['cardio', 'id'], axis=1)

y = df['cardio']



X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)



scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)



lr = LogisticRegression(max_iter=1000)

lr.fit(X_train, y_train)

lr_pred = lr.predict(X_test)

lr_acc = accuracy_score(y_test, lr_pred)



knn = KNeighborsClassifier(n_neighbors=5)

knn.fit(X_train, y_train)

knn_pred = knn.predict(X_test)

knn_acc = accuracy_score(y_test, knn_pred)



dt = DecisionTreeClassifier(random_state=42)

dt.fit(X_train, y_train)

dt_pred = dt.predict(X_test)

dt_acc = accuracy_score(y_test, dt_pred)



rf = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf.fit(X_train, y_train)

rf_pred = rf.predict(X_test)

rf_acc = accuracy_score(y_test, rf_pred)

from sklearn.model_selection import cross_val_score

cv_scores = cross_val_score(
    rf,
    X,
    y,
    cv=5,
    scoring='accuracy'
)

print(
    "\nRandom Forest Cross Validation Accuracy:",
    cv_scores.mean()
)
feature_importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': rf.feature_importances_
})

feature_importance = feature_importance.sort_values(
    by='Importance',
    ascending=False
)

plt.figure(figsize=(10,6))

sns.barplot(
    x='Importance',
    y='Feature',
    data=feature_importance
)

plt.title("Feature Importance")
plt.show()



svm = LinearSVC(max_iter=3000)

svm.fit(X_train, y_train)

svm_pred = svm.predict(X_test)

svm_acc = accuracy_score(y_test, svm_pred)



results = pd.DataFrame({
    "Model": [
        "Logistic Regression",
        "KNN",
        "Decision Tree",
        "Random Forest",
        "SVM"
    ],
    "Accuracy": [
        lr_acc,
        knn_acc,
        dt_acc,
        rf_acc,
        svm_acc
    ]
})

results = results.sort_values(
    by="Accuracy",
    ascending=False
)

print("\nAccuracy Comparison")
print(results)


plt.figure(figsize=(10,5))

sns.barplot(
    x="Model",
    y="Accuracy",
    data=results
)

plt.title("Model Accuracy Comparison")
plt.xticks(rotation=20)
plt.show()




best_model = results.iloc[0]["Model"]

print("\nBest Model =", best_model)

print("Best Accuracy =", results.iloc[0]["Accuracy"])

if best_model == "Logistic Regression":
    best_pred = lr_pred

elif best_model == "KNN":
    best_pred = knn_pred

elif best_model == "Decision Tree":
    best_pred = dt_pred

elif best_model == "Random Forest":
    best_pred = rf_pred

else:
    best_pred = svm_pred

cm = confusion_matrix(y_test, best_pred)



plt.figure(figsize=(6,5))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues'
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()



print("\nClassification Report")

print(
    classification_report(
        y_test,
        best_pred
    )
)

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score
)

print(
    "\nPrecision:",
    precision_score(y_test, best_pred)
)

print(
    "Recall:",
    recall_score(y_test, best_pred)
)

print(
    "F1 Score:",
    f1_score(y_test, best_pred)
)