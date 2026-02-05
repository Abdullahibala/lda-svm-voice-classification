# =========================================================
# CMP5130 - Assignment 4
# LDA Feature Reduction & SVM Classification
# =========================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC

from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay


# =========================================================
# 1. LOAD DATASET
# =========================================================

# Make sure voice.csv is in the same folder
df = pd.read_csv("voice.csv")

print("Dataset Shape:", df.shape)
print(df.head())

# =========================================================
# 2. DATA PREPARATION
# =========================================================

X = df.drop("label", axis=1)
y = df["label"]

# Convert text labels to numeric (male/female → 0/1)
encoder = LabelEncoder()
y = encoder.fit_transform(y)

# Train-test split (30% test size)
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

# Feature scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# =========================================================
# 3. LINEAR DISCRIMINANT ANALYSIS (LDA)
# =========================================================
# NOTE: Binary classification → max LDA components = 1

lda = LinearDiscriminantAnalysis(n_components=1)
X_train_lda = lda.fit_transform(X_train_scaled, y_train)
X_test_lda = lda.transform(X_test_scaled)

print("LDA Reduced Feature Shape:", X_train_lda.shape)

# =========================================================
# TOP 10 IMPORTANT ORIGINAL FEATURES FROM LDA
# =========================================================

# LDA weight vector (shape: [n_features,])
lda_weights = lda.coef_[0]

# Absolute weights
abs_weights = np.abs(lda_weights)

# Feature names
feature_names = X.columns

# Create a DataFrame
lda_feature_importance = pd.DataFrame({
    "Feature": feature_names,
    "LDA_Weight": lda_weights,
    "Absolute_Weight": abs_weights
})

# Sort by absolute weight (descending)
lda_feature_importance = lda_feature_importance.sort_values(
    by="Absolute_Weight",
    ascending=False
)

# Select top 10
top_10_features = lda_feature_importance.head(10)

print("\nTop 10 Most Important Original Features (LDA):")
print(top_10_features)

# =========================================================
# 4. CLASSIFIERS ON LDA FEATURES
# =========================================================

def evaluate_model(model, X_test, y_test, title):
    y_pred = model.predict(X_test)

    print("\n" + "="*50)
    print(title)
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print(classification_report(y_test, y_pred))

    ConfusionMatrixDisplay.from_estimator(
        model,
        X_test,
        y_test
    )
    plt.title(title)
    plt.show()


# -------------------------
# Logistic Regression
# -------------------------
lr = LogisticRegression()
lr.fit(X_train_lda, y_train)
evaluate_model(
    lr,
    X_test_lda,
    y_test,
    "Logistic Regression (LDA Features)"
)

# -------------------------
# Decision Tree
# -------------------------
dt = DecisionTreeClassifier(random_state=42)
dt.fit(X_train_lda, y_train)
evaluate_model(
    dt,
    X_test_lda,
    y_test,
    "Decision Tree (LDA Features)"
)

# =========================================================
# 5. SUPPORT VECTOR MACHINES (ON LDA FEATURES)
# =========================================================

# -------------------------
# SVM - Linear Kernel
# -------------------------
svm_linear = SVC(kernel="linear")
svm_linear.fit(X_train_lda, y_train)
evaluate_model(
    svm_linear,
    X_test_lda,
    y_test,
    "SVM Linear Kernel (LDA Features)"
)

# -------------------------
# SVM - Polynomial Kernel (degree=3)
# -------------------------
svm_poly = SVC(kernel="poly", degree=3)
svm_poly.fit(X_train_lda, y_train)
evaluate_model(
    svm_poly,
    X_test_lda,
    y_test,
    "SVM Polynomial Kernel (Degree 3, LDA Features)"
)

# -------------------------
# SVM - RBF (Gaussian) Kernel
# -------------------------
svm_rbf = SVC(kernel="rbf")
svm_rbf.fit(X_train_lda, y_train)
evaluate_model(
    svm_rbf,
    X_test_lda,
    y_test,
    "SVM RBF Kernel (LDA Features)"
)

print("\n✅ All models trained and evaluated successfully.")
