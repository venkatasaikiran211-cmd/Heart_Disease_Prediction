"""
Heart Disease Prediction - EDA, Preprocessing, Model Training & Evaluation
Dataset: UCI Heart Disease (loaded via sklearn)
"""

import os
import pickle
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, RidgeClassifier, Lasso, ElasticNet
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report

warnings.filterwarnings("ignore")
os.makedirs("../models", exist_ok=True)
os.makedirs("../data", exist_ok=True)

# ─────────────────────────────────────────────
# STEP 1: Load Dataset
# ─────────────────────────────────────────────

def load_data():
    """Load Heart Disease dataset from OpenML and save locally."""
    data = fetch_openml(name="heart-disease", version=1, as_frame=True)
    df = data.frame
    df.to_csv("../data/heart_disease.csv", index=False)
    print("✅ Dataset loaded:", df.shape)
    print("\nColumns:", df.columns.tolist())
    print("\nData Types:\n", df.dtypes)
    print("\nSummary Statistics:\n", df.describe())
    print("\nMissing Values:\n", df.isnull().sum())
    return df

df = load_data()

# ─────────────────────────────────────────────
# STEP 2: EDA
# ─────────────────────────────────────────────

def run_eda(df):
    """Perform EDA: univariate, bivariate, heatmap, boxplots."""
    df = df.copy()
    # Convert target to binary int
    target_col = "num" if "num" in df.columns else "target"
    df[target_col] = (df[target_col].astype(float) > 0).astype(int)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("EDA Overview", fontsize=16)

    # 1. Target distribution
    sns.countplot(x=target_col, data=df, ax=axes[0, 0], palette="Set2")
    axes[0, 0].set_title("Target Distribution (0=No Disease, 1=Disease)")

    # 2. Age histogram
    sns.histplot(df["age"].dropna(), kde=True, ax=axes[0, 1], color="steelblue")
    axes[0, 1].set_title("Age Distribution")

    # 3. Correlation heatmap (numeric only)
    numeric_df = df.select_dtypes(include=[np.number])
    sns.heatmap(numeric_df.corr(), annot=True, fmt=".2f", cmap="coolwarm", ax=axes[1, 0])
    axes[1, 0].set_title("Correlation Heatmap")

    # 4. Boxplot for outlier detection
    sns.boxplot(data=numeric_df[["age", "trestbps", "chol", "thalach"]], ax=axes[1, 1])
    axes[1, 1].set_title("Outlier Detection (Boxplot)")

    plt.tight_layout()
    plt.savefig("../data/eda_overview.png", dpi=100)
    plt.show()
    print("✅ EDA complete. Plot saved to data/eda_overview.png")
    return df

df = run_eda(df)

# ─────────────────────────────────────────────
# STEP 3: Preprocessing
# ─────────────────────────────────────────────

def preprocess(df):
    """Clean, encode, scale, and split the dataset."""
    df = df.copy()

    # Binary target
    target_col = "num" if "num" in df.columns else "target"
    df[target_col] = (df[target_col].astype(float) > 0).astype(int)

    # Drop rows with too many nulls
    df.dropna(thresh=len(df.columns) - 3, inplace=True)

    # Separate numeric and categorical
    cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    cat_cols = [c for c in cat_cols if c != target_col]

    # One-hot encode categoricals
    df = pd.get_dummies(df, columns=cat_cols, drop_first=True)

    # Fill remaining numeric nulls with median
    df.fillna(df.median(numeric_only=True), inplace=True)

    X = df.drop(target_col, axis=1)
    y = df[target_col]

    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )

    # Save scaler and feature names
    pickle.dump(scaler, open("../models/scaler.pkl", "wb"))
    pickle.dump(list(X.columns), open("../models/feature_names.pkl", "wb"))

    print(f"✅ Preprocessing done. Train: {X_train.shape}, Test: {X_test.shape}")
    return X_train, X_test, y_train, y_test

X_train, X_test, y_train, y_test = preprocess(df)

# ─────────────────────────────────────────────
# STEP 4: Model Training
# ─────────────────────────────────────────────

def train_models(X_train, y_train):
    """Train Logistic, Ridge, Lasso, ElasticNet classifiers."""
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Ridge Classifier":    RidgeClassifier(alpha=1.0),
        # Lasso & ElasticNet don't natively support classification;
        # we wrap them via thresholding on continuous output
        "Lasso (Classifier)":      Lasso(alpha=0.01, max_iter=5000),
        "ElasticNet (Classifier)": ElasticNet(alpha=0.01, l1_ratio=0.5, max_iter=5000),
    }
    trained = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        trained[name] = model
        print(f"✅ Trained: {name}")
    return trained

trained_models = train_models(X_train, y_train)

# ─────────────────────────────────────────────
# STEP 5: Evaluation
# ─────────────────────────────────────────────

def evaluate_models(trained_models, X_test, y_test):
    """Evaluate all models and return comparison DataFrame."""
    results = []
    for name, model in trained_models.items():
        raw_pred = model.predict(X_test)
        # Lasso/ElasticNet return continuous values — threshold at 0.5
        y_pred = (raw_pred >= 0.5).astype(int)

        results.append({
            "Model":     name,
            "Accuracy":  round(accuracy_score(y_test, y_pred), 4),
            "Precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
            "Recall":    round(recall_score(y_test, y_pred, zero_division=0), 4),
            "F1 Score":  round(f1_score(y_test, y_pred, zero_division=0), 4),
        })

    results_df = pd.DataFrame(results).sort_values("Accuracy", ascending=False)
    print("\n📊 Model Comparison:\n", results_df.to_string(index=False))
    return results_df

results_df = evaluate_models(trained_models, X_test, y_test)

# Plot comparison
def plot_comparison(results_df):
    metrics = ["Accuracy", "Precision", "Recall", "F1 Score"]
    x = np.arange(len(results_df))
    width = 0.2

    fig, ax = plt.subplots(figsize=(12, 5))
    for i, metric in enumerate(metrics):
        ax.bar(x + i * width, results_df[metric], width, label=metric)

    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(results_df["Model"], rotation=15, ha="right")
    ax.set_ylim(0, 1.1)
    ax.set_title("Model Performance Comparison")
    ax.legend()
    plt.tight_layout()
    plt.savefig("../data/model_comparison.png", dpi=100)
    plt.show()
    print("✅ Comparison plot saved to data/model_comparison.png")

plot_comparison(results_df)

# ─────────────────────────────────────────────
# STEP 6 & 7: Best Model Selection & Save
# ─────────────────────────────────────────────

def save_best_model(results_df, trained_models):
    """Select best model by accuracy and save as pickle."""
    best_name = results_df.iloc[0]["Model"]
    best_model = trained_models[best_name]
    print(f"\n🏆 Best Model: {best_name} (Accuracy: {results_df.iloc[0]['Accuracy']})")
    pickle.dump(best_model, open("../models/model.pkl", "wb"))
    print("✅ Best model saved to models/model.pkl")
    return best_name, best_model

best_name, best_model = save_best_model(results_df, trained_models)

# ─────────────────────────────────────────────
# STEP 10: Sample Prediction Test
# ─────────────────────────────────────────────

def sample_prediction():
    """Load saved model + scaler and run a sample prediction."""
    model  = pickle.load(open("../models/model.pkl", "rb"))
    scaler = pickle.load(open("../models/scaler.pkl", "rb"))
    features = pickle.load(open("../models/feature_names.pkl", "rb"))

    # Build a sample input (all zeros as baseline)
    sample = pd.DataFrame([np.zeros(len(features))], columns=features)
    sample_scaled = scaler.transform(sample)
    raw = model.predict(sample_scaled)
    pred = int((raw[0] >= 0.5))
    label = "Heart Disease Detected" if pred == 1 else "No Heart Disease"
    print(f"\n🧪 Sample Prediction: {label}")

sample_prediction()
