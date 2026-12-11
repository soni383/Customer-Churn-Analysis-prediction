"""
Customer Churn Analysis & Prediction Model
End-to-End Data Sanitization, Feature Engineering, Exploratory Analysis,
and Supervised Classification Pipeline.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
)
from xgboost import XGBClassifier


def load_and_clean_data(filepath: str) -> pd.DataFrame:
    """Loads raw customer data, coerces TotalCharges, and validates schema."""
    df = pd.read_csv(filepath)
    print(f"Loaded dataset with shape: {df.shape}")

    # Coerce TotalCharges from string/object to numeric (handles whitespace ' ' entries)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    missing_count = df["TotalCharges"].isna().sum()
    print(f"Missing TotalCharges after coercion (tenure == 0 accounts): {missing_count}")

    # Impute missing TotalCharges for newly onboarded accounts (tenure == 0) with 0.0
    df["TotalCharges"] = df["TotalCharges"].fillna(0.0)

    # Verify unique customerIDs and zero duplicate rows
    assert df["customerID"].nunique() == len(df), "Duplicate customerIDs detected!"
    assert df.duplicated().sum() == 0, "Duplicate rows detected!"

    # Map binary target flag (1 = Churned 'Yes', 0 = Retained 'No')
    df["Churn_Flag"] = df["Churn"].map({"Yes": 1, "No": 0})
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Creates lifecycle cohorts, service stickiness index, and spend ratio features."""
    df = df.copy()

    # 1. Tenure Lifecycle Cohorts
    bins_tenure = [-1, 12, 24, 48, 120]
    labels_tenure = ["0-12 Months", "13-24 Months", "25-48 Months", "49-72 Months"]
    df["tenure_group"] = pd.cut(df["tenure"], bins=bins_tenure, labels=labels_tenure)

    # 2. Ecosystem Stickiness Index (count of active add-on / multi-line / streaming services: 0-8)
    service_cols = [
        "PhoneService",
        "MultipleLines",
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies",
    ]
    df["total_services"] = (df[service_cols] == "Yes").sum(axis=1)

    # 3. Average Monthly Spend Ratio (current MonthlyCharges vs. implied historical average)
    implied_avg_spend = np.where(
        df["tenure"] > 0, df["TotalCharges"] / df["tenure"], df["MonthlyCharges"]
    )
    df["avg_charge_ratio"] = np.where(
        implied_avg_spend > 0, df["MonthlyCharges"] / implied_avg_spend, 1.0
    )

    return df


def print_eda_summary(df: pd.DataFrame) -> None:
    """Outputs key univariate and bivariate churn statistics and MRR exposure."""
    total_customers = len(df)
    churned_count = df["Churn_Flag"].sum()
    retained_count = total_customers - churned_count
    churn_rate = (churned_count / total_customers) * 100

    avg_bill_churned = df.loc[df["Churn_Flag"] == 1, "MonthlyCharges"].mean()
    avg_bill_retained = df.loc[df["Churn_Flag"] == 0, "MonthlyCharges"].mean()
    lost_mrr = df.loc[df["Churn_Flag"] == 1, "MonthlyCharges"].sum()

    print("\n--- Baseline Attrition & Financial Exposure ---")
    print(f"Total Subscribers: {total_customers:,}")
    print(f"Retained: {retained_count:,} ({100 - churn_rate:.2f}%) | Churned: {churned_count:,} ({churn_rate:.2f}%)")
    print(f"Avg Monthly Bill (Churned): ${avg_bill_churned:.2f} vs. (Retained): ${avg_bill_retained:.2f}")
    print(f"Monthly Recurring Revenue (MRR) Lost: ${lost_mrr:,.2f} (${lost_mrr * 12:,.2f} annualized)")

    print("\n--- Churn Rate by Key Segments ---")
    for col in ["Contract", "PaymentMethod", "InternetService", "tenure_group", "OnlineSecurity", "TechSupport"]:
        summary = (
            df.groupby(col, observed=False)["Churn_Flag"]
            .agg(Total="count", Churned="sum", Churn_Rate=lambda x: round(x.mean() * 100, 1))
        )
        print(f"\nSegment: {col}")
        print(summary.to_string())


def generate_eda_plots(df: pd.DataFrame, output_prefix: str = "churn_eda") -> None:
    """Generates and saves publication-grade EDA charts."""
    sns.set_style("whitegrid")

    # 1. Contract Type & Payment Method Churn Rates
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    contract_churn = df.groupby("Contract")["Churn_Flag"].mean().mul(100).reindex(
        ["Month-to-month", "One year", "Two year"]
    )
    sns.barplot(x=contract_churn.index, y=contract_churn.values, ax=axes[0], palette=["#dc2626", "#f59e0b", "#10b981"])
    axes[0].set_title("Churn Rate by Contract Type", fontweight="bold")
    axes[0].set_ylabel("Churn Rate (%)")
    axes[0].set_ylim(0, 55)
    for i, v in enumerate(contract_churn.values):
        axes[0].text(i, v + 1.2, f"{v:.1f}%", ha="center", fontweight="bold")

    payment_churn = df.groupby("PaymentMethod")["Churn_Flag"].mean().mul(100).sort_values(ascending=False)
    sns.barplot(x=payment_churn.index, y=payment_churn.values, ax=axes[1], palette=["#dc2626", "#3b82f6", "#10b981", "#1e3a8a"])
    axes[1].set_title("Churn Rate by Payment Method", fontweight="bold")
    axes[1].set_ylabel("Churn Rate (%)")
    axes[1].set_ylim(0, 55)
    axes[1].tick_params(axis="x", rotation=15)
    for i, v in enumerate(payment_churn.values):
        axes[1].text(i, v + 1.2, f"{v:.1f}%", ha="center", fontweight="bold")

    plt.tight_layout()
    plt.savefig(f"{output_prefix}_contract_payment.png", dpi=300)
    plt.close()

    # 2. Monthly Charges KDE Distribution by Churn Status
    plt.figure(figsize=(8, 4.5))
    sns.kdeplot(data=df[df["Churn_Flag"] == 0], x="MonthlyCharges", fill=True, label="Retained (No)", color="#1e3a8a")
    sns.kdeplot(data=df[df["Churn_Flag"] == 1], x="MonthlyCharges", fill=True, label="Churned (Yes)", color="#dc2626")
    plt.title("Monthly Charges Distribution: Retained vs. Churned Subscribers", fontweight="bold")
    plt.xlabel("Monthly Charges ($)")
    plt.ylabel("Density")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{output_prefix}_monthly_charges_kde.png", dpi=300)
    plt.close()


def preprocess_for_ml(df: pd.DataFrame):
    """Encodes categorical features, performs stratified 80/20 split, and scales numerical features."""
    model_df = df.drop(columns=["customerID", "Churn", "tenure_group"]).copy()

    # Map binary Yes/No features to 1/0
    binary_cols = ["Partner", "Dependents", "PhoneService", "PaperlessBilling"]
    for col in binary_cols:
        model_df[col] = model_df[col].map({"Yes": 1, "No": 0})

    # One-hot encode multi-class nominal attributes
    multi_cat_cols = [
        "gender",
        "MultipleLines",
        "InternetService",
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies",
        "Contract",
        "PaymentMethod",
    ]
    model_df = pd.get_dummies(model_df, columns=multi_cat_cols, drop_first=True, dtype=int)

    X = model_df.drop(columns=["Churn_Flag"])
    y = model_df["Churn_Flag"]

    # Stratified 80/20 Train-Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    # Fit StandardScaler strictly on training data to prevent data leakage
    num_cols = ["tenure", "MonthlyCharges", "TotalCharges", "total_services", "avg_charge_ratio"]
    scaler = StandardScaler()
    X_train[num_cols] = scaler.fit_transform(X_train[num_cols])
    X_test[num_cols] = scaler.transform(X_test[num_cols])

    return X_train, X_test, y_train, y_test


def train_and_evaluate_models(X_train, X_test, y_train, y_test):
    """Trains Logistic Regression, Random Forest, Gradient Boosting, and XGBoost classifiers."""
    neg_count = (y_train == 0).sum()
    pos_count = (y_train == 1).sum()
    scale_pos_weight = neg_count / pos_count

    models = {
        "Logistic Regression": LogisticRegression(
            C=1.0, class_weight="balanced", max_iter=1000, random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            learning_rate=0.05, n_estimators=150, max_depth=3, random_state=42
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1,
        ),
    }

    results = []
    trained_models = {}

    for name, clf in models.items():
        clf.fit(X_train, y_train)
        trained_models[name] = clf

        y_pred = clf.predict(X_test)
        y_prob = clf.predict_proba(X_test)[:, 1]

        results.append({
            "Model": name,
            "Accuracy (%)": round(accuracy_score(y_test, y_pred) * 100, 1),
            "Precision (%)": round(precision_score(y_test, y_pred, zero_division=0) * 100, 1),
            "Recall (%)": round(recall_score(y_test, y_pred, zero_division=0) * 100, 1),
            "F1-Score (%)": round(f1_score(y_test, y_pred, zero_division=0) * 100, 1),
            "ROC-AUC (%)": round(roc_auc_score(y_test, y_prob) * 100, 1),
        })

    benchmark_df = pd.DataFrame(results)
    print("\n=== Hold-Out Test Set Model Benchmark (N = 1,409) ===")
    print(benchmark_df.to_string(index=False))

    # Threshold Tuning on Optimal XGBoost Model (Threshold = 0.35 to maximize Recall)
    xgb_model = trained_models["XGBoost"]
    xgb_probs = xgb_model.predict_proba(X_test)[:, 1]
    custom_threshold = 0.35
    y_pred_tuned = (xgb_probs >= custom_threshold).astype(int)

    print(f"\n=== XGBoost Classification Report (Threshold = {custom_threshold}) ===")
    print(classification_report(y_test, y_pred_tuned, target_names=["Retained (0)", "Churned (1)"]))

    # Feature Importance Extraction
    importances = pd.Series(xgb_model.feature_importances_, index=X_train.columns).sort_values(ascending=False)
    print("\n=== Top 10 Predictive Churn Drivers (XGBoost Feature Gain) ===")
    print(importances.head(10).round(3).to_string())

    return benchmark_df, trained_models


if __name__ == "__main__":
    # Execute end-to-end analytical and predictive pipeline
    raw_df = load_and_clean_data("Customer_Churn.csv")
    enriched_df = engineer_features(raw_df)
    print_eda_summary(enriched_df)
    generate_eda_plots(enriched_df)

    X_tr, X_te, y_tr, y_te = preprocess_for_ml(enriched_df)
    train_and_evaluate_models(X_tr, X_te, y_tr, y_te)