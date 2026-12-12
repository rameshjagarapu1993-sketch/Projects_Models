from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier


TARGET_COLUMN = "churned_next_quarter"
NUMERIC_MEDIAN_COLUMNS = ["logins_last_30d", "avg_csat", "nps_score"]


def load_data(input_path: Path) -> pd.DataFrame:
    df = pd.read_csv(input_path)
    missing = {TARGET_COLUMN} - set(df.columns)
    if missing:
        raise ValueError(f"Missing required column: {TARGET_COLUMN}")
    if "customer_id" not in df.columns:
        raise ValueError("Missing required column: customer_id")
    return df


def clean_and_engineer(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = df.copy()
    if "industry" in cleaned.columns:
        cleaned["industry"] = cleaned["industry"].fillna("Unknown")

    for column in NUMERIC_MEDIAN_COLUMNS:
        if column in cleaned.columns:
            cleaned[column] = cleaned[column].fillna(cleaned[column].median())

    cleaned["logins_per_active_user"] = (
        cleaned["logins_last_30d"] / (cleaned["active_users"] + 1)
    )
    cleaned["bill_per_active_user"] = (
        cleaned["monthly_bill_inr"] / (cleaned["active_users"] + 1)
    )
    cleaned["bot_convos_per_active_user"] = (
        cleaned["bot_conversations_last_30d"] / (cleaned["active_users"] + 1)
    )
    cleaned["tickets_per_month_tenure"] = (
        cleaned["support_tickets_last_90d"] / (cleaned["tenure_months"] + 1)
    )
    return cleaned


def make_preprocessor(features: pd.DataFrame) -> tuple[ColumnTransformer, list[str], list[str]]:
    numeric_columns = features.select_dtypes(include=["int64", "float64", "int32", "float32"]).columns.tolist()
    categorical_columns = features.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_columns),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_columns),
        ]
    )
    return preprocessor, numeric_columns, categorical_columns


def candidate_models(y_train: pd.Series) -> dict[str, Any]:
    scale_pos_weight = (len(y_train) - int(y_train.sum())) / max(int(y_train.sum()), 1)
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=42
        ),
        "Decision Tree": DecisionTreeClassifier(
            class_weight="balanced", random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            class_weight="balanced", random_state=42
        ),
        "XGBoost": XGBClassifier(
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            random_state=42,
        ),
    }


def evaluate_models(
    features: pd.DataFrame,
    target: pd.Series,
) -> tuple[
    pd.DataFrame,
    dict[str, Pipeline],
    pd.DataFrame,
    pd.DataFrame,
    pd.Series,
    pd.Series,
]:
    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.2,
        stratify=target,
        random_state=42,
    )
    preprocessor, _, _ = make_preprocessor(features)
    models = candidate_models(y_train)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    cv_results: dict[str, dict[str, float]] = {}
    fitted_pipelines: dict[str, Pipeline] = {}

    for name, model in models.items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", model),
            ]
        )
        scores = cross_validate(
            pipeline,
            x_train,
            y_train,
            cv=cv,
            scoring=["accuracy", "precision", "recall", "f1", "roc_auc"],
        )
        cv_results[name] = {
            "Accuracy": float(scores["test_accuracy"].mean()),
            "Precision": float(scores["test_precision"].mean()),
            "Recall": float(scores["test_recall"].mean()),
            "F1-Score": float(scores["test_f1"].mean()),
            "ROC-AUC": float(scores["test_roc_auc"].mean()),
        }

        pipeline.fit(x_train, y_train)
        fitted_pipelines[name] = pipeline

    cv_df = pd.DataFrame(cv_results).T
    return cv_df, fitted_pipelines, x_train, x_test, y_train, y_test


def run_analysis(
    input_path: Path,
    output_dir: Path,
    threshold: float = 0.3,
) -> dict[str, Any]:
    df = load_data(input_path)
    cleaned = clean_and_engineer(df)
    features = cleaned.drop(columns=["customer_id", TARGET_COLUMN])
    target = cleaned[TARGET_COLUMN]

    cv_df, fitted_pipelines, _, x_test, _, y_test = evaluate_models(features, target)
    best_pipeline = fitted_pipelines["XGBoost"]
    probabilities = best_pipeline.predict_proba(x_test)[:, 1]
    predictions = (probabilities >= threshold).astype(int)

    metrics = {
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(y_test, predictions),
        "Recall": recall_score(y_test, predictions),
        "F1": f1_score(y_test, predictions),
        "ROC-AUC": roc_auc_score(y_test, probabilities),
    }

    predictions_df = pd.DataFrame(
        {
            "Actual_Class": y_test.to_numpy(),
            "Predicted_Probability": probabilities,
            "Final_Prediction": predictions,
        }
    )

    matrix = confusion_matrix(y_test, predictions)
    matrix_df = pd.DataFrame(
        matrix,
        index=["Actual Low Risk (0)", "Actual High Risk (1)"],
        columns=["Predicted Low Risk (0)", "Predicted High Risk (1)"],
    )

    encoded_feature_names = best_pipeline.named_steps[
        "preprocessor"
    ].get_feature_names_out()
    importances = best_pipeline.named_steps["model"].feature_importances_
    importance_df = pd.DataFrame(
        {
            "Feature": [name.split("__")[-1] for name in encoded_feature_names],
            "Importance": importances,
        }
    ).sort_values("Importance", ascending=False)

    output_dir.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(output_dir / "cleaned_data.csv", index=False)
    cleaned.to_csv(output_dir / "engineered_features.csv", index=False)
    predictions_df.to_csv(output_dir / "test_predictions.csv", index=False)
    matrix_df.to_csv(output_dir / "confusion_matrix.csv")
    cv_df.to_csv(output_dir / "model_comparison.csv")
    importance_df.to_csv(output_dir / "top_feature_importance.csv", index=False)

    with pd.ExcelWriter(output_dir / "Customer_Churn_Analysis.xlsx") as writer:
        cleaned.to_excel(writer, sheet_name="Cleaned Data", index=False)
        cleaned.to_excel(writer, sheet_name="Engineered Features", index=False)
        predictions_df.to_excel(writer, sheet_name="Test Predictions", index=False)
        matrix_df.to_excel(writer, sheet_name="Confusion Matrix")
        cv_df.to_excel(writer, sheet_name="Model Comparison Metrics")
        importance_df.head(15).to_excel(
            writer, sheet_name="Top Feature Importance", index=False
        )

    plot_precision_recall(y_test, probabilities, threshold, metrics, output_dir)
    plot_feature_importance(importance_df, output_dir)
    plot_confusion_matrix(matrix, threshold, output_dir)

    return {
        "cv_results": cv_df,
        "metrics": metrics,
        "confusion_matrix": matrix_df,
        "feature_importance": importance_df,
    }


def plot_precision_recall(
    y_test: pd.Series,
    probabilities: np.ndarray,
    threshold: float,
    metrics: dict[str, float],
    output_dir: Path,
) -> None:
    precisions, recalls, thresholds = precision_recall_curve(y_test, probabilities)
    threshold_idx = int(np.argmin(np.abs(thresholds - threshold)))

    plt.figure(figsize=(8, 6))
    plt.plot(recalls, precisions, color="darkorange", lw=2, label="XGBoost PR Curve")
    plt.plot(
        recalls[threshold_idx],
        precisions[threshold_idx],
        "go",
        markersize=10,
        label=(
            f"Custom Threshold {threshold}\n"
            f"(Recall: {metrics['Recall']:.2%}, "
            f"Precision: {metrics['Precision']:.2%})"
        ),
    )
    plt.xlabel("Recall (Sensitivity to High Risk)")
    plt.ylabel("Precision (Exactness of Flags)")
    plt.title("Precision-Recall Curve")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(loc="lower left")
    plt.xlim([0.0, 1.05])
    plt.ylim([0.0, 1.05])
    plt.tight_layout()
    plt.savefig(output_dir / "precision_recall_curve.png", dpi=150)
    plt.close()


def plot_feature_importance(importance_df: pd.DataFrame, output_dir: Path) -> None:
    top_features = importance_df.head(20).sort_values("Importance")
    plt.figure(figsize=(10, 8))
    sns.barplot(
        x="Importance",
        y="Feature",
        data=top_features,
        palette="viridis",
        hue="Feature",
        legend=False,
    )
    plt.title("Top 20 Feature Importances from Final XGBoost Model")
    plt.tight_layout()
    plt.savefig(output_dir / "feature_importance.png", dpi=150)
    plt.close()


def plot_confusion_matrix(
    matrix: np.ndarray,
    threshold: float,
    output_dir: Path,
) -> None:
    labels = np.asarray(
        [
            "True Neg (No Churn)",
            "False Pos (Alarm)",
            "False Neg (Missed)",
            "True Pos (Churn)",
        ]
    ).reshape(2, 2)
    annotations = np.empty_like(labels)
    total = matrix.sum()
    for index, value in np.ndenumerate(matrix):
        annotations[index] = f"{labels[index]}\n{value:d}\n{value / total:.2%}"

    plt.figure(figsize=(8, 6))
    sns.heatmap(
        matrix,
        annot=annotations,
        fmt="",
        cmap="Blues",
        cbar=False,
        xticklabels=["Predicted No Churn (0)", "Predicted Churn (1)"],
        yticklabels=["Actual No Churn (0)", "Actual Churn (1)"],
    )
    plt.title(f"Final XGBoost Confusion Matrix (Threshold = {threshold})")
    plt.tight_layout()
    plt.savefig(output_dir / "confusion_matrix.png", dpi=150)
    plt.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Customer churn analysis using an XGBoost classification pipeline."
    )
    parser.add_argument(
        "input",
        nargs="?",
        type=Path,
        default=Path("A1_customer_churn.csv"),
        help="CSV dataset path (default: A1_customer_churn.csv)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("output"),
        help="Output directory (default: output)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.3,
        help="High-risk probability threshold (default: 0.3)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.input.exists():
        raise FileNotFoundError(
            f"Dataset not found: {args.input}. "
            "Place A1_customer_churn.csv beside this script or pass its path."
        )

    results = run_analysis(args.input, args.output, args.threshold)
    print("\n--- Cross-validation comparison ---")
    print(results["cv_results"].round(4))
    print("\n--- Final XGBoost metrics ---")
    for name, value in results["metrics"].items():
        print(f"{name}: {value:.4f}")
    print("\n--- Confusion matrix ---")
    print(results["confusion_matrix"])
    print(f"\nOutputs written to: {args.output.resolve()}")


if __name__ == "__main__":
    main()
