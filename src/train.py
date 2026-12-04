"""Model training, benchmarking, evaluation, and diagnostic plotting."""

from __future__ import annotations

import json
from time import perf_counter

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_absolute_percentage_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    root_mean_squared_error,
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline

from src.config import (
    DELAY_MODEL_FILE,
    ETA_MODEL_FILE,
    FIGURES_DIR,
    METRICS_FILE,
    RANDOM_STATE,
    TRIPS_FILE,
    ensure_directories,
)
from src.data_generator import generate_and_save_datasets
from src.features import RAW_INPUT_COLUMNS, build_preprocessor


def load_or_generate_trips() -> pd.DataFrame:
    """Load dataset from disk, or generate it if not present."""
    ensure_directories()
    if not TRIPS_FILE.exists():
        _, trips_df = generate_and_save_datasets()
        return trips_df
    return pd.read_csv(TRIPS_FILE)


def benchmark_regressors(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> tuple[str, Pipeline, list[dict]]:
    """Train and compare multiple ETA regression models."""
    candidates = {
        "Ridge Regression": (
            True,
            Ridge(alpha=1.0),
        ),
        "MLP Neural Net": (
            True,
            MLPRegressor(
                hidden_layer_sizes=(64, 32),
                max_iter=80,
                early_stopping=True,
                random_state=RANDOM_STATE,
            ),
        ),
        "Random Forest": (
            False,
            RandomForestRegressor(
                n_estimators=120,
                max_depth=16,
                min_samples_leaf=4,
                n_jobs=-1,
                random_state=RANDOM_STATE,
            ),
        ),
        "Extra Trees": (
            False,
            ExtraTreesRegressor(
                n_estimators=120,
                max_depth=18,
                min_samples_leaf=4,
                n_jobs=-1,
                random_state=RANDOM_STATE,
            ),
        ),
        "HistGradientBoosting": (
            False,
            HistGradientBoostingRegressor(
                max_iter=350,
                learning_rate=0.06,
                max_leaf_nodes=48,
                min_samples_leaf=20,
                l2_regularization=0.5,
                random_state=RANDOM_STATE,
            ),
        ),
    }

    results = []
    best_name = ""
    best_pipeline = None
    best_rmse = float("inf")

    for name, (needs_scaling, estimator) in candidates.items():
        t0 = perf_counter()
        pipe = Pipeline(
            steps=[
                ("prep", build_preprocessor(scale_numeric=needs_scaling)),
                ("model", estimator),
            ]
        )
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        elapsed = perf_counter() - t0

        mae = float(mean_absolute_error(y_test, preds))
        rmse = float(root_mean_squared_error(y_test, preds))
        r2 = float(r2_score(y_test, preds))
        mape = float(mean_absolute_percentage_error(y_test, preds) * 100.0)

        results.append(
            {
                "model": name,
                "mae_min": round(mae, 3),
                "rmse_min": round(rmse, 3),
                "r2": round(r2, 4),
                "mape_pct": round(mape, 2),
                "train_time_sec": round(elapsed, 2),
            }
        )

        if rmse < best_rmse:
            best_rmse = rmse
            best_name = name
            best_pipeline = pipe

    results.sort(key=lambda r: r["rmse_min"])
    return best_name, best_pipeline, results


def benchmark_classifiers(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> tuple[str, Pipeline, list[dict]]:
    """Train and compare multiple delay-risk binary classifiers."""
    candidates = {
        "Logistic Regression": (
            True,
            LogisticRegression(max_iter=500, random_state=RANDOM_STATE),
        ),
        "MLP Neural Net": (
            True,
            MLPClassifier(
                hidden_layer_sizes=(64, 32),
                max_iter=80,
                early_stopping=True,
                random_state=RANDOM_STATE,
            ),
        ),
        "Random Forest": (
            False,
            RandomForestClassifier(
                n_estimators=120,
                max_depth=16,
                min_samples_leaf=4,
                n_jobs=-1,
                random_state=RANDOM_STATE,
            ),
        ),
        "HistGradientBoosting": (
            False,
            HistGradientBoostingClassifier(
                max_iter=300,
                learning_rate=0.06,
                max_leaf_nodes=48,
                min_samples_leaf=20,
                l2_regularization=0.5,
                random_state=RANDOM_STATE,
            ),
        ),
    }

    results = []
    best_name = ""
    best_pipeline = None
    best_auc = -1.0

    for name, (needs_scaling, estimator) in candidates.items():
        t0 = perf_counter()
        pipe = Pipeline(
            steps=[
                ("prep", build_preprocessor(scale_numeric=needs_scaling)),
                ("model", estimator),
            ]
        )
        pipe.fit(X_train, y_train)
        probs = pipe.predict_proba(X_test)[:, 1]
        preds = (probs >= 0.5).astype(int)
        elapsed = perf_counter() - t0

        results.append(
            {
                "model": name,
                "roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
                "pr_auc": round(float(average_precision_score(y_test, probs)), 4),
                "f1": round(float(f1_score(y_test, preds)), 4),
                "precision": round(float(precision_score(y_test, preds)), 4),
                "recall": round(float(recall_score(y_test, preds)), 4),
                "accuracy": round(float(accuracy_score(y_test, preds)), 4),
                "train_time_sec": round(elapsed, 2),
            }
        )

        if results[-1]["roc_auc"] > best_auc:
            best_auc = results[-1]["roc_auc"]
            best_name = name
            best_pipeline = pipe

    results.sort(key=lambda r: r["roc_auc"], reverse=True)
    return best_name, best_pipeline, results


def save_evaluation_figures(
    trips_df: pd.DataFrame,
    X_test: pd.DataFrame,
    y_eta_test: pd.Series,
    y_delay_test: pd.Series,
    eta_model: Pipeline,
    delay_model: Pipeline,
    reg_results: list[dict],
    clf_results: list[dict],
) -> None:
    """Generate clean, thesis-ready evaluation plots in reports/figures/."""
    sns.set_theme(style="whitegrid")

    # 1. Model Comparison (ETA RMSE & Delay ROC-AUC)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    reg_df = pd.DataFrame(reg_results)
    sns.barplot(data=reg_df, x="rmse_min", y="model", hue="model", palette="Blues_r", legend=False, ax=axes[0])
    axes[0].set_title("ETA Regression Models (Lower RMSE is Better)")
    axes[0].set_xlabel("RMSE (minutes)")
    axes[0].set_ylabel("")

    clf_df = pd.DataFrame(clf_results)
    sns.barplot(data=clf_df, x="roc_auc", y="model", hue="model", palette="Greens", legend=False, ax=axes[1])
    axes[1].set_title("Delay Risk Classifiers (Higher ROC-AUC is Better)")
    axes[1].set_xlabel("ROC-AUC")
    axes[1].set_ylabel("")
    axes[1].set_xlim(0.5, 1.0)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "model_comparison.png", dpi=160)
    plt.close()

    # 2. Actual vs Predicted Duration & Residual Distribution
    eta_preds = eta_model.predict(X_test)
    residuals = y_eta_test.to_numpy() - eta_preds

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sample_idx = np.random.default_rng(RANDOM_STATE).choice(len(eta_preds), size=min(2500, len(eta_preds)), replace=False)
    axes[0].scatter(y_eta_test.iloc[sample_idx], eta_preds[sample_idx], alpha=0.35, s=14, color="#1f77b4")
    lims = [0, max(float(y_eta_test.max()), float(eta_preds.max()))]
    axes[0].plot(lims, lims, "r--", linewidth=1.5, label="Perfect Prediction")
    axes[0].set_title("Actual vs Predicted Trip Duration")
    axes[0].set_xlabel("Actual Duration (min)")
    axes[0].set_ylabel("Predicted Duration (min)")
    axes[0].legend()

    sns.histplot(residuals, bins=45, kde=True, color="#2ca02c", ax=axes[1])
    axes[1].axvline(0, color="red", linestyle="--")
    axes[1].set_title("Prediction Error (Residual) Distribution")
    axes[1].set_xlabel("Residual = Actual - Predicted (min)")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "eta_diagnostics.png", dpi=160)
    plt.close()

    # 3. ROC Curve & Confusion Matrix for Delay Risk Classifier
    delay_probs = delay_model.predict_proba(X_test)[:, 1]
    delay_preds = (delay_probs >= 0.5).astype(int)
    fpr, tpr, _ = roc_curve(y_delay_test, delay_probs)
    cm = confusion_matrix(y_delay_test, delay_preds)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].plot(fpr, tpr, linewidth=2, label=f"ROC-AUC = {roc_auc_score(y_delay_test, delay_probs):.3f}")
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.5)
    axes[0].set_title("Delay Risk Classifier ROC Curve")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend()

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["On-Time", "Delayed"],
        yticklabels=["On-Time", "Delayed"],
        ax=axes[1],
    )
    axes[1].set_title("Delay Risk Confusion Matrix")
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("Actual")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "delay_classifier_diagnostics.png", dpi=160)
    plt.close()

    # 4. Permutation Feature Importance (Top 12 raw features for ETA model)
    sub_X = X_test.iloc[:2000]
    sub_y = y_eta_test.iloc[:2000]
    perm = permutation_importance(
        eta_model, sub_X, sub_y, n_repeats=5, random_state=RANDOM_STATE, n_jobs=-1
    )
    imp_df = (
        pd.DataFrame({"feature": RAW_INPUT_COLUMNS, "importance": perm.importances_mean})
        .sort_values("importance", ascending=False)
        .head(12)
    )
    plt.figure(figsize=(9, 5.5))
    sns.barplot(data=imp_df, x="importance", y="feature", hue="feature", palette="viridis", legend=False)
    plt.title("Top 12 Most Influential Features for Trip Duration (Permutation Importance)")
    plt.xlabel("Mean R² Decrease When Permuted")
    plt.ylabel("")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "feature_importance.png", dpi=160)
    plt.close()

    # 5. Delay by Hour & Mode (Domain Insights for Thesis)
    hourly = trips_df.groupby(["hour_of_day", "mode"], as_index=False)["delay_min"].mean()
    plt.figure(figsize=(11, 5))
    sns.lineplot(data=hourly, x="hour_of_day", y="delay_min", hue="mode", marker="o")
    plt.title("Average Transit Delay by Hour of Day and Transport Mode")
    plt.xlabel("Hour of Day")
    plt.ylabel("Average Delay (min)")
    plt.xticks(range(5, 24))
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "delay_by_hour_mode.png", dpi=160)
    plt.close()


def train_all() -> dict:
    """Run full training, benchmarking, artifact saving, and evaluation."""
    trips_df = load_or_generate_trips()
    X = trips_df[RAW_INPUT_COLUMNS]
    y_eta = trips_df["actual_duration_min"]
    y_delay = trips_df["is_delayed"]

    X_train, X_test, y_eta_train, y_eta_test, y_delay_train, y_delay_test = train_test_split(
        X,
        y_eta,
        y_delay,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y_delay,
    )

    best_reg_name, best_eta_model, reg_results = benchmark_regressors(
        X_train, y_eta_train, X_test, y_eta_test
    )
    best_clf_name, best_delay_model, clf_results = benchmark_classifiers(
        X_train, y_delay_train, X_test, y_delay_test
    )

    # Save best models
    joblib.dump(best_eta_model, ETA_MODEL_FILE)
    joblib.dump(best_delay_model, DELAY_MODEL_FILE)

    # Per-mode MAE breakdown on test set
    eta_preds = best_eta_model.predict(X_test)
    mode_eval = {}
    for m in sorted(X_test["mode"].unique()):
        mask = X_test["mode"] == m
        mode_eval[m] = {
            "mae_min": round(float(mean_absolute_error(y_eta_test[mask], eta_preds[mask])), 3),
            "rmse_min": round(float(root_mean_squared_error(y_eta_test[mask], eta_preds[mask])), 3),
            "mean_actual_min": round(float(y_eta_test[mask].mean()), 2),
        }

    summary = {
        "dataset_rows": int(len(trips_df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "overall_delay_rate": round(float(y_delay.mean()), 4),
        "best_eta_model": best_reg_name,
        "best_delay_model": best_clf_name,
        "eta_benchmarks": reg_results,
        "delay_benchmarks": clf_results,
        "eta_per_mode_test": mode_eval,
    }

    with open(METRICS_FILE, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    save_evaluation_figures(
        trips_df,
        X_test,
        y_eta_test,
        y_delay_test,
        best_eta_model,
        best_delay_model,
        reg_results,
        clf_results,
    )

    return summary


if __name__ == "__main__":
    summary = train_all()
    print("=== Best Models Selected ===")
    print(f"ETA Regressor:   {summary['best_eta_model']}")
    print(f"Delay Risk Clf:  {summary['best_delay_model']}")
    print("\n=== ETA Model Benchmarks ===")
    print(pd.DataFrame(summary["eta_benchmarks"]).to_string(index=False))
    print("\n=== Delay Classifier Benchmarks ===")
    print(pd.DataFrame(summary["delay_benchmarks"]).to_string(index=False))
    print("\n=== Per-Mode Test Error (Best ETA Model) ===")
    print(pd.DataFrame(summary["eta_per_mode_test"]).T.to_string())
