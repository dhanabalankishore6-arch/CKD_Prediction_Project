import os
import warnings
warnings.filterwarnings("ignore")

import joblib
import shap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve
)
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
import tensorflow as tf

from utils.preprocessing import (
    load_data,
    preprocess_training_data,
    save_preprocessing_objects
)


def build_dnn(input_dim: int):
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(input_dim,)),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(1, activation="sigmoid")
    ])

    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )
    return model


def evaluate_model(name, model, X_test, y_test, is_dnn=False):
    """
    Evaluate a model and return metrics.
    """
    if is_dnn:
        y_prob = model.predict(X_test, verbose=0).ravel()
        y_pred = (y_prob >= 0.5).astype(int)
    else:
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

    results = {
        "Model": name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1-Score": f1_score(y_test, y_pred),
        "ROC-AUC": roc_auc_score(y_test, y_prob)
    }

    return results, y_prob


def plot_model_comparison(results_df, save_path="static/model_comparison.png"):
    plt.figure(figsize=(10, 6))
    plt.bar(results_df["Model"], results_df["Accuracy"])
    plt.title("Model Accuracy Comparison")
    plt.xlabel("Model")
    plt.ylabel("Accuracy")
    plt.ylim(0, 1.05)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def plot_roc_curves(curve_data, y_test, save_path="static/roc_curve.png"):
    plt.figure(figsize=(8, 6))

    for name, y_prob in curve_data.items():
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        auc_score = roc_auc_score(y_test, y_prob)
        plt.plot(fpr, tpr, label=f"{name} (AUC = {auc_score:.2f})")

    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.title("ROC Curve Comparison")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def explain_with_shap(model, X_train, feature_names, save_path="static/shap_summary.png"):
    """
    SHAP explanation for tree model.
    """
    try:
        sample = pd.DataFrame(X_train, columns=feature_names)

        if hasattr(model, "feature_importances_"):
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(sample)

            plt.figure()
            shap.summary_plot(shap_values, sample, show=False)
            plt.tight_layout()
            plt.savefig(save_path, bbox_inches="tight")
            plt.close()
    except Exception as e:
        print(f"SHAP generation skipped: {e}")


def main():
    os.makedirs("models", exist_ok=True)
    os.makedirs("static", exist_ok=True)

    print("Loading dataset...")
    df = load_data("dataset/kidney_disease.csv")

    print("Preprocessing dataset...")
    X, y, scaler, label_encoders, feature_columns = preprocess_training_data(df)

    save_preprocessing_objects(scaler, label_encoders, feature_columns, save_dir="models")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    all_results = []
    curve_data = {}

    print("Training SVM...")
    svm_params = {
        "C": [0.1, 1, 10],
        "kernel": ["linear", "rbf"]
    }
    svm_grid = GridSearchCV(
        SVC(probability=True),
        svm_params,
        cv=3,
        scoring="accuracy",
        n_jobs=-1
    )
    svm_grid.fit(X_train, y_train)
    svm_model = svm_grid.best_estimator_
    joblib.dump(svm_model, "models/svm_model.pkl")
    svm_result, svm_prob = evaluate_model("SVM", svm_model, X_test, y_test)
    all_results.append(svm_result)
    curve_data["SVM"] = svm_prob

    print("Training Random Forest...")
    rf_params = {
        "n_estimators": [100, 200],
        "max_depth": [None, 5, 10],
        "min_samples_split": [2, 5]
    }
    rf_grid = GridSearchCV(
        RandomForestClassifier(random_state=42),
        rf_params,
        cv=3,
        scoring="accuracy",
        n_jobs=-1
    )
    rf_grid.fit(X_train, y_train)
    rf_model = rf_grid.best_estimator_
    joblib.dump(rf_model, "models/rf_model.pkl")
    rf_result, rf_prob = evaluate_model("Random Forest", rf_model, X_test, y_test)
    all_results.append(rf_result)
    curve_data["Random Forest"] = rf_prob

    print("Training XGBoost...")
    xgb_params = {
        "n_estimators": [100, 200],
        "max_depth": [3, 5],
        "learning_rate": [0.05, 0.1]
    }
    xgb_grid = GridSearchCV(
        XGBClassifier(
            eval_metric="logloss",
            random_state=42
        ),
        xgb_params,
        cv=3,
        scoring="accuracy",
        n_jobs=-1
    )
    xgb_grid.fit(X_train, y_train)
    xgb_model = xgb_grid.best_estimator_
    joblib.dump(xgb_model, "models/xgb_model.pkl")
    xgb_result, xgb_prob = evaluate_model("XGBoost", xgb_model, X_test, y_test)
    all_results.append(xgb_result)
    curve_data["XGBoost"] = xgb_prob

    print("Training Deep Neural Network...")
    dnn_model = build_dnn(X_train.shape[1])
    dnn_model.fit(
        X_train, y_train,
        validation_split=0.1,
        epochs=30,
        batch_size=16,
        verbose=0
    )
    dnn_model.save("models/dnn_model.h5")
    dnn_result, dnn_prob = evaluate_model("DNN", dnn_model, X_test, y_test, is_dnn=True)
    all_results.append(dnn_result)
    curve_data["DNN"] = dnn_prob

    results_df = pd.DataFrame(all_results)
    results_df.to_csv("models/model_results.csv", index=False)

    print("\nModel Performance:\n")
    print(results_df)

    plot_model_comparison(results_df)
    plot_roc_curves(curve_data, y_test)

    # SHAP using best tree model between RF and XGB
    best_tree_model_name = max(
        [rf_result, xgb_result],
        key=lambda x: x["ROC-AUC"]
    )["Model"]

    best_tree_model = rf_model if best_tree_model_name == "Random Forest" else xgb_model
    print(f"\nGenerating SHAP summary using {best_tree_model_name}...")
    explain_with_shap(best_tree_model, X_train, feature_columns)

    print("\nTraining completed successfully.")
    print("Saved files:")
    print("- models/svm_model.pkl")
    print("- models/rf_model.pkl")
    print("- models/xgb_model.pkl")
    print("- models/dnn_model.h5")
    print("- models/scaler.pkl")
    print("- models/label_encoders.pkl")
    print("- models/feature_columns.pkl")
    print("- models/model_results.csv")
    print("- static/model_comparison.png")
    print("- static/roc_curve.png")
    print("- static/shap_summary.png")


if __name__ == "__main__":
    main()