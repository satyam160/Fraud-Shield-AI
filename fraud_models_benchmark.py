"""
=============================================================================
Credit Card Fraud Detection: Multi-Model Benchmark & Comparative Evaluation
=============================================================================
Compares 4 distinct modeling paradigms:
1. Custom NumPy Multi-Layer Perceptron (Our from-scratch Deep Neural Net)
2. Scikit-Learn MLPClassifier (Industry reference neural network)
3. Random Forest Classifier (Tree ensemble baseline)
4. Logistic Regression (Linear baseline with balanced class weights)

Calculates:
- Precision, Recall (Sensitivity), Specificity, F1-Score
- ROC-AUC & Average Precision (PR-AUC)
- Confusion Matrices (TP, FP, TN, FN)
- Training & Inference Latency
- Net Financial Value & Cost Impact Analysis
- Saves results to 'benchmark_results.json' for the interactive Web UI
=============================================================================
"""

import time
import json
import numpy as np
import pandas as pd
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    precision_score, recall_score, f1_score, roc_auc_score,
    average_precision_score, confusion_matrix, accuracy_score
)

from data_generator import generate_credit_card_data, prepare_data_pipeline
from fraud_mlp_numpy import FraudMLP


def evaluate_model_performance(name, y_true, y_pred, y_probs, train_time, infer_time):
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()

    precision = float(precision_score(y_true, y_pred, zero_division=0))
    recall = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    accuracy = float(accuracy_score(y_true, y_pred))
    roc_auc = float(roc_auc_score(y_true, y_probs)) if len(np.unique(y_true)) > 1 else 0.5
    pr_auc = float(average_precision_score(y_true, y_probs)) if len(np.unique(y_true)) > 1 else 0.0

    avg_fraud_loss = 500.0
    review_cost = 10.0
    prevented_loss = tp * avg_fraud_loss
    missed_loss = fn * avg_fraud_loss
    review_overhead = fp * review_cost
    net_savings = prevented_loss - review_overhead

    return {
        "model_name": name,
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "roc_auc": round(roc_auc, 4),
        "pr_auc": round(pr_auc, 4),
        "confusion_matrix": {
            "tp": int(tp),
            "fp": int(fp),
            "tn": int(tn),
            "fn": int(fn)
        },
        "financial_impact": {
            "prevented_loss_usd": round(prevented_loss, 2),
            "missed_fraud_loss_usd": round(missed_loss, 2),
            "review_overhead_usd": round(review_overhead, 2),
            "net_savings_usd": round(net_savings, 2)
        },
        "latency": {
            "train_time_sec": round(train_time, 3),
            "infer_time_ms_per_1k": round(infer_time * 1000, 2)
        }
    }


def run_comprehensive_benchmark():
    print("=" * 75)
    print("RUNNING MULTI-MODEL CREDIT CARD FRAUD DETECTION BENCHMARK SUITE")
    print("=" * 75)

    # 1. Dataset generation
    df = generate_credit_card_data(n_samples=15000, fraud_ratio=0.015, random_state=42)
    X_train, X_test, y_train, y_test, pos_weight, _ = prepare_data_pipeline(df, test_size=0.25)
    n_test = len(y_test)

    results = []

    # -------------------------------------------------------------------------
    # Model 1: Custom Pure NumPy MLP
    # -------------------------------------------------------------------------
    print("\n[1/4] Training Custom Pure NumPy MLP...")
    custom_mlp = FraudMLP(
        layer_sizes=[30, 32, 16, 1],
        activation="relu",
        optimizer="adam",
        learning_rate=0.005,
        random_state=42
    )
    t0 = time.time()
    custom_mlp.fit(X_train, y_train, epochs=35, batch_size=256, pos_weight=pos_weight, verbose=False)
    custom_train_time = time.time() - t0

    t0 = time.time()
    custom_probs = custom_mlp.predict_proba(X_test)
    custom_infer_time = (time.time() - t0) / (n_test / 1000.0)
    custom_preds = custom_mlp.predict(X_test)

    res1 = evaluate_model_performance(
        "Custom NumPy MLP", y_test, custom_preds, custom_probs, custom_train_time, custom_infer_time
    )
    results.append(res1)
    custom_mlp.save("fraud_mlp_weights.json")

    # -------------------------------------------------------------------------
    # Model 2: Scikit-Learn MLPClassifier
    # -------------------------------------------------------------------------
    print("[2/4] Training Scikit-Learn MLPClassifier...")
    sklearn_mlp = MLPClassifier(
        hidden_layer_sizes=(32, 16),
        activation="relu",
        solver="adam",
        max_iter=100,
        random_state=42
    )
    t0 = time.time()
    sklearn_mlp.fit(X_train, y_train)
    sk_train_time = time.time() - t0

    t0 = time.time()
    sk_probs = sklearn_mlp.predict_proba(X_test)[:, 1]
    sk_infer_time = (time.time() - t0) / (n_test / 1000.0)
    sk_preds = sklearn_mlp.predict(X_test)

    res2 = evaluate_model_performance(
        "Scikit-Learn MLP", y_test, sk_preds, sk_probs, sk_train_time, sk_infer_time
    )
    results.append(res2)

    # -------------------------------------------------------------------------
    # Model 3: Random Forest Classifier (Class Weighted)
    # -------------------------------------------------------------------------
    print("[3/4] Training Random Forest Classifier (Balanced)...")
    rf = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
    t0 = time.time()
    rf.fit(X_train, y_train)
    rf_train_time = time.time() - t0

    t0 = time.time()
    rf_probs = rf.predict_proba(X_test)[:, 1]
    rf_infer_time = (time.time() - t0) / (n_test / 1000.0)
    rf_preds = rf.predict(X_test)

    res3 = evaluate_model_performance(
        "Random Forest", y_test, rf_preds, rf_probs, rf_train_time, rf_infer_time
    )
    results.append(res3)

    # -------------------------------------------------------------------------
    # Model 4: Logistic Regression (Balanced Baseline)
    # -------------------------------------------------------------------------
    print("[4/4] Training Logistic Regression Baseline (Balanced)...")
    lr = LogisticRegression(class_weight="balanced", max_iter=300, random_state=42)
    t0 = time.time()
    lr.fit(X_train, y_train)
    lr_train_time = time.time() - t0

    t0 = time.time()
    lr_probs = lr.predict_proba(X_test)[:, 1]
    lr_infer_time = (time.time() - t0) / (n_test / 1000.0)
    lr_preds = lr.predict(X_test)

    res4 = evaluate_model_performance(
        "Logistic Regression", y_test, lr_preds, lr_probs, lr_train_time, lr_infer_time
    )
    results.append(res4)

    # -------------------------------------------------------------------------
    # Print Benchmark Summary Table
    # -------------------------------------------------------------------------
    print("\n" + "=" * 90)
    print(f"{'Model':<22} | {'Recall':<8} | {'Precision':<10} | {'F1':<7} | {'ROC-AUC':<8} | {'Net Value':<12}")
    print("-" * 90)
    for r in results:
        print(
            f"{r['model_name']:<22} | "
            f"{r['recall']*100:>6.2f}% | "
            f"{r['precision']*100:>8.2f}% | "
            f"{r['f1_score']:>7.4f} | "
            f"{r['roc_auc']:>8.4f} | "
            f"${r['financial_impact']['net_savings_usd']:>10,.2f}"
        )
    print("=" * 90)

    # Save benchmark to JSON
    benchmark_file = "benchmark_results.json"
    with open(benchmark_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[INFO] Complete benchmark results saved to '{benchmark_file}'")

    return results


if __name__ == "__main__":
    run_comprehensive_benchmark()
