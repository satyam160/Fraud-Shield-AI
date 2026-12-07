"""
=============================================================================
MASTER RUNNER: Complete Multi-Layer Perceptron (MLP) & Fraud Detection System
=============================================================================
Demonstrates the full progression of Neural Network Classifiers:
1. XOR Problem: Why Single-Layer Perceptrons fail & why MLPs are needed.
2. Iris Classifier: Multi-Class Softmax Deep MLP in pure NumPy.
3. Industry Reference: Scikit-Learn MLPClassifier benchmark.
4. PROJECT 8 (CORE): Credit Card Fraud Detection with Deep MLP in pure NumPy.
   - 30-dimensional transaction space (Time, V1-V28, Amount)
   - Weighted Binary Cross-Entropy (WBCE) handling extreme class imbalance
   - Adam optimizer, He normal initialization, optimal decision threshold tuning
5. Multi-Model Benchmark Suite: NumPy MLP vs Sklearn MLP vs Random Forest vs Logistic Regression.
6. Real-time Inference Engine & Web UI Dashboard launcher.
=============================================================================
"""

import sys
import subprocess
import argparse


def print_banner(title):
    print("\n" + "=" * 76)
    print(f"  {title.center(72)}  ")
    print("=" * 76 + "\n")


def run_pipeline():
    print_banner("PROJECT 8: CREDIT CARD FRAUD DETECTION USING DEEP MLP NEURAL NETWORKS")
    print("Welcome! This master runner validates all components of the neural network lab:")
    print("1. mlp_xor_basic.py          -> XOR non-linear separability proof (SLP failure vs MLP)")
    print("2. mlp_classifier.py         -> Multi-class Iris Deep MLP in pure NumPy")
    print("3. mlp_sklearn_reference.py  -> Industry benchmark reference using Scikit-Learn")
    print("4. data_generator.py         -> Realistic Kaggle-format credit card fraud dataset pipeline")
    print("5. fraud_mlp_numpy.py        -> Pure NumPy Deep MLP for Credit Card Fraud Detection")
    print("6. fraud_models_benchmark.py -> Comparative benchmark against RF, Sklearn, Logistic Regression")
    print("7. fraud_detector_engine.py  -> Real-time inference & Explainable AI (XAI) risk scoring")
    print("8. server.py                 -> Web UI backend server serving index.html & REST API\n")

    # Step 1: XOR
    print("[1/6] Running Part 1: XOR Non-Linear Problem (Pure NumPy)...")
    subprocess.run([sys.executable, "mlp_xor_basic.py"], check=True)

    # Step 2: Iris Multi-class
    print("\n" + "-" * 76 + "\n")
    print("[2/6] Running Part 2: Iris Multi-Class Classification (Pure NumPy MLP)...")
    subprocess.run([sys.executable, "mlp_classifier.py"], check=True)

    # Step 3: Sklearn Reference
    print("\n" + "-" * 76 + "\n")
    print("[3/6] Running Part 3: Scikit-Learn Reference Benchmark...")
    subprocess.run([sys.executable, "mlp_sklearn_reference.py"], check=True)

    # Step 4: Core Project 8 - Fraud MLP
    print("\n" + "-" * 76 + "\n")
    print("[4/6] Running Part 4: Project 8 Core - Credit Card Fraud MLP (Pure NumPy)...")
    subprocess.run([sys.executable, "fraud_mlp_numpy.py"], check=True)

    # Step 5: Comparative Benchmarks
    print("\n" + "-" * 76 + "\n")
    print("[5/6] Running Part 5: Multi-Model Comparative Benchmarking Suite...")
    subprocess.run([sys.executable, "fraud_models_benchmark.py"], check=True)

    # Step 6: Real-Time Engine Scenarios
    print("\n" + "-" * 76 + "\n")
    print("[6/6] Running Part 6: Production Inference Engine & XAI Scenario Test...")
    subprocess.run([sys.executable, "fraud_detector_engine.py"], check=True)

    print_banner("ALL NEURAL NETWORK LAB IMPLEMENTATIONS & BENCHMARKS COMPLETED!")
    print("Interactive Web UI Dashboard is ready!")
    print("To launch the local web server, run:")
    print("  python3 server.py")
    print("Then open http://localhost:8080 in your browser, or double-click 'index.html'.\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Multi-Layer Perceptron & Fraud Detection Runner")
    parser.add_argument("--server", action="store_true", help="Launch interactive Web UI server directly")
    args = parser.parse_args()

    if args.server:
        import server
        server.run_server()
    else:
        run_pipeline()
