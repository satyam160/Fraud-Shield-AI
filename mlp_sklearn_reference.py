"""
=============================================================================
Implementation 3: Standard Scikit-Learn MLPClassifier Reference
=============================================================================
Purpose:
Used to compare our custom NumPy from-scratch implementation against
the industry standard `sklearn.neural_network.MLPClassifier`.
Great for showing in viva to demonstrate both fundamental and library mastery!
=============================================================================
"""

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

def run_sklearn_mlp():
    print("=" * 65)
    print("SCIKIT-LEARN MLPCLASSIFIER BENCHMARK (IRIS DATASET)")
    print("=" * 65)

    # 1. Load Dataset
    data = load_iris()
    X = data.data
    y = data.target
    target_names = [str(n) for n in data.target_names]

    # 2. Strict Featurization Ordering
    # Train/Test split BEFORE scaling
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 3. Initialize MLPClassifier
    # Hidden layers (10, 6) matching our from-scratch architecture
    clf = MLPClassifier(
        hidden_layer_sizes=(10, 6),
        activation='relu',
        solver='sgd',
        learning_rate_init=0.08,
        momentum=0.9,
        max_iter=400,
        random_state=42
    )

    # 4. Train the model
    clf.fit(X_train_scaled, y_train)

    # 5. Predictions & Evaluation
    y_pred = clf.predict(X_test_scaled)
    acc = accuracy_score(y_test, y_pred) * 100.0

    print(f"Number of iterations run: {clf.n_iter_}")
    print(f"Final training loss:       {clf.loss_:.5f}")
    print(f"Test Accuracy:             {acc:.2f}%\n")

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    print("\nDetailed Classification Report:")
    print(classification_report(y_test, y_pred, target_names=target_names))
    print("=" * 65)

if __name__ == "__main__":
    run_sklearn_mlp()
