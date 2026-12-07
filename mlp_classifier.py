"""
=============================================================================
Implementation 2: Generalized Multi-Layer Perceptron (MLP) Classifier in Pure NumPy
=============================================================================
Features:
- Configurable layer architecture: e.g., [4, 16, 8, 3]
- Activation Functions: ReLU / Sigmoid for hidden layers, Softmax for output layer
- Loss Function: Categorical Cross-Entropy (with numerical stability)
- Backpropagation: Full vectorized matrix derivatives and chain rule
- Optimization: Gradient Descent with momentum
- Evaluation: Confusion Matrix, Classification Report, Accuracy
- Follows ML Best Practices: Train/Test split BEFORE feature scaling
=============================================================================
"""

import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# =============================================================================
# 1. Activation Functions & Derivatives
# =============================================================================

class Activation:
    @staticmethod
    def relu(z):
        """Rectified Linear Unit: max(0, z)"""
        return np.maximum(0, z)

    @staticmethod
    def relu_derivative(z):
        """Derivative of ReLU: 1 for z > 0, else 0"""
        return (z > 0).astype(float)

    @staticmethod
    def sigmoid(z):
        """Sigmoid: 1 / (1 + exp(-z)) clipped for numerical stability"""
        z_clipped = np.clip(z, -500, 500)
        return 1.0 / (1.0 + np.exp(-z_clipped))

    @staticmethod
    def sigmoid_derivative(a):
        """Derivative of Sigmoid: a * (1 - a)"""
        return a * (1.0 - a)

    @staticmethod
    def softmax(z):
        """
        Softmax with numerical stability shift (subtracting max(z)).
        Maps raw logits into probability distribution across classes.
        sum(softmax(z)) = 1
        """
        shift_z = z - np.max(z, axis=-1, keepdims=True)
        exps = np.exp(shift_z)
        return exps / np.sum(exps, axis=-1, keepdims=True)


# =============================================================================
# 2. General Multi-Layer Perceptron Class
# =============================================================================

class MultiLayerPerceptron:
    def __init__(self, layer_sizes, activation="relu", learning_rate=0.05, momentum=0.9, random_state=42):
        """
        Args:
            layer_sizes (list of int): e.g. [n_features, n_hidden1, n_hidden2, n_classes]
            activation (str): 'relu' or 'sigmoid' for hidden layers
            learning_rate (float): Step size for gradient descent updates
            momentum (float): Momentum factor to speed up convergence
            random_state (int): Seed for reproducibility
        """
        self.layer_sizes = layer_sizes
        self.num_layers = len(layer_sizes)
        self.activation_name = activation.lower()
        self.learning_rate = learning_rate
        self.momentum = momentum
        self.random_state = random_state

        np.random.seed(random_state)
        self.weights = []
        self.biases = []
        self.v_w = []  # Velocity for momentum
        self.v_b = []

        # Weight Initialization:
        # He (Kaiming) initialization for ReLU, Xavier (Glorot) for Sigmoid
        for i in range(len(layer_sizes) - 1):
            fan_in = layer_sizes[i]
            fan_out = layer_sizes[i + 1]

            if self.activation_name == "relu":
                # He initialization: std = sqrt(2 / fan_in)
                std = np.sqrt(2.0 / fan_in)
            else:
                # Xavier initialization: std = sqrt(2 / (fan_in + fan_out))
                std = np.sqrt(2.0 / (fan_in + fan_out))

            w = np.random.randn(fan_in, fan_out) * std
            b = np.zeros((1, fan_out))

            self.weights.append(w)
            self.biases.append(b)
            self.v_w.append(np.zeros_like(w))
            self.v_b.append(np.zeros_like(b))

        self.loss_history = []

    def _forward(self, X):
        """
        Forward Propagation:
        Computes activations layer by layer and caches intermediate values
        (Z and A) needed for backpropagation.
        """
        activations = [X]
        linear_caches = []  # stores Z values

        current_a = X
        # Pass through all hidden layers
        for i in range(self.num_layers - 2):
            Z = np.dot(current_a, self.weights[i]) + self.biases[i]
            linear_caches.append(Z)

            if self.activation_name == "relu":
                current_a = Activation.relu(Z)
            else:
                current_a = Activation.sigmoid(Z)

            activations.append(current_a)

        # Output Layer with Softmax
        Z_out = np.dot(current_a, self.weights[-1]) + self.biases[-1]
        linear_caches.append(Z_out)
        A_out = Activation.softmax(Z_out)
        activations.append(A_out)

        return activations, linear_caches

    def _compute_loss(self, y_true_onehot, y_pred_prob):
        """
        Categorical Cross-Entropy Loss:
        Loss = - (1 / m) * sum( sum( y_true * log(y_pred + epsilon) ) )
        """
        m = y_true_onehot.shape[0]
        eps = 1e-12  # avoid log(0)
        y_clipped = np.clip(y_pred_prob, eps, 1.0 - eps)
        loss = -np.sum(y_true_onehot * np.log(y_clipped)) / m
        return loss

    def _backward(self, activations, linear_caches, y_true_onehot):
        """
        Backward Propagation:
        Computes gradients dL/dW and dL/db for every layer using the Chain Rule.
        """
        m = y_true_onehot.shape[0]
        grad_w = [None] * len(self.weights)
        grad_b = [None] * len(self.biases)

        # Output Layer Gradient:
        # For Softmax with Categorical Cross-Entropy:
        # dL / dZ_out = (A_out - Y)
        # Note: Beautiful mathematical cancellation occurs here!
        delta = activations[-1] - y_true_onehot

        # Gradient for final layer weights and biases
        grad_w[-1] = np.dot(activations[-2].T, delta) / m
        grad_b[-1] = np.sum(delta, axis=0, keepdims=True) / m

        # Propagate error backwards through hidden layers
        for l in range(self.num_layers - 3, -1, -1):
            # Backpropagate delta through previous weights:
            # delta_prev = (delta * W_next^T) * activation_derivative(Z_current)
            delta = np.dot(delta, self.weights[l + 1].T)

            if self.activation_name == "relu":
                delta *= Activation.relu_derivative(linear_caches[l])
            else:
                delta *= Activation.sigmoid_derivative(activations[l + 1])

            grad_w[l] = np.dot(activations[l].T, delta) / m
            grad_b[l] = np.sum(delta, axis=0, keepdims=True) / m

        return grad_w, grad_b

    def _update_parameters(self, grad_w, grad_b):
        """
        Updates weights and biases using Gradient Descent with Momentum:
        v = momentum * v + learning_rate * grad
        theta = theta - v
        """
        for i in range(len(self.weights)):
            self.v_w[i] = self.momentum * self.v_w[i] + self.learning_rate * grad_w[i]
            self.v_b[i] = self.momentum * self.v_b[i] + self.learning_rate * grad_b[i]

            self.weights[i] -= self.v_w[i]
            self.biases[i] -= self.v_b[i]

    def fit(self, X, y, epochs=500, verbose=True):
        """
        Trains the neural network on dataset (X, y).
        y should be 1D class labels [0, 1, ..., n_classes-1].
        """
        # Convert integer labels to One-Hot Encoding
        num_classes = self.layer_sizes[-1]
        m = X.shape[0]
        y_onehot = np.zeros((m, num_classes))
        y_onehot[np.arange(m), y] = 1.0

        self.loss_history = []

        for epoch in range(1, epochs + 1):
            # 1. Forward Pass
            activations, linear_caches = self._forward(X)
            y_pred_prob = activations[-1]

            # 2. Compute Loss
            loss = self._compute_loss(y_onehot, y_pred_prob)
            self.loss_history.append(loss)

            # 3. Backward Pass
            grad_w, grad_b = self._backward(activations, linear_caches, y_onehot)

            # 4. Update Weights
            self._update_parameters(grad_w, grad_b)

            if verbose and (epoch % 100 == 0 or epoch == 1 or epoch == epochs):
                preds = np.argmax(y_pred_prob, axis=1)
                acc = np.mean(preds == y) * 100.0
                print(f"Epoch {epoch:4d}/{epochs:4d} | Cross-Entropy Loss: {loss:.5f} | Train Accuracy: {acc:.2f}%")

    def predict_proba(self, X):
        """Returns predicted class probabilities"""
        activations, _ = self._forward(X)
        return activations[-1]

    def predict(self, X):
        """Returns predicted class label index"""
        probabilities = self.predict_proba(X)
        return np.argmax(probabilities, axis=1)


# =============================================================================
# 3. Evaluation Metrics Helper
# =============================================================================

def print_evaluation(y_true, y_pred, target_names):
    """Prints confusion matrix and precision/recall metrics"""
    n_classes = len(target_names)
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1

    accuracy = np.mean(y_true == y_pred) * 100.0
    print("\n" + "=" * 55)
    print("TEST EVALUATION RESULTS")
    print("=" * 55)
    print(f"Overall Test Accuracy: {accuracy:.2f}%\n")

    print("Confusion Matrix (Rows: Actual, Columns: Predicted):")
    print(f"{'':15s}" + "".join([f"{name[:10]:>12s}" for name in target_names]))
    for i, row_name in enumerate(target_names):
        row_str = f"{row_name:15s}" + "".join([f"{cm[i, j]:12d}" for j in range(n_classes)])
        print(row_str)

    print("\nPer-Class Performance:")
    print(f"{'Class':15s} | {'Precision':10s} | {'Recall':10s} | {'F1-Score':10s}")
    print("-" * 55)
    for i, name in enumerate(target_names):
        tp = cm[i, i]
        fp = np.sum(cm[:, i]) - tp
        fn = np.sum(cm[i, :]) - tp

        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * (prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
        print(f"{name:15s} | {prec:10.4f} | {rec:10.4f} | {f1:10.4f}")
    print("=" * 55)


# =============================================================================
# 4. Main Demonstration Script
# =============================================================================

if __name__ == "__main__":
    print("=" * 65)
    print("MULTI-LAYER PERCEPTRON (MLP) CLASSIFICATION DEMO (IRIS DATASET)")
    print("=" * 65)

    # Step 1: Load Dataset
    data = load_iris()
    X = data.data
    y = data.target
    feature_names = data.feature_names
    target_names = [str(name) for name in data.target_names]

    print(f"Dataset shape: {X.shape[0]} samples, {X.shape[1]} features")
    print(f"Target classes ({len(target_names)}): {list(target_names)}\n")

    # Step 2: STRICT FEATURIZATION ORDERING (ML Best Practice)
    # Split train/test BEFORE any scaling to prevent data leakage!
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    # Fit scaler ONLY on X_train, then transform both train and test
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print(f"Training set: {X_train_scaled.shape[0]} samples")
    print(f"Testing set:  {X_test_scaled.shape[0]} samples\n")

    # Step 3: Define MLP Architecture
    # Input (4) -> Hidden 1 (10, ReLU) -> Hidden 2 (6, ReLU) -> Output (3, Softmax)
    architecture = [X_train_scaled.shape[1], 10, 6, len(target_names)]
    print(f"Initializing MLP Architecture: {' -> '.join(map(str, architecture))}")

    mlp = MultiLayerPerceptron(
        layer_sizes=architecture,
        activation="relu",
        learning_rate=0.08,
        momentum=0.9,
        random_state=42
    )

    # Step 4: Train MLP
    print("\nStarting Training...")
    mlp.fit(X_train_scaled, y_train, epochs=400, verbose=True)

    # Step 5: Test Model & Metrics
    y_pred = mlp.predict(X_test_scaled)
    print_evaluation(y_test, y_pred, target_names)

    # Step 6: Simple Text-Based Loss Convergence Representation
    print("\nLoss Reduction Trend Across Epochs:")
    step = len(mlp.loss_history) // 10
    for idx in range(0, len(mlp.loss_history), step):
        bars = "#" * int(mlp.loss_history[idx] * 25)
        print(f"Epoch {idx+1:4d}: Loss = {mlp.loss_history[idx]:.4f} | {bars}")
