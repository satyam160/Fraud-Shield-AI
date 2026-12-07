"""
=============================================================================
Implementation 1: Minimal Multi-Layer Perceptron (MLP) for XOR Problem
=============================================================================
Why XOR?
A Single-Layer Perceptron (no hidden layers) can ONLY solve linearly separable 
problems (e.g., AND, OR). XOR is NOT linearly separable.
An MLP with at least ONE hidden layer and non-linear activation (Sigmoid) 
can easily learn non-linear decision boundaries to solve XOR.
This is the classic question asked in viva: "Why did we need an MLP?"
=============================================================================
"""

import numpy as np

# 1. Activation function & its derivative
def sigmoid(z):
    """Sigmoid activation: maps any real value into (0, 1)"""
    return 1.0 / (1.0 + np.exp(-z))

def sigmoid_derivative(a):
    """
    Derivative of Sigmoid expressed in terms of its output activation 'a':
    d/dz [sigmoid(z)] = sigmoid(z) * (1 - sigmoid(z)) = a * (1 - a)
    """
    return a * (1.0 - a)

# 2. XOR Dataset: 4 possible binary inputs and their XOR output
# X: shape (4, 2)
X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
], dtype=float)

# y: shape (4, 1)
y = np.array([
    [0],
    [1],
    [1],
    [0]
], dtype=float)

# 3. Network Architecture Configuration
input_dim = 2    # 2 input features (x1, x2)
hidden_dim = 4   # 4 neurons in hidden layer (at least 2 are needed to solve XOR)
output_dim = 1   # 1 binary output neuron

# Seed random number generator for reproducible results
np.random.seed(42)

# Weight initialization:
# Using small random values centered at 0
W1 = np.random.uniform(low=-1.0, high=1.0, size=(input_dim, hidden_dim))
b1 = np.zeros((1, hidden_dim))

W2 = np.random.uniform(low=-1.0, high=1.0, size=(hidden_dim, output_dim))
b2 = np.zeros((1, output_dim))

# Hyperparameters
learning_rate = 0.5
epochs = 10000

print("=" * 60)
print("TRAINING MULTI-LAYER PERCEPTRON ON XOR PROBLEM")
print("=" * 60)
print(f"Architecture: {input_dim} (Input) -> {hidden_dim} (Hidden) -> {output_dim} (Output)")
print(f"Learning Rate: {learning_rate}, Epochs: {epochs}\n")

# 4. Training Loop (Forward propagation + Backpropagation)
m = X.shape[0]  # Number of samples (4)

for epoch in range(1, epochs + 1):
    # -----------------------------
    # STEP A: Forward Propagation
    # -----------------------------
    # Layer 1: Input -> Hidden
    Z1 = np.dot(X, W1) + b1       # Linear transformation: Z1 = X * W1 + b1
    A1 = sigmoid(Z1)             # Non-linear activation: A1 = sigma(Z1)

    # Layer 2: Hidden -> Output
    Z2 = np.dot(A1, W2) + b2      # Linear transformation: Z2 = A1 * W2 + b2
    A2 = sigmoid(Z2)             # Non-linear activation: A2 = sigma(Z2)

    # Compute Mean Squared Error (MSE) Loss
    # Loss = (1 / 2m) * sum((A2 - y)^2)
    loss = (0.5 / m) * np.sum((A2 - y) ** 2)

    # -----------------------------
    # STEP B: Backward Propagation (Chain Rule)
    # -----------------------------
    # Error at Output Layer (delta2):
    # dL/dZ2 = (dL/dA2) * (dA2/dZ2) = (A2 - y) * sigmoid'(Z2)
    delta2 = (A2 - y) * sigmoid_derivative(A2)

    # Gradients for Layer 2 weights and bias:
    # dL/dW2 = (A1^T * delta2) / m
    # dL/db2 = sum(delta2) / m
    dW2 = np.dot(A1.T, delta2) / m
    db2 = np.sum(delta2, axis=0, keepdims=True) / m

    # Error propagated back to Hidden Layer (delta1):
    # delta1 = (delta2 * W2^T) * sigmoid'(Z1)
    delta1 = np.dot(delta2, W2.T) * sigmoid_derivative(A1)

    # Gradients for Layer 1 weights and bias:
    # dL/dW1 = (X^T * delta1) / m
    # dL/db1 = sum(delta1) / m
    dW1 = np.dot(X.T, delta1) / m
    db1 = np.sum(delta1, axis=0, keepdims=True) / m

    # -----------------------------
    # STEP C: Parameter Update (Gradient Descent)
    # -----------------------------
    # W = W - alpha * dW
    # b = b - alpha * db
    W2 -= learning_rate * dW2
    b2 -= learning_rate * db2
    W1 -= learning_rate * dW1
    b1 -= learning_rate * db1

    # Print loss every 2000 epochs
    if epoch % 2000 == 0 or epoch == 1:
        print(f"Epoch {epoch:5d} / {epochs} | Loss (MSE): {loss:.6f}")

print("\n" + "=" * 60)
print("EVALUATION ON XOR TRUTH TABLE")
print("=" * 60)

# Final forward pass to verify predictions
Z1_final = np.dot(X, W1) + b1
A1_final = sigmoid(Z1_final)
Z2_final = np.dot(A1_final, W2) + b2
predictions = sigmoid(Z2_final)

print("Input X1 | Input X2 | Expected (y) | Predicted Probability | Rounded Output")
print("-" * 75)
for i in range(len(X)):
    x1, x2 = int(X[i][0]), int(X[i][1])
    expected = int(y[i][0])
    prob = predictions[i][0]
    pred_class = int(prob >= 0.5)
    print(f"   {x1}     |    {x2}     |      {expected}       |        {prob:.4f}         |       {pred_class}")

print("=" * 75)
if np.array_equal((predictions >= 0.5).astype(int), y.astype(int)):
    print("SUCCESS: Multi-Layer Perceptron successfully solved the non-linear XOR problem!")
else:
    print("Training needs more epochs or tuning.")
