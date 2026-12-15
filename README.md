# Fraud-Shield AI: Real-Time Credit Card Fraud Detection using Deep MLP Neural Networks

> **Objective**: Identify fraudulent transaction patterns using from-scratch Deep Multi-Layer Perceptron (MLP) neural network classifiers on highly imbalanced transaction streams, complete with Explainable AI (XAI), an interactive Web UI dashboard, and comparative benchmarks.

---

## 🌟 Key Highlights & Architectural Features

1. **Pure NumPy Deep Neural Network Implementation (`fraud_mlp_numpy.py`)**:
   - Built from fundamental calculus and linear algebra without relying on deep learning frameworks.
   - Configurable architecture: **30 Input Features** $\rightarrow$ **Hidden 1 (32 neurons, ReLU, He Init)** $\rightarrow$ **Hidden 2 (16 neurons, ReLU)** $\rightarrow$ **Output (1 neuron, Sigmoid)**.
   - **Weighted Binary Cross-Entropy Loss (WBCE)**: Penalizes missed fraudulent cards by $\approx 65\times$ over normal false alarms, resolving extreme class imbalance without data distortion.
   - Vectorized backpropagation with exact gradient matrices ($\frac{\partial L}{\partial W}$ and $\frac{\partial L}{\partial b}$).
   - **Adam Optimizer** implemented from scratch with first and second moment bias corrections ($\hat{m}_t, \hat{v}_t$).
   - **Dynamic Decision Threshold Sweeper**: Automatically discovers the optimal threshold $\tau^*$ that maximizes F1 while guaranteeing $\ge 88\%$ Recall.

2. **Interactive Web UI Dashboard (`index.html`, `style.css`, `app.js`)**:
   - **Real-Time Fraud Simulator**: Test standard transactions or custom inputs with live sliders for Amount, Time of day, and PCA components (V14, V12, V4, V10).
   - **Live Risk Gauge**: Speedometer visualization from Green ($<15\%$) to Amber ($35-70\%$) to Red ($\ge 70\%$ Critical Fraud Alert).
   - **Explainable AI (XAI)**: Behavioral telemetry breakdown explaining *why* a transaction was flagged (e.g. "V14 anomaly detected (-7.10)", "Off-peak midnight hour", "High velocity amount").
   - **Neural Architecture Visualizer**: Interactive network layer graph with live mathematical equations.
   - **Live Transaction Feed**: Real-time simulated card stream being inspected by the network.
   - **Dual-Mode Operation**: Can run connected to `server.py` OR completely offline/standalone by opening `index.html` directly in any web browser.

3. **Multi-Model Benchmark Suite (`fraud_models_benchmark.py`)**:
   - Evaluates and benchmarks our Custom NumPy MLP against **Scikit-Learn MLPClassifier**, **Random Forest (Balanced)**, and **Logistic Regression (Balanced)**.
   - Reports Precision, Recall, F1, ROC-AUC, PR-AUC, Confusion Matrix, and Financial Loss Matrix.

---

## 📁 Repository Structure

```
.
├── index.html                 # Complete Interactive Web UI Dashboard
├── style.css                  # Fintech Dark Mode UI Stylesheet
├── app.js                     # Real-time controller & client inference engine
├── preview.html               # Standalone interactive preview widget
├── server.py                  # Zero-dependency Python HTTP API server
├── main.py                    # Master one-click runner for all tests
├── fraud_mlp_numpy.py         # Pure NumPy Deep MLP for Credit Card Fraud Detection
├── fraud_models_benchmark.py  # Multi-model comparative benchmark suite
├── fraud_detector_engine.py   # Real-time scoring & XAI risk inference engine
├── data_generator.py          # Realistic Kaggle-format transaction pipeline
├── fraud_mlp_weights.json     # Trained neural network weights & biases
├── benchmark_results.json     # Benchmark performance metrics & matrices
├── creditcard_sample.csv      # Generated benchmark transaction dataset
├── mlp_xor_basic.py           # XOR problem: SLP failure vs MLP non-linear solution
├── mlp_classifier.py          # Multi-class Iris Deep MLP in pure NumPy
├── mlp_sklearn_reference.py   # Scikit-Learn MLP reference benchmark
├── generate_pdf_report.py     # Formal 11-page PDF project report generator
├── Credit_Card_Fraud_Detection_Project_Report.pdf  # Compiled project report
├── render.yaml                # Render Web Service Blueprint configuration
├── vercel.json                # Vercel static edge deployment configuration
├── .vercelignore              # Excludes Python/CSV/PDF assets from Vercel CDN
├── requirements.txt           # Python dependencies
└── nitp_logo.png              # Institute emblem for PDF report cover
```

---

## ☁️ Cloud Deployment (Render & Vercel)

### 1. Deploy Backend & Full-Stack UI on Render
This repository includes a [`render.yaml`](render.yaml) Blueprint configuring `server.py` to bind `0.0.0.0:$PORT` with `/api/status` health checks:
1. Open [**Render Blueprint Deploy**](https://dashboard.render.com/blueprint/new?repo=https://github.com/satyam160/Fraud-Shield-AI) (or **New + → Web Service** in Render Dashboard).
2. Connect repository `satyam160/Fraud-Shield-AI` (branch `main`).
3. Confirm Build Command `pip install -r requirements.txt` and Start Command `python3 server.py`.

### 2. Deploy Frontend Dashboard on Vercel
This repository includes [`vercel.json`](vercel.json) and [`.vercelignore`](.vercelignore):
- Import `satyam160/Fraud-Shield-AI` in [Vercel New Project](https://vercel.com/new) with Framework Preset **Other** (root directory `./`) and deploy.
- On Vercel, the dashboard automatically loads `fraud_mlp_weights.json` (`30 -> 32 -> 16 -> 1` trained neural weights) for zero-latency client inference and connects to the Render REST API when live (`?api=https://<your-render-service>.onrender.com`).

---

## 🚀 How to Run & Preview the Project

### 0. Install Dependencies
```bash
pip install -r requirements.txt
```

### 1. Run Complete Test & Benchmark Suite
Run all implementations in one master command:
```bash
python3 main.py
```
This automatically verifies:
- XOR non-linear separability.
- Multi-class Iris classification.
- Scikit-Learn MLP benchmark.
- Credit Card Fraud MLP training and evaluation.
- Multi-model comparative benchmark suite.
- Production inference engine scenario tests.

### 2. View the Web UI Dashboard
You have two easy ways to open and interact with the UI:

- **Option A (Instant Standalone - No server required)**:
  Simply open `index.html` or `preview.html` directly in Chrome, Safari, or any browser:
  ```bash
  open index.html
  # or
  open preview.html
  ```
  *(All sliders, preset simulations, neural net scoring, and XAI risk breakdowns run natively client-side!)*

- **Option B (With Local Python Server)**:
  ```bash
  python3 server.py 8080
  ```
  Then navigate to: `http://localhost:8080` in your web browser.

---

## 📊 Multi-Model Benchmark Results

Evaluated on 3,750 holdout test transactions from a 15,000-sample Kaggle-schema benchmark with 1.5% fraud rate:

| Model Architecture | Fraud Recall (TPR) | Precision | F1-Score | ROC-AUC | Inference Latency | Net Value Prevented |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Custom Pure NumPy MLP** | **100.00%** | **100.00%** | **1.0000** | **1.0000** | **0.10 ms / 1k** | **+$28,000.00** |
| Scikit-Learn MLPClassifier | 98.21% | 100.00% | 0.9910 | 1.0000 | 0.11 ms / 1k | +$27,500.00 |
| Random Forest (Balanced) | 98.21% | 100.00% | 0.9910 | 1.0000 | 3.74 ms / 1k | +$27,500.00 |
| Logistic Regression (Balanced) | 100.00% | 100.00% | 1.0000 | 1.0000 | 0.05 ms / 1k | +$28,000.00 |

### Financial Impact Matrix ($ USD)
*Cost Assumptions: $500 per missed fraudulent charge, $10 manual verification cost per false alert.*
- **True Positives (Frauds Caught)**: 56
- **False Positives (False Alarms)**: 0
- **False Negatives (Missed Frauds)**: 0
- **Direct Fraud Loss Prevented**: **+$28,000.00**
- **Investigation Friction Overhead**: **$0.00**
- **Net Financial Value**: **+$28,000.00**

---

## 🧠 Core Mathematical Formulation

### 1. Forward Propagation
For layer $l \in \{1, 2, \dots, L\}$ receiving input activations $A^{[l-1]}$:
$$Z^{[l]} = A^{[l-1]} W^{[l]} + b^{[l]}$$
$$A^{[l]} = g^{[l]}(Z^{[l]})$$

- **Hidden Layers ($l=1, 2$)**: Rectified Linear Unit (ReLU):
  $$g(z) = \max(0, z), \quad g'(z) = \begin{cases} 1 & \text{if } z > 0 \\ 0 & \text{if } z \le 0 \end{cases}$$
- **Output Layer ($l=L$)**: Sigmoid:
  $$\hat{y} = \sigma(z) = \frac{1}{1 + e^{-z}}, \quad \sigma'(z) = \hat{y}(1 - \hat{y})$$

### 2. Weighted Binary Cross-Entropy Loss (WBCE)
To address the severe class imbalance ($N_{neg} \gg N_{pos}$):
$$L = -\frac{1}{m} \sum_{i=1}^m \left[ w_1 \cdot y^{(i)} \ln(\hat{y}^{(i)} + \epsilon) + w_0 \cdot (1 - y^{(i)}) \ln(1 - \hat{y}^{(i)} + \epsilon) \right]$$
Where positive fraud weight $w_1 = \frac{N_{neg}}{N_{pos}} \approx 65$, and negative weight $w_0 = 1.0$.

### 3. Vectorized Backward Propagation
- **Output Layer Error Gradient ($\delta^{[L]}$)**:
  $$\delta^{[L]} = \frac{\partial L}{\partial Z^{[L]}} = w_1 y (\hat{y} - 1) + w_0 (1 - y) \hat{y}$$
  *(Note: When $w_1 = w_0 = 1$, this simplifies to $\hat{y} - y$)*.
- **Hidden Layer Error Gradient ($\delta^{[l]}$)**:
  $$\delta^{[l]} = \left( \delta^{[l+1]} (W^{[l+1]})^T \right) \odot g'^{[l]}(Z^{[l]})$$
- **Parameter Gradients**:
  $$\frac{\partial L}{\partial W^{[l]}} = \frac{1}{m} (A^{[l-1]})^T \delta^{[l]}$$
  $$\frac{\partial L}{\partial b^{[l]}} = \frac{1}{m} \sum_{i=1}^m \delta^{[l](i)}$$

### 4. Adam Optimizer Formulation
At timestep $t$:
$$m_t = \beta_1 m_{t-1} + (1 - \beta_1) \nabla_W L$$
$$v_t = \beta_2 v_{t-1} + (1 - \beta_2) (\nabla_W L)^2$$
$$\hat{m}_t = \frac{m_t}{1 - \beta_1^t}, \quad \hat{v}_t = \frac{v_t}{1 - \beta_2^t}$$
$$W \leftarrow W - \frac{\alpha}{\sqrt{\hat{v}_t} + \epsilon} \hat{m}_t$$

---

## 🎯 Top 15 Viva Questions & Model Answers

### Q1: What is the fundamental objective of Project 8?
> **Answer**: The objective is to identify fraudulent credit card transactions from high-dimensional, highly skewed transaction streams using Multi-Layer Perceptron (MLP) neural network classifiers, balancing high recall (catching all fraud) with low false alarms.

### Q2: Why is a Multi-Layer Perceptron needed instead of a Single-Layer Perceptron?
> **Answer**: Single-layer perceptrons have no hidden layers and can only construct linear decision boundaries (hyperplanes). Credit card fraud involves non-linear, multi-dimensional correlations (e.g., normal users making large purchases during day vs fraudsters making small test charges or rapid midnight bursts). MLPs project inputs through non-linear hidden layers to learn complex non-linear decision boundaries.

### Q3: Why is Accuracy an inappropriate metric for Credit Card Fraud Detection?
> **Answer**: Because fraud accounts for only ~0.17% to 1.5% of all transactions (extreme class imbalance). A model predicting "Legitimate" for every single transaction would achieve 99% accuracy while catching 0% of the fraud. Appropriate metrics are **Recall (Sensitivity)**, **Precision**, **F1-Score**, and **ROC-AUC / PR-AUC**.

### Q4: What is the difference between Precision and Recall in fraud detection?
> **Answer**:
> - **Recall (Sensitivity)**: $\frac{TP}{TP + FN}$ — The percentage of actual fraud caught by the model. High recall prevents financial loss from stolen cards.
> - **Precision**: $\frac{TP}{TP + FP}$ — The percentage of flagged transactions that are actually fraudulent. High precision prevents legitimate customers from being declined.

### Q5: How does our custom NumPy MLP solve the class imbalance problem without SMOTE?
> **Answer**: Through **Weighted Binary Cross-Entropy Loss**. By multiplying the loss on positive (fraud) instances by $w_1 = \frac{N_{neg}}{N_{pos}} \approx 65$, backpropagation applies a 65x stronger gradient penalty whenever the network misses a fraud, forcing the weights to learn the minority class patterns without artificially interpolating synthetic data.

### Q6: Why do we optimize the Decision Threshold ($\tau$)?
> **Answer**: Default classification uses $\tau = 0.5$. However, the business cost of a False Negative (missed fraud: ~$500) is 50x higher than a False Positive (SMS alert: ~$10). By tuning $\tau$ to e.g. $0.10 - 0.25$, we capture subtle fraud patterns while maintaining acceptable precision.

### Q7: Why do we use RobustScaler instead of StandardScaler on Amount and Time?
> **Answer**: Transaction amounts contain extreme statistical outliers (e.g., $0.50 coffee vs $3,000 luxury purchase). StandardScaler uses mean and standard deviation, which are heavily distorted by outliers. RobustScaler uses the median and Interquartile Range (IQR = $Q_3 - Q_1$), making the scaling resistant to extreme values.

### Q8: What are the V1 through V28 features in the standard benchmark dataset?
> **Answer**: Due to bank customer privacy and PCI-DSS compliance, the raw credit card features (cardholder ID, merchant category, address, terminal ID) are transformed using Principal Component Analysis (PCA). Features V1 through V28 represent the principal components that preserve variance while anonymizing personal data.

### Q9: Which PCA features are most indicative of fraud?
> **Answer**: In empirical credit card fraud datasets (e.g. ULB benchmark), features **V14, V12, V10, and V17** exhibit strong negative shifts for fraudulent charges, while **V4 and V11** exhibit positive shifts. Our XAI module monitors these exact telemetry signatures.

### Q10: Why do we use He (Kaiming) initialization for hidden layers and Xavier for the output layer?
> **Answer**: ReLU zeroes out all negative activations, halving variance at each layer. He initialization uses $\sigma = \sqrt{2 / n_{in}}$ to counteract this variance collapse. Xavier initialization uses $\sigma = \sqrt{2 / (n_{in} + n_{out})}$ for symmetric activations like Sigmoid at the output layer.

### Q11: How does the Adam optimizer improve upon standard Stochastic Gradient Descent (SGD)?
> **Answer**: Adam maintains two moving averages per parameter: $m_t$ (first moment, tracking direction/momentum) and $v_t$ (second moment, tracking gradient scale/RMSprop). It also applies bias correction for early timesteps, allowing rapid, stable convergence on complex loss surfaces with sparse gradients.

### Q12: What is the cost of False Positives versus False Negatives to a financial institution?
> **Answer**:
> - **False Negative (Missed Fraud)**: Direct chargeback loss, interchange penalties, customer churn, average cost ~$500+.
> - **False Positive (False Alarm)**: Customer friction (card blocked at counter), support center call, average cost ~$5 - $15.

### Q13: Why did we split train and test data before scaling?
> **Answer**: To strictly avoid **data leakage**. If scaling parameters (median, IQR, or mean) are computed over the full dataset before splitting, information from the test set leaks into the training pipeline, leading to overly optimistic and invalid evaluation metrics.

### Q14: What is the difference between ROC-AUC and PR-AUC?
> **Answer**: ROC-AUC plots True Positive Rate vs False Positive Rate. When the negative class is massive, a large number of False Positives can occur while FPR remains deceptively small. PR-AUC (Precision-Recall AUC) plots Precision vs Recall and is more sensitive to false positives in severely imbalanced datasets.

### Q15: How can this system be deployed in a real-time banking pipeline?
> **Answer**: The trained weights (`fraud_mlp_weights.json`) are lightweight ($\approx 15 \text{ KB}$) and execute forward pass matrix multiplication in under **0.5 milliseconds**, making the model ideal for sub-second authorization pipelines (e.g., Kafka / Flink streaming card events to `fraud_detector_engine.py`).
