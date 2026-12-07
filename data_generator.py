"""
=============================================================================
Credit Card Fraud Detection Dataset Generator & Preprocessor
=============================================================================
Generates realistic credit card transaction datasets modeling real-world 
fraud patterns, matching the standard industry benchmark (Kaggle Credit Card 
Fraud Detection: 28 PCA features V1-V28, Time, Amount, and Class label).

Features:
- Realistic class imbalance (~0.5% - 1.0% fraudulent transactions).
- Normal transactions follow typical retail spending and time distributions.
- Fraudulent transactions exhibit distinct anomaly patterns:
  * High-value outliers or micro-charge probes (card testing).
  * Midnight/off-peak transaction times.
  * Multivariate anomalies across PCA components (e.g., negative shift in V14, V12, V10,
    positive shift in V4, V11, mimicking real fraud signatures).
  * High velocity transaction bursts.
=============================================================================
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, RobustScaler


def generate_credit_card_data(n_samples=10000, fraud_ratio=0.015, random_state=42):
    """
    Generates synthetic transaction dataset with realistic statistical properties.
    
    Parameters:
        n_samples (int): Total number of transactions (default: 10,000)
        fraud_ratio (float): Fraction of fraudulent transactions (default: 1.5%)
        random_state (int): Random seed for reproducibility
        
    Returns:
        pd.DataFrame: DataFrame containing Time, V1-V28, Amount, and Class.
    """
    np.random.seed(random_state)
    n_fraud = int(n_samples * fraud_ratio)
    n_normal = n_samples - n_fraud

    # 1. TIME FEATURE (in seconds over 48 hours: 0 to 172,800 seconds)
    # Normal transactions peak during waking hours (10 AM to 10 PM)
    normal_hours = np.random.normal(loc=14.0, scale=4.0, size=n_normal) % 24
    normal_time = (normal_hours * 3600 + np.random.uniform(0, 3600, size=n_normal)).clip(0, 86400)
    # Day 2
    day_offset = np.random.choice([0, 86400], size=n_normal, p=[0.5, 0.5])
    normal_time += day_offset

    # Fraudulent transactions often occur during unusual hours (late night / early morning)
    fraud_hours = np.random.choice(
        [np.random.uniform(1.0, 5.0), np.random.uniform(22.0, 24.0), np.random.uniform(11.0, 15.0)],
        size=n_fraud
    )
    fraud_time = (fraud_hours * 3600 + np.random.uniform(0, 1800, size=n_fraud)).clip(0, 86400)
    fraud_day = np.random.choice([0, 86400], size=n_fraud, p=[0.4, 0.6])
    fraud_time += fraud_day

    # 2. AMOUNT FEATURE (in USD)
    # Normal transactions: Log-normal distribution (median ~$35, bulk under $150, rare large)
    normal_amount = np.random.lognormal(mean=3.4, sigma=1.1, size=n_normal).round(2)
    normal_amount = np.clip(normal_amount, 0.50, 2500.0)

    # Fraud transactions: Two main clusters - 
    # a) Micro-testing amounts ($1.00 - $5.00)
    # b) Maximum theft bursts ($300.00 - $3500.00)
    fraud_amount_types = np.random.choice(['micro', 'burst', 'normal_looking'], size=n_fraud, p=[0.25, 0.55, 0.20])
    fraud_amount = np.zeros(n_fraud)
    for i, t in enumerate(fraud_amount_types):
        if t == 'micro':
            fraud_amount[i] = round(np.random.uniform(0.99, 5.50), 2)
        elif t == 'burst':
            fraud_amount[i] = round(np.random.uniform(350.0, 3800.0), 2)
        else:
            fraud_amount[i] = round(np.random.lognormal(mean=4.2, sigma=1.0), 2)

    # 3. PCA FEATURES V1 to V28
    # Normal transactions are centered around 0 with unit variance
    normal_v = np.random.randn(n_normal, 28)

    # In real credit card fraud datasets (e.g. ULB Kaggle dataset),
    # features V14, V12, V10, V17 are strongly negatively correlated with Fraud,
    # and features V4, V11, V2, V21 are positively correlated with Fraud.
    fraud_v = np.random.randn(n_fraud, 28)
    # Apply signature shifts
    fraud_v[:, 13] -= np.random.uniform(4.0, 8.5, size=n_fraud)   # V14 (strong negative)
    fraud_v[:, 11] -= np.random.uniform(3.5, 7.0, size=n_fraud)   # V12 (strong negative)
    fraud_v[:, 9]  -= np.random.uniform(3.0, 6.5, size=n_fraud)   # V10 (negative)
    fraud_v[:, 16] -= np.random.uniform(3.0, 6.0, size=n_fraud)   # V17 (negative)
    fraud_v[:, 3]  += np.random.uniform(3.0, 7.5, size=n_fraud)   # V4 (strong positive)
    fraud_v[:, 10] += np.random.uniform(2.5, 6.0, size=n_fraud)   # V11 (positive)
    fraud_v[:, 1]  += np.random.uniform(2.0, 5.0, size=n_fraud)   # V2 (positive)
    fraud_v[:, 20] += np.random.uniform(1.5, 4.0, size=n_fraud)   # V21 (positive)

    # Combine Normal and Fraud
    time_all = np.concatenate([normal_time, fraud_time])
    amount_all = np.concatenate([normal_amount, fraud_amount])
    v_all = np.vstack([normal_v, fraud_v])
    class_all = np.concatenate([np.zeros(n_normal, dtype=int), np.ones(n_fraud, dtype=int)])

    # Shuffle dataset
    indices = np.arange(n_samples)
    np.random.shuffle(indices)

    # Construct DataFrame
    cols = ['Time'] + [f'V{i}' for i in range(1, 29)] + ['Amount', 'Class']
    data_matrix = np.column_stack([time_all, v_all, amount_all, class_all])[indices]
    df = pd.DataFrame(data_matrix, columns=cols)
    df['Class'] = df['Class'].astype(int)

    return df


def prepare_data_pipeline(df, test_size=0.2, random_state=42):
    """
    Standard preprocessing pipeline following ML best practices:
    - Splits into Train and Test sets WITH STRATIFICATION first to prevent data leakage.
    - Scales 'Amount' and 'Time' using RobustScaler (less sensitive to heavy outliers).
    - V1-V28 are already zero-mean PCA transformed.
    - Computes class weights to handle severe class imbalance during loss computation.
    """
    feature_cols = [c for c in df.columns if c != 'Class']
    X = df[feature_cols].copy()
    y = df['Class'].values

    # Stratified Train-Test Split (crucial for imbalanced data)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    # Robust scaling for Time and Amount
    scaler_amount = RobustScaler()
    scaler_time = RobustScaler()

    X_train['Amount'] = scaler_amount.fit_transform(X_train[['Amount']])
    X_test['Amount'] = scaler_amount.transform(X_test[['Amount']])

    X_train['Time'] = scaler_time.fit_transform(X_train[['Time']])
    X_test['Time'] = scaler_time.transform(X_test[['Time']])

    # Compute positive class weight: weight_for_fraud = n_normal / n_fraud
    n_neg = np.sum(y_train == 0)
    n_pos = np.sum(y_train == 1)
    pos_weight = n_neg / max(1, n_pos)

    scalers = {
        'amount': scaler_amount,
        'time': scaler_time,
        'feature_names': feature_cols
    }

    return (
        X_train.values, 
        X_test.values, 
        y_train, 
        y_test, 
        pos_weight, 
        scalers
    )


if __name__ == "__main__":
    print("Generating synthetic Credit Card Fraud Detection benchmark dataset...")
    df = generate_credit_card_data(n_samples=10000, fraud_ratio=0.015, random_state=42)
    print(f"Dataset Shape: {df.shape}")
    print(f"Class Distribution:\n{df['Class'].value_counts()}")
    fraud_pct = (df['Class'].sum() / len(df)) * 100
    print(f"Fraud Rate: {fraud_pct:.2f}%")

    # Save to CSV for lab / verification
    csv_path = "creditcard_sample.csv"
    df.to_csv(csv_path, index=False)
    print(f"Saved dataset to: {csv_path}")

    # Test pipeline
    X_train, X_test, y_train, y_test, pos_weight, _ = prepare_data_pipeline(df)
    print(f"Train Shape: {X_train.shape}, Test Shape: {X_test.shape}")
    print(f"Calculated Positive Class Weight for BCE Loss: {pos_weight:.2f}")
