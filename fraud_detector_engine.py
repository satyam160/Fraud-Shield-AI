"""
=============================================================================
Credit Card Fraud Detection Engine & Real-Time Inference System
=============================================================================
Provides production-ready inference, risk scoring, explainability, 
and batch processing using the trained NumPy Multi-Layer Perceptron.
=============================================================================
"""

import os
import json
import numpy as np
import pandas as pd
from fraud_mlp_numpy import FraudMLP


class FraudDetectionEngine:
    def __init__(self, model_path="fraud_mlp_weights.json"):
        self.model_path = model_path
        if os.path.exists(model_path):
            self.model = FraudMLP.load(model_path)
            print(f"[ENGINE] Successfully loaded FraudMLP model from {model_path}")
        else:
            print("[ENGINE] Warning: Model weights not found. Initializing untrained FraudMLP.")
            self.model = FraudMLP()

        # Typical baseline statistics from dataset for scaling and explainability
        self.amount_median = 32.50
        self.amount_iqr = 75.00
        self.time_median = 43200.0
        self.time_iqr = 28800.0

    def preprocess_features(self, amount, time_sec, v_features):
        """
        Scales Amount and Time using RobustScaler formulation: (x - median) / IQR,
        and constructs full 30-dimensional feature vector: [Time, V1..V28, Amount].
        """
        scaled_amount = (amount - self.amount_median) / max(1.0, self.amount_iqr)
        scaled_time = (time_sec - self.time_median) / max(1.0, self.time_iqr)

        # Ensure v_features has 28 values
        if len(v_features) != 28:
            v_arr = np.zeros(28)
            for i in range(min(len(v_features), 28)):
                v_arr[i] = v_features[i]
        else:
            v_arr = np.array(v_features, dtype=float)

        # Standard Kaggle order: Time, V1-V28, Amount
        feature_vector = np.concatenate([[scaled_time], v_arr, [scaled_amount]])
        return feature_vector.reshape(1, -1)

    def analyze_transaction(self, amount, time_sec=None, v_features=None, scenario_name="Custom Transaction"):
        """
        Evaluates a transaction, predicts fraud probability, and extracts
        explainable risk factors.
        """
        if time_sec is None:
            time_sec = 43200.0  # 12:00 PM default

        if v_features is None or len(v_features) == 0:
            # Baseline normal transaction PCA signature
            v_features = [0.0] * 28

        X = self.preprocess_features(amount, time_sec, v_features)
        raw_prob = float(self.model.predict_proba(X)[0])
        risk_score_pct = round(raw_prob * 100.0, 2)

        # Determine Risk Tier and Action
        if raw_prob >= 0.70:
            risk_tier = "CRITICAL FRAUD ALERT"
            action = "TRANSACTION BLOCKED"
            action_code = "BLOCK"
            badge_color = "red"
        elif raw_prob >= 0.35:
            risk_tier = "HIGH RISK"
            action = "TWO-FACTOR / MANUAL REVIEW"
            action_code = "REVIEW"
            badge_color = "amber"
        elif raw_prob >= 0.15:
            risk_tier = "ELEVATED RISK"
            action = "ALLOW WITH MONITORING"
            action_code = "MONITOR"
            badge_color = "yellow"
        else:
            risk_tier = "NORMAL / LOW RISK"
            action = "TRANSACTION APPROVED"
            action_code = "APPROVE"
            badge_color = "green"

        # Explainability & Risk Factor breakdown
        risk_factors = []
        hour_of_day = int((time_sec % 86400) / 3600)
        
        if 1 <= hour_of_day <= 5:
            risk_factors.append(f"Unusual Off-Peak Time: Transaction occurred at {hour_of_day:02d}:00 AM")
        
        if amount > 1500.0:
            risk_factors.append(f"High Amount Velocity: ${amount:,.2f} is significantly above median spend (${self.amount_median})")
        elif amount <= 2.00:
            risk_factors.append(f"Potential Card Testing: Micro-transaction amount (${amount:,.2f})")

        # Check key PCA fraud signatures
        # V14, V12, V10 strong negative shifts
        if v_features[13] < -2.5:
            risk_factors.append(f"V14 Anomaly Detected ({v_features[13]:.2f}): Strong historical fraud indicator")
        if v_features[11] < -2.5:
            risk_factors.append(f"V12 Anomaly Detected ({v_features[11]:.2f}): High correlation with compromised credentials")
        if v_features[9] < -2.0:
            risk_factors.append(f"V10 Anomaly Detected ({v_features[9]:.2f}): Unusual terminal / location pattern")
        if v_features[3] > 2.5:
            risk_factors.append(f"V4 Positive Deviation (+{v_features[3]:.2f}): Rapid multi-merchant authorization attempt")

        if not risk_factors:
            risk_factors.append("All behavioral, temporal, and PCA telemetry within standard expected variance.")

        return {
            "scenario": scenario_name,
            "amount": amount,
            "time_hour": f"{hour_of_day:02d}:00",
            "fraud_probability": round(raw_prob, 4),
            "risk_score_pct": risk_score_pct,
            "risk_tier": risk_tier,
            "action": action,
            "action_code": action_code,
            "badge_color": badge_color,
            "risk_factors": risk_factors,
            "features_summary": {
                "V14": round(v_features[13], 2),
                "V12": round(v_features[11], 2),
                "V10": round(v_features[9], 2),
                "V4": round(v_features[3], 2),
                "V11": round(v_features[10], 2)
            }
        }

    def get_preset_scenarios(self):
        """Returns pre-configured realistic transaction test scenarios."""
        # 1. Normal Daily Coffee
        scenarios = [
            {
                "id": "coffee",
                "name": "Local Coffee Shop Purchase",
                "amount": 4.75,
                "time_sec": 32400.0,  # 9:00 AM
                "v_features": [0.1, -0.2, 0.0, 0.1, 0.0, -0.1, 0.2, 0.0, 0.1, -0.1, 0.0, 0.2, 0.1, 0.0, -0.1, 0.1, 0.0, 0.0, 0.1, 0.0, 0.1, 0.0, -0.1, 0.0, 0.1, 0.0, 0.0, 0.0],
                "expected": "NORMAL"
            },
            {
                "id": "grocery",
                "name": "Supermarket Weekly Groceries",
                "amount": 142.50,
                "time_sec": 64800.0,  # 6:00 PM
                "v_features": [-0.3, 0.1, 0.2, -0.1, 0.3, 0.1, -0.2, 0.0, -0.1, 0.2, 0.1, -0.1, 0.0, 0.2, -0.1, 0.0, 0.1, -0.1, 0.0, 0.1, -0.1, 0.0, 0.1, -0.1, 0.0, 0.0, 0.1, 0.0],
                "expected": "NORMAL"
            },
            {
                "id": "midnight_burst",
                "name": "Midnight Electronics Mega-Purchase",
                "amount": 2850.00,
                "time_sec": 10800.0,  # 3:00 AM
                "v_features": [-1.2, 3.4, -0.8, 4.8, 1.2, -0.5, 0.2, -0.4, 1.1, -4.2, 3.8, -5.2, -0.6, -7.1, 0.4, -4.5, 0.3, -1.2, 1.8, 0.9, 2.1, 0.3, -0.2, 0.1, -0.3, 0.2, 0.5, 0.1],
                "expected": "CRITICAL FRAUD"
            },
            {
                "id": "card_testing",
                "name": "Stolen Card Bot Testing (Micro-Charge)",
                "amount": 1.20,
                "time_sec": 7200.0,   # 2:00 AM
                "v_features": [0.8, 2.9, -1.1, 3.9, 0.4, -0.2, -0.3, 0.2, -0.8, -3.1, 2.7, -4.4, 0.1, -6.0, -0.2, -3.8, 0.1, -0.9, 1.2, 0.6, 1.8, 0.1, 0.0, -0.2, 0.1, 0.1, 0.3, 0.0],
                "expected": "CRITICAL FRAUD"
            },
            {
                "id": "travel_luxury",
                "name": "Authorized Luxury Hotel Booking",
                "amount": 1250.00,
                "time_sec": 50400.0,  # 2:00 PM
                "v_features": [-0.5, 0.8, 0.4, 0.6, -0.2, 0.3, 0.5, -0.1, 0.4, -0.3, 0.2, 0.1, -0.2, -0.4, 0.1, 0.2, -0.1, 0.3, -0.2, 0.4, -0.1, 0.2, -0.1, 0.0, 0.2, -0.1, 0.0, 0.1],
                "expected": "NORMAL / ELEVATED"
            }
        ]
        return scenarios


if __name__ == "__main__":
    engine = FraudDetectionEngine()
    print("Testing Fraud Detection Engine with standard scenarios:")
    for sc in engine.get_preset_scenarios():
        res = engine.analyze_transaction(sc["amount"], sc["time_sec"], sc["v_features"], sc["name"])
        print(f"\nScenario: {res['scenario']}")
        print(f"  Amount: ${res['amount']:,.2f} | Time: {res['time_hour']}")
        print(f"  Risk Score: {res['risk_score_pct']}% | Tier: {res['risk_tier']}")
        print(f"  Action: {res['action']}")
        print(f"  Key Indicators: {'; '.join(res['risk_factors'])}")
