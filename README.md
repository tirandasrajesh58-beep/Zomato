# Zomato
# 🍔 Zomato Delivery AI — Dual-Prediction System

A machine learning web application built with **Streamlit** that predicts both **Estimated Time of Arrival (ETA)** and **Late Delivery Risk (> 30 minutes)** in real time for Zomato food delivery orders.

---

## 🎯 What This Project Does

When a customer places an order, operations teams need two answers:
1. **ETA Prediction (Regression):** How many minutes will the delivery take?  
   - **Model:** Linear Regression  
   - **Test Performance:** Average Error (MAE) of **4.81 minutes**
2. **Late Delivery Risk (Classification):** Will this order arrive late (> 30 minutes)?  
   - **Model:** Logistic Regression  
   - **Test Performance:** **88.4% Accuracy**

---

## 📊 Dataset Summary

Trained on **42,444** cleaned delivery records (`zomato_cleaned.csv`) split 80% for training (**33,955 orders**) and 20% for testing (**8,489 orders**).

**Input Features:**
- **Numeric:** `distance_km`, `Delivery_person_Age`, `Delivery_person_Ratings`, `Vehicle_condition`, `multiple_deliveries`
- **Categorical (One-Hot Encoded):** `Road_traffic_density` (Low, Medium, High, Jam), `Weather_conditions` (Sunny, Cloudy, Windy, Stormy, Sandstorms, Fog), `Festival` (Yes, No)

---

## 📁 Project Files

| File | Description |
| :--- | :--- |
| `app.py` | Streamlit web app for real-time ETA and late-risk predictions |
| `eta_model.pkl` | Trained Linear Regression model |
| `late_model.pkl` | Trained Logistic Regression model |
| `feature_columns.pkl` | Saved feature column order for one-hot encoding |
| `requirements.txt` | Python dependencies needed to run the app |

---

## 🚀 How to Run Locally

1. Clone this repository:
   ```bash
   git clone [https://github.com/YOUR-USERNAME/zomato-delivery-ai.git](https://github.com/YOUR-USERNAME/zomato-delivery-ai.git)
   cd zomato-delivery-ai
