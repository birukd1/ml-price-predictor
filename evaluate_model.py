#!/usr/bin/env python3
"""
Model Evaluation Script
======================

This script evaluates the trained model and shows performance metrics.
"""

import sys
import os
sys.path.append('src')

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from simple_model import load_model
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def evaluate_model():
    print("📊 Model Evaluation Report")
    print("=" * 50)
    
    model_path = 'models/simple_price_model.pkl'
    data_path = 'data/housing_data.csv'
    
    # Check if files exist
    if not os.path.exists(model_path):
        print("❌ Model not found! Please run 'python src/simple_model.py' first.")
        return
    
    if not os.path.exists(data_path):
        print("❌ Data file not found!")
        return
    
    # Load model and data
    model, scaler, feature_names = load_model(model_path)
    df = pd.read_csv(data_path)
    
    print("✅ Model and data loaded successfully!")
    
    # Prepare data
    X = df[feature_names]
    y = df['price']
    X_scaled = scaler.transform(X)
    
    # Make predictions
    y_pred = model.predict(X_scaled)
    
    # Calculate metrics
    mae = mean_absolute_error(y, y_pred)
    rmse = np.sqrt(mean_squared_error(y, y_pred))
    r2 = r2_score(y, y_pred)
    mape = np.mean(np.abs((y - y_pred) / y)) * 100
    
    print(f"\n📈 Performance Metrics:")
    print(f"   Mean Absolute Error (MAE): ${mae:,.2f}")
    print(f"   Root Mean Square Error (RMSE): ${rmse:,.2f}")
    print(f"   R² Score: {r2:.3f}")
    print(f"   Mean Absolute Percentage Error: {mape:.2f}%")
    
    # Performance interpretation
    print(f"\n🎯 Model Performance:")
    if r2 > 0.9:
        print("   ✅ Excellent performance (R² > 0.9)")
    elif r2 > 0.8:
        print("   ✅ Good performance (R² > 0.8)")
    elif r2 > 0.7:
        print("   ⚠️  Fair performance (R² > 0.7)")
    else:
        print("   ❌ Poor performance (R² < 0.7)")
    
    if mape < 10:
        print("   ✅ Low prediction error (MAPE < 10%)")
    elif mape < 20:
        print("   ⚠️  Moderate prediction error (MAPE < 20%)")
    else:
        print("   ❌ High prediction error (MAPE > 20%)")
    
    # Show some predictions vs actual
    print(f"\n🔍 Sample Predictions vs Actual:")
    print("-" * 40)
    
    # Select a few random samples
    sample_indices = np.random.choice(len(df), min(5, len(df)), replace=False)
    
    for i in sample_indices:
        actual = y.iloc[i]
        predicted = y_pred[i]
        error = abs(actual - predicted)
        error_pct = (error / actual) * 100
        
        print(f"\n   House {i+1}:")
        print(f"     Size: {df.iloc[i]['size']} sqft, {df.iloc[i]['bedrooms']} bed, {df.iloc[i]['bathrooms']} bath")
        print(f"     Location: {df.iloc[i]['location_score']}, Age: {df.iloc[i]['age']} years")
        print(f"     Actual Price: ${actual:,.2f}")
        print(f"     Predicted Price: ${predicted:,.2f}")
        print(f"     Error: ${error:,.2f} ({error_pct:.1f}%)")
    
    # Feature importance (if available)
    if hasattr(model, 'feature_importances_'):
        print(f"\n🎯 Feature Importance:")
        print("-" * 25)
        
        importance = model.feature_importances_
        feature_importance = list(zip(feature_names, importance))
        feature_importance.sort(key=lambda x: x[1], reverse=True)
        
        for feature, importance in feature_importance:
            print(f"   {feature}: {importance:.3f}")
    
    print(f"\n📋 Dataset Summary:")
    print(f"   Total houses: {len(df)}")
    print(f"   Price range: ${df['price'].min():,.2f} - ${df['price'].max():,.2f}")
    print(f"   Average price: ${df['price'].mean():,.2f}")
    print(f"   Size range: {df['size'].min()} - {df['size'].max()} sqft")

if __name__ == "__main__":
    evaluate_model()