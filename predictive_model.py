import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

def create_predictive_model():
    """
    A simple Scikit-Learn script to predict if a trader will be profitable tomorrow 
    based on today's sentiment, leverage_use, and drawdown.
    """
    print("Loading data for predictive modeling...")
    
    # Load previously generated daily features
    try:
        trader_df = pd.read_csv("daily_trader_features.csv")
        btc_df = pd.read_csv("bitcoin_fear_greed_index.csv")
    except FileNotFoundError:
        print("Required CSV files not found. Ensure 'daily_trader_features.csv' and 'bitcoin_fear_greed_index.csv' exist.")
        return

    trader_df['timestamp'] = pd.to_datetime(trader_df['timestamp'])
    btc_df['date'] = pd.to_datetime(btc_df['date'])
    
    # Merge datasets
    df = pd.merge(trader_df, btc_df, left_on='timestamp', right_on='date', how='inner')
    df.rename(columns={'value': 'sentiment_value'}, inplace=True)
    
    df = df.sort_values(by=['account_id', 'date'])
    
    print("Engineering model features...")
    
    # Calculate Drawdown: We use negative PnL as a proxy for a drawdown day
    df['is_drawdown_day'] = (df['Daily_PnL'] < 0).astype(int)
    
    # Target Variable: Will they be profitable tomorrow?
    # Shift PnL backwards per account to get "tomorrow's PnL" on today's row
    df['next_day_pnl'] = df.groupby('account_id')['Daily_PnL'].shift(-1)
    df['profitable_tomorrow'] = (df['next_day_pnl'] > 0).astype(int)
    
    # Fill any NaN leverage with 1.0 (no leverage)
    df['Leverage_Mean'] = df['Leverage_Mean'].fillna(1.0)
    
    # Select features
    features = ['sentiment_value', 'Leverage_Mean', 'is_drawdown_day']
    target = 'profitable_tomorrow'
    
    # Drop rows where target is NaN (the last day of trading for any given account)
    model_df = df.dropna(subset=[target] + features).copy()
    
    # We just need enough global rows to train, not necessarily per user, given it's a simple RF
    if len(model_df) < 5:
        print("Not enough longitudinal data to build a reliable predictive model.")
        return
        
    X = model_df[features]
    y = model_df[target]
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Initialize and train Random Forest
    print("\nTraining Random Forest model...")
    rf_model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42, class_weight='balanced')
    rf_model.fit(X_train, y_train)
    
    # Predictions
    y_pred = rf_model.predict(X_test)
    
    print("\n--- Model Evaluation ---")
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    print("Feature Importances:")
    for feature, imp in zip(features, rf_model.feature_importances_):
        print(f" - {feature}: {imp:.4f}")
        
    return rf_model

if __name__ == "__main__":
    create_predictive_model()
