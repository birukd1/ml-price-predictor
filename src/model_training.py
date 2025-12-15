import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from data_preprocessing import load_data, clean_data, prepare_features, scale_features
from feature_engineering import create_new_features, encode_categorical_features

class PricePredictionModel:
    def __init__(self):
        self.models = {
            'Linear Regression': LinearRegression(),
            'Random Forest': RandomForestRegressor(random_state=42),
            'Gradient Boosting': GradientBoostingRegressor(random_state=42)
        }
        self.best_model = None
        self.scaler = None
        self.model_scores = {}
    
    def load_and_prepare_data(self, file_path):
        """Load and prepare data for training."""
        # Load data
        df = load_data(file_path)
        if df is None:
            return None, None, None, None
        
        # Clean data
        df_clean = clean_data(df)
        
        # Feature engineering
        df_engineered = create_new_features(df_clean)
        df_encoded = encode_categorical_features(df_engineered)
        
        # Prepare features and target
        X, y = prepare_features(df_encoded)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Scale features
        X_train_scaled, X_test_scaled, scaler = scale_features(X_train, X_test)
        self.scaler = scaler
        
        return X_train_scaled, X_test_scaled, y_train, y_test
    
    def train_models(self, X_train, y_train):
        """Train all models."""
        print("Training models...")
        
        for name, model in self.models.items():
            print(f"\nTraining {name}...")
            
            # Cross-validation
            cv_scores = cross_val_score(model, X_train, y_train, cv=5, 
                                      scoring='neg_mean_absolute_error')
            
            # Train model
            model.fit(X_train, y_train)
            
            # Store results
            self.model_scores[name] = {
                'model': model,
                'cv_mae': -cv_scores.mean(),
                'cv_std': cv_scores.std()
            }
            
            print(f"Cross-validation MAE: {-cv_scores.mean():.2f} (+/- {cv_scores.std() * 2:.2f})")
    
    def evaluate_models(self, X_test, y_test):
        """Evaluate all trained models."""
        print("\nEvaluating models on test set...")
        
        results = {}
        
        for name, model_info in self.model_scores.items():
            model = model_info['model']
            
            # Make predictions
            y_pred = model.predict(X_test)
            
            # Calculate metrics
            mae = mean_absolute_error(y_test, y_pred)
            rmse = np.sqrt(mean_squared_error(y_test, y_pred))
            r2 = r2_score(y_test, y_pred)
            
            results[name] = {
                'MAE': mae,
                'RMSE': rmse,
                'R2': r2,
                'model': model
            }
            
            print(f"\n{name}:")
            print(f"  MAE: ${mae:,.2f}")
            print(f"  RMSE: ${rmse:,.2f}")
            print(f"  R² Score: {r2:.3f}")
        
        # Find best model
        best_model_name = min(results.keys(), key=lambda x: results[x]['MAE'])
        self.best_model = results[best_model_name]['model']
        
        print(f"\nBest model: {best_model_name}")
        return results
    
    def optimize_best_model(self, X_train, y_train):
        """Optimize hyperparameters for the best model."""
        print("\nOptimizing best model hyperparameters...")
        
        # Define parameter grids
        param_grids = {
            'Random Forest': {
                'n_estimators': [50, 100, 200],
                'max_depth': [None, 10, 20],
                'min_samples_split': [2, 5, 10]
            },
            'Gradient Boosting': {
                'n_estimators': [50, 100, 200],
                'learning_rate': [0.01, 0.1, 0.2],
                'max_depth': [3, 5, 7]
            }
        }
        
        # Find which model type is best
        if isinstance(self.best_model, RandomForestRegressor):
            model_type = 'Random Forest'
            base_model = RandomForestRegressor(random_state=42)
        elif isinstance(self.best_model, GradientBoostingRegressor):
            model_type = 'Gradient Boosting'
            base_model = GradientBoostingRegressor(random_state=42)
        else:
            print("Linear Regression doesn't need hyperparameter tuning.")
            return self.best_model
        
        # Grid search
        grid_search = GridSearchCV(
            base_model, 
            param_grids[model_type],
            cv=5,
            scoring='neg_mean_absolute_error',
            n_jobs=-1
        )
        
        grid_search.fit(X_train, y_train)
        
        print(f"Best parameters: {grid_search.best_params_}")
        print(f"Best CV score: {-grid_search.best_score_:.2f}")
        
        self.best_model = grid_search.best_estimator_
        return self.best_model
    
    def save_model(self, filepath):
        """Save the trained model."""
        model_data = {
            'model': self.best_model,
            'scaler': self.scaler
        }
        joblib.dump(model_data, filepath)
        print(f"Model saved to {filepath}")
    
    def predict_price(self, features):
        """Make price prediction for new data."""
        if self.best_model is None or self.scaler is None:
            print("Model not trained yet!")
            return None
        
        # Create DataFrame with proper feature names
        feature_names = ['size', 'bedrooms', 'bathrooms', 'location_score', 'age', 'garage']
        df_new = pd.DataFrame([features], columns=feature_names)
        
        # Apply same feature engineering as training
        df_engineered = create_new_features(df_new)
        df_encoded = encode_categorical_features(df_engineered)
        
        # Scale features
        features_scaled = self.scaler.transform(df_encoded)
        
        # Make prediction
        prediction = self.best_model.predict(features_scaled)
        return prediction[0]

def load_model(filepath):
    """Load a saved model."""
    model_data = joblib.load(filepath)
    return model_data['model'], model_data['scaler']

def predict_price(model, scaler, size, bedrooms, bathrooms, location_score, age, garage):
    """Make a price prediction using loaded model."""
    # Create DataFrame with proper feature names
    feature_names = ['size', 'bedrooms', 'bathrooms', 'location_score', 'age', 'garage']
    features = [size, bedrooms, bathrooms, location_score, age, garage]
    df_new = pd.DataFrame([features], columns=feature_names)
    
    # Apply same feature engineering as training
    df_engineered = create_new_features(df_new)
    df_encoded = encode_categorical_features(df_engineered)
    
    # Scale features
    features_scaled = scaler.transform(df_encoded)
    prediction = model.predict(features_scaled)
    return prediction[0]

if __name__ == "__main__":
    # Train the model
    predictor = PricePredictionModel()
    
    # Load and prepare data
    X_train, X_test, y_train, y_test = predictor.load_and_prepare_data('data/housing_data.csv')
    
    if X_train is not None:
        # Train models
        predictor.train_models(X_train, y_train)
        
        # Evaluate models
        results = predictor.evaluate_models(X_test, y_test)
        
        # Optimize best model
        optimized_model = predictor.optimize_best_model(X_train, y_train)
        
        # Save model
        predictor.save_model('models/best_price_model.pkl')
        
        # Test prediction
        test_features = [2000, 3, 2, 8.5, 5, 1]  # size, bedrooms, bathrooms, location_score, age, garage
        predicted_price = predictor.predict_price(test_features)
        print(f"\nTest prediction for {test_features}: ${predicted_price:,.2f}")
        
        print("\nModel training completed successfully!")