import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

class SimplePricePredictionModel:
    def __init__(self):
        self.models = {
            'Linear Regression': LinearRegression(),
            'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
            'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42)
        }
        self.best_model = None
        self.scaler = None
        self.feature_names = ['size', 'bedrooms', 'bathrooms', 'location_score', 'age', 'garage']
    
    def load_and_prepare_data(self, file_path):
        """Load and prepare data for training."""
        try:
            df = pd.read_csv(file_path)
            print(f"Data loaded successfully. Shape: {df.shape}")
        except FileNotFoundError:
            print(f"Error: File {file_path} not found.")
            return None, None, None, None
        
        # Use only basic features
        X = df[self.feature_names]
        y = df['price']
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Scale features
        self.scaler = StandardScaler()
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        print(f"Training set size: {X_train.shape}")
        print(f"Test set size: {X_test.shape}")
        
        return X_train_scaled, X_test_scaled, y_train, y_test
    
    def train_and_evaluate_models(self, X_train, X_test, y_train, y_test):
        """Train and evaluate all models."""
        print("Training and evaluating models...")
        
        results = {}
        
        for name, model in self.models.items():
            print(f"\nTraining {name}...")
            
            # Cross-validation
            cv_scores = cross_val_score(model, X_train, y_train, cv=5, 
                                      scoring='neg_mean_absolute_error')
            
            # Train model
            model.fit(X_train, y_train)
            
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
                'CV_MAE': -cv_scores.mean(),
                'model': model
            }
            
            print(f"  Cross-validation MAE: ${-cv_scores.mean():,.2f}")
            print(f"  Test MAE: ${mae:,.2f}")
            print(f"  Test RMSE: ${rmse:,.2f}")
            print(f"  Test R² Score: {r2:.3f}")
        
        # Find best model
        best_model_name = min(results.keys(), key=lambda x: results[x]['MAE'])
        self.best_model = results[best_model_name]['model']
        
        print(f"\nBest model: {best_model_name}")
        return results
    
    def save_model(self, filepath):
        """Save the trained model."""
        model_data = {
            'model': self.best_model,
            'scaler': self.scaler,
            'feature_names': self.feature_names
        }
        joblib.dump(model_data, filepath)
        print(f"Model saved to {filepath}")
    
    def predict_price(self, size, bedrooms, bathrooms, location_score, age, garage):
        """Make price prediction for new data."""
        if self.best_model is None or self.scaler is None:
            print("Model not trained yet!")
            return None
        
        # Create feature array
        features = np.array([[size, bedrooms, bathrooms, location_score, age, garage]])
        
        # Scale features
        features_scaled = self.scaler.transform(features)
        
        # Make prediction
        prediction = self.best_model.predict(features_scaled)
        return prediction[0]

def load_model(filepath):
    """Load a saved model."""
    model_data = joblib.load(filepath)
    return model_data['model'], model_data['scaler'], model_data['feature_names']

def predict_price_from_saved_model(filepath, size, bedrooms, bathrooms, location_score, age, garage):
    """Make a price prediction using saved model."""
    model, scaler, feature_names = load_model(filepath)
    
    # Create feature array
    features = np.array([[size, bedrooms, bathrooms, location_score, age, garage]])
    
    # Scale features
    features_scaled = scaler.transform(features)
    
    # Make prediction
    prediction = model.predict(features_scaled)
    return prediction[0]

if __name__ == "__main__":
    # Train the model
    predictor = SimplePricePredictionModel()
    
    # Load and prepare data
    X_train, X_test, y_train, y_test = predictor.load_and_prepare_data('data/housing_data.csv')
    
    if X_train is not None:
        # Train and evaluate models
        results = predictor.train_and_evaluate_models(X_train, X_test, y_train, y_test)
        
        # Save model
        predictor.save_model('models/simple_price_model.pkl')
        
        # Test predictions
        print("\n" + "="*50)
        print("TESTING PREDICTIONS")
        print("="*50)
        
        test_cases = [
            (1500, 2, 2, 7.0, 8, 0),  # Small house
            (2200, 4, 3, 9.0, 3, 1),  # Large house
            (1800, 3, 2, 8.5, 5, 1),  # Medium house
        ]
        
        for i, (size, bedrooms, bathrooms, location_score, age, garage) in enumerate(test_cases, 1):
            predicted_price = predictor.predict_price(size, bedrooms, bathrooms, location_score, age, garage)
            
            print(f"\nHouse {i}:")
            print(f"  Size: {size} sqft")
            print(f"  Bedrooms: {bedrooms}")
            print(f"  Bathrooms: {bathrooms}")
            print(f"  Location Score: {location_score}")
            print(f"  Age: {age} years")
            print(f"  Garage: {'Yes' if garage else 'No'}")
            print(f"  Predicted Price: ${predicted_price:,.2f}")
        
        print("\nModel training completed successfully!")