import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import learning_curve, validation_curve
import joblib

class ModelEvaluator:
    def __init__(self, model, scaler, X_test, y_test):
        self.model = model
        self.scaler = scaler
        self.X_test = X_test
        self.y_test = y_test
        self.y_pred = model.predict(X_test)
    
    def calculate_metrics(self):
        """Calculate comprehensive evaluation metrics."""
        metrics = {
            'MAE': mean_absolute_error(self.y_test, self.y_pred),
            'RMSE': np.sqrt(mean_squared_error(self.y_test, self.y_pred)),
            'R2': r2_score(self.y_test, self.y_pred),
            'MAPE': np.mean(np.abs((self.y_test - self.y_pred) / self.y_test)) * 100
        }
        
        print("Model Performance Metrics:")
        print(f"Mean Absolute Error (MAE): ${metrics['MAE']:,.2f}")
        print(f"Root Mean Square Error (RMSE): ${metrics['RMSE']:,.2f}")
        print(f"R² Score: {metrics['R2']:.3f}")
        print(f"Mean Absolute Percentage Error (MAPE): {metrics['MAPE']:.2f}%")
        
        return metrics
    
    def plot_predictions(self):
        """Plot actual vs predicted values."""
        plt.figure(figsize=(10, 6))
        
        plt.subplot(1, 2, 1)
        plt.scatter(self.y_test, self.y_pred, alpha=0.7)
        plt.plot([self.y_test.min(), self.y_test.max()], 
                [self.y_test.min(), self.y_test.max()], 'r--', lw=2)
        plt.xlabel('Actual Price')
        plt.ylabel('Predicted Price')
        plt.title('Actual vs Predicted Prices')
        
        plt.subplot(1, 2, 2)
        residuals = self.y_test - self.y_pred
        plt.scatter(self.y_pred, residuals, alpha=0.7)
        plt.axhline(y=0, color='r', linestyle='--')
        plt.xlabel('Predicted Price')
        plt.ylabel('Residuals')
        plt.title('Residual Plot')
        
        plt.tight_layout()
        plt.savefig('model_predictions.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_feature_importance(self):
        """Plot feature importance for tree-based models."""
        if hasattr(self.model, 'feature_importances_'):
            # Create feature names (simplified for this example)
            feature_names = ['size', 'bedrooms', 'bathrooms', 'location_score', 'age', 'garage']
            
            # Get feature importance
            importance = self.model.feature_importances_
            
            # Create DataFrame for plotting
            importance_df = pd.DataFrame({
                'feature': feature_names[:len(importance)],
                'importance': importance
            }).sort_values('importance', ascending=True)
            
            plt.figure(figsize=(10, 6))
            plt.barh(importance_df['feature'], importance_df['importance'])
            plt.xlabel('Feature Importance')
            plt.title('Feature Importance Plot')
            plt.tight_layout()
            plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
            plt.show()
        else:
            print("Feature importance not available for this model type.")
    
    def plot_learning_curve(self, X_train, y_train):
        """Plot learning curve to analyze model performance."""
        train_sizes, train_scores, val_scores = learning_curve(
            self.model, X_train, y_train, cv=5, 
            train_sizes=np.linspace(0.1, 1.0, 10),
            scoring='neg_mean_absolute_error'
        )
        
        train_mean = -train_scores.mean(axis=1)
        train_std = train_scores.std(axis=1)
        val_mean = -val_scores.mean(axis=1)
        val_std = val_scores.std(axis=1)
        
        plt.figure(figsize=(10, 6))
        plt.plot(train_sizes, train_mean, 'o-', label='Training Score')
        plt.fill_between(train_sizes, train_mean - train_std, 
                        train_mean + train_std, alpha=0.1)
        
        plt.plot(train_sizes, val_mean, 'o-', label='Validation Score')
        plt.fill_between(train_sizes, val_mean - val_std, 
                        val_mean + val_std, alpha=0.1)
        
        plt.xlabel('Training Set Size')
        plt.ylabel('Mean Absolute Error')
        plt.title('Learning Curve')
        plt.legend()
        plt.grid(True)
        plt.savefig('learning_curve.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def analyze_errors(self):
        """Analyze prediction errors in detail."""
        errors = np.abs(self.y_test - self.y_pred)
        
        print("\nError Analysis:")
        print(f"Mean Error: ${errors.mean():,.2f}")
        print(f"Median Error: ${np.median(errors):,.2f}")
        print(f"Max Error: ${errors.max():,.2f}")
        print(f"Min Error: ${errors.min():,.2f}")
        
        # Error distribution
        plt.figure(figsize=(12, 4))
        
        plt.subplot(1, 3, 1)
        plt.hist(errors, bins=20, alpha=0.7)
        plt.xlabel('Absolute Error')
        plt.ylabel('Frequency')
        plt.title('Error Distribution')
        
        plt.subplot(1, 3, 2)
        plt.boxplot(errors)
        plt.ylabel('Absolute Error')
        plt.title('Error Box Plot')
        
        plt.subplot(1, 3, 3)
        percentage_errors = (errors / self.y_test) * 100
        plt.hist(percentage_errors, bins=20, alpha=0.7)
        plt.xlabel('Percentage Error (%)')
        plt.ylabel('Frequency')
        plt.title('Percentage Error Distribution')
        
        plt.tight_layout()
        plt.savefig('error_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return errors
    
    def generate_report(self):
        """Generate comprehensive evaluation report."""
        print("="*50)
        print("MODEL EVALUATION REPORT")
        print("="*50)
        
        # Calculate metrics
        metrics = self.calculate_metrics()
        
        # Analyze errors
        errors = self.analyze_errors()
        
        # Model interpretation
        print("\nModel Interpretation:")
        if metrics['R2'] > 0.8:
            print("✓ Excellent model performance (R² > 0.8)")
        elif metrics['R2'] > 0.6:
            print("✓ Good model performance (R² > 0.6)")
        else:
            print("⚠ Model performance needs improvement (R² < 0.6)")
        
        if metrics['MAPE'] < 10:
            print("✓ Low prediction error (MAPE < 10%)")
        elif metrics['MAPE'] < 20:
            print("✓ Acceptable prediction error (MAPE < 20%)")
        else:
            print("⚠ High prediction error (MAPE > 20%)")
        
        return metrics

def evaluate_saved_model(model_path, X_test, y_test):
    """Evaluate a saved model."""
    # Load model
    model_data = joblib.load(model_path)
    model = model_data['model']
    scaler = model_data['scaler']
    
    # Create evaluator
    evaluator = ModelEvaluator(model, scaler, X_test, y_test)
    
    # Generate report
    metrics = evaluator.generate_report()
    
    # Create visualizations
    evaluator.plot_predictions()
    evaluator.plot_feature_importance()
    
    return evaluator, metrics

if __name__ == "__main__":
    # Example usage
    from model_training import PricePredictionModel
    
    # Load and prepare data
    predictor = PricePredictionModel()
    X_train, X_test, y_train, y_test = predictor.load_and_prepare_data('data/housing_data.csv')
    
    if X_train is not None:
        # Load saved model
        try:
            model_data = joblib.load('models/best_price_model.pkl')
            model = model_data['model']
            scaler = model_data['scaler']
            
            # Evaluate model
            evaluator = ModelEvaluator(model, scaler, X_test, y_test)
            metrics = evaluator.generate_report()
            
            # Create visualizations
            evaluator.plot_predictions()
            evaluator.plot_feature_importance()
            evaluator.plot_learning_curve(X_train, y_train)
            
        except FileNotFoundError:
            print("Model file not found. Please train the model first using model_training.py")