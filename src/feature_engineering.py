import pandas as pd
import numpy as np

def create_new_features(df):
    """Create new features from existing ones."""
    df_new = df.copy()
    
    # Price per square foot (only if price column exists)
    if 'price' in df_new.columns:
        df_new['price_per_sqft'] = df_new['price'] / df_new['size']
    
    # Room ratio features
    df_new['bed_bath_ratio'] = df_new['bedrooms'] / df_new['bathrooms']
    df_new['total_rooms'] = df_new['bedrooms'] + df_new['bathrooms']
    
    # Age categories
    df_new['age_category'] = pd.cut(df_new['age'], 
                                   bins=[0, 5, 10, 15, 100], 
                                   labels=['New', 'Recent', 'Moderate', 'Old'])
    
    # Size categories
    df_new['size_category'] = pd.cut(df_new['size'], 
                                    bins=[0, 1200, 1800, 2500, 10000], 
                                    labels=['Small', 'Medium', 'Large', 'XLarge'])
    
    # Location quality
    df_new['location_quality'] = pd.cut(df_new['location_score'], 
                                       bins=[0, 6, 8, 10], 
                                       labels=['Poor', 'Good', 'Excellent'])
    
    # Interaction features
    df_new['size_location_interaction'] = df_new['size'] * df_new['location_score']
    df_new['age_location_interaction'] = df_new['age'] * df_new['location_score']
    
    print(f"Created {len(df_new.columns) - len(df.columns)} new features")
    return df_new

def encode_categorical_features(df):
    """Encode categorical features."""
    df_encoded = df.copy()
    
    # One-hot encode categorical features
    categorical_columns = df_encoded.select_dtypes(include=['category', 'object']).columns
    
    for col in categorical_columns:
        if col != 'price':  # Don't encode the target variable
            dummies = pd.get_dummies(df_encoded[col], prefix=col, drop_first=True)
            df_encoded = pd.concat([df_encoded, dummies], axis=1)
            df_encoded.drop(col, axis=1, inplace=True)
    
    print(f"Encoded categorical features. New shape: {df_encoded.shape}")
    return df_encoded

def select_features(X, y, method='correlation', threshold=0.1):
    """Select features based on correlation with target."""
    if method == 'correlation':
        # Calculate correlation with target
        correlations = X.corrwith(y).abs().sort_values(ascending=False)
        
        # Select features above threshold
        selected_features = correlations[correlations > threshold].index.tolist()
        
        print(f"Selected {len(selected_features)} features based on correlation > {threshold}")
        print("Top 5 features by correlation:")
        print(correlations.head())
        
        return X[selected_features]
    
    return X

def create_polynomial_features(X, degree=2, include_bias=False):
    """Create polynomial features."""
    from sklearn.preprocessing import PolynomialFeatures
    
    poly = PolynomialFeatures(degree=degree, include_bias=include_bias)
    X_poly = poly.fit_transform(X)
    
    print(f"Created polynomial features. Shape: {X_poly.shape}")
    return X_poly, poly

if __name__ == "__main__":
    # Test feature engineering functions
    from data_preprocessing import load_data, clean_data
    
    df = load_data('../data/housing_data.csv')
    if df is not None:
        df_clean = clean_data(df)
        df_engineered = create_new_features(df_clean)
        df_encoded = encode_categorical_features(df_engineered)
        
        print("\nFeature engineering completed successfully!")
        print(f"Original features: {df.shape[1]}")
        print(f"Final features: {df_encoded.shape[1]}")
        print(f"New columns: {list(df_encoded.columns)}")