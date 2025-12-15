import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

def load_data(file_path):
    """Load housing data from CSV file."""
    try:
        df = pd.read_csv(file_path)
        print(f"Data loaded successfully. Shape: {df.shape}")
        return df
    except FileNotFoundError:
        print(f"Error: File {file_path} not found.")
        return None

def clean_data(df):
    """Clean the dataset by handling missing values and outliers."""
    # Check for missing values
    missing_values = df.isnull().sum()
    print("Missing values per column:")
    print(missing_values)
    
    # Fill missing values with median for numerical columns
    numerical_columns = df.select_dtypes(include=[np.number]).columns
    for col in numerical_columns:
        if df[col].isnull().sum() > 0:
            df[col].fillna(df[col].median(), inplace=True)
    
    # Remove outliers using IQR method
    for col in ['size', 'price']:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        # Count outliers
        outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)]
        print(f"Outliers in {col}: {len(outliers)}")
        
        # Remove outliers
        df = df[(df[col] >= lower_bound) & (df[col] <= upper_bound)]
    
    print(f"Data after cleaning. Shape: {df.shape}")
    return df

def prepare_features(df):
    """Prepare features and target variable."""
    # Separate features and target
    X = df.drop('price', axis=1)
    y = df['price']
    
    print(f"Features shape: {X.shape}")
    print(f"Target shape: {y.shape}")
    
    return X, y

def scale_features(X_train, X_test):
    """Scale features using StandardScaler."""
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print("Features scaled successfully.")
    return X_train_scaled, X_test_scaled, scaler

if __name__ == "__main__":
    # Test the preprocessing functions
    df = load_data('../data/housing_data.csv')
    if df is not None:
        df_clean = clean_data(df)
        X, y = prepare_features(df_clean)
        print("\nData preprocessing completed successfully!")
        print(f"Final dataset shape: {df_clean.shape}")
        print(f"Features: {list(X.columns)}")