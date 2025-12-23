"""
Data preprocessing utilities.
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import logging

logger = logging.getLogger(__name__)


def load_data(filepath: str) -> pd.DataFrame:
    """
    Load data from CSV file.
    
    Args:
        filepath: Path to CSV file
    
    Returns:
        DataFrame with loaded data
    """
    try:
        df = pd.read_csv(filepath)
        logger.info(f"Data loaded: {df.shape[0]} rows, {df.shape[1]} columns")
        return df
    except Exception as e:
        logger.error(f"Error loading data: {str(e)}")
        raise


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean and prepare data for modeling.
    
    Args:
        df: Raw DataFrame
    
    Returns:
        Cleaned DataFrame
    """
    df = df.copy()
    
    # Remove customerID if present (not a feature)
    if 'customerID' in df.columns:
        df = df.drop('customerID', axis=1)
    
    # Handle missing values
    df = df.dropna()
    
    # Convert TotalCharges to numeric (if present)
    if 'TotalCharges' in df.columns:
        df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
        df = df.dropna(subset=['TotalCharges'])
    
    logger.info(f"Data cleaned: {df.shape[0]} rows remaining")
    return df


def encode_features(df: pd.DataFrame, target_col: str = 'Churn') -> tuple:
    """
    Encode categorical features and separate target.
    
    Args:
        df: DataFrame with features
        target_col: Name of target column
    
    Returns:
        Tuple of (X, y, feature_names)
    """
    df = df.copy()
    
    # Separate target
    if target_col in df.columns:
        y = df[target_col].map({'Yes': 1, 'No': 0})
        X = df.drop(target_col, axis=1)
    else:
        y = None
        X = df
    
    # One-hot encode categorical features
    categorical_cols = X.select_dtypes(include=['object']).columns.tolist()
    X = pd.get_dummies(X, columns=categorical_cols, drop_first=True)
    
    feature_names = X.columns.tolist()
    
    logger.info(f"Features encoded: {len(feature_names)} features")
    return X, y, feature_names


def split_data(X: pd.DataFrame, y: pd.Series, test_size: float = 0.2, random_state: int = 42):
    """
    Split data into train and test sets.
    
    Args:
        X: Features
        y: Target
        test_size: Proportion of test set
        random_state: Random seed
    
    Returns:
        X_train, X_test, y_train, y_test
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    logger.info(f"Data split: Train={len(X_train)}, Test={len(X_test)}")
    return X_train, X_test, y_train, y_test


def scale_features(X_train: pd.DataFrame, X_test: pd.DataFrame = None):
    """
    Scale numerical features using StandardScaler.
    
    Args:
        X_train: Training features
        X_test: Test features (optional)
    
    Returns:
        Scaled X_train, X_test (if provided), scaler object
    """
    scaler = StandardScaler()
    
    # Get numerical columns
    numerical_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
    
    # Fit and transform training data
    X_train_scaled = X_train.copy()
    X_train_scaled[numerical_cols] = scaler.fit_transform(X_train[numerical_cols])
    
    if X_test is not None:
        X_test_scaled = X_test.copy()
        X_test_scaled[numerical_cols] = scaler.transform(X_test[numerical_cols])
        return X_train_scaled, X_test_scaled, scaler
    
    return X_train_scaled, scaler


def preprocess_pipeline(filepath: str, target_col: str = 'Churn', test_size: float = 0.2):
    """
    Complete preprocessing pipeline.
    
    Args:
        filepath: Path to data file
        target_col: Target column name
        test_size: Test set proportion
    
    Returns:
        Dictionary with preprocessed data and metadata
    """
    # Load and clean
    df = load_data(filepath)
    df = clean_data(df)
    
    # Encode
    X, y, feature_names = encode_features(df, target_col)
    
    # Split
    X_train, X_test, y_train, y_test = split_data(X, y, test_size=test_size)
    
    # Scale
    X_train_scaled, X_test_scaled, scaler = scale_features(X_train, X_test)
    
    return {
        'X_train': X_train_scaled,
        'X_test': X_test_scaled,
        'y_train': y_train,
        'y_test': y_test,
        'feature_names': feature_names,
        'scaler': scaler
    }
