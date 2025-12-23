"""
Inference module for loading models and making predictions.
"""
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
import logging
from typing import Dict, Any

logger = logging.getLogger(__name__)


def load_model(model_path: str):
    """
    Load a trained model from disk.
    
    Args:
        model_path: Path to the model artifact (joblib file)
    
    Returns:
        Loaded model object
    """
    try:
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        model = joblib.load(model_path)
        logger.info(f"Model loaded successfully from {model_path}")
        return model
    
    except Exception as e:
        logger.error(f"Error loading model: {str(e)}")
        raise


def preprocess_input(input_data: Dict[str, Any]) -> pd.DataFrame:
    """
    Preprocess input data for prediction.
    
    Args:
        input_data: Dictionary with customer features
    
    Returns:
        Preprocessed DataFrame ready for model input
    """
    # Convert to DataFrame
    df = pd.DataFrame([input_data])
    
    # TODO: Add proper preprocessing pipeline
    # This is a placeholder - will be implemented after training
    
    return df


def predict_churn(input_data: Dict[str, Any], model_path: str, threshold: float = 0.5) -> Dict[str, Any]:
    """
    Make a churn prediction for given customer data.
    
    Args:
        input_data: Customer features as dictionary
        model_path: Path to trained model
        threshold: Classification threshold (default 0.5)
    
    Returns:
        Dictionary with prediction results
    """
    try:
        # Load model
        model = load_model(model_path)
        
        # Preprocess input
        X = preprocess_input(input_data)
        
        # Make prediction
        prediction_proba = model.predict_proba(X)[0][1]  # Probability of churn (class 1)
        prediction_label = 'churn' if prediction_proba >= threshold else 'no_churn'
        
        # Get feature importance (simplified SHAP alternative for now)
        feature_names = X.columns.tolist()
        
        # TODO: Implement proper SHAP values
        # For now, return placeholder
        top_features = [
            {'feature': feat, 'impact': 0.0} 
            for feat in feature_names[:5]
        ]
        
        result = {
            'prediction_proba': round(float(prediction_proba), 4),
            'label': prediction_label,
            'threshold': threshold,
            'explainability': {
                'top_features': top_features
            }
        }
        
        logger.info(f"Prediction made: {prediction_label} (prob: {prediction_proba:.4f})")
        return result
    
    except Exception as e:
        logger.error(f"Error during prediction: {str(e)}")
        raise


def batch_predict(data: pd.DataFrame, model_path: str) -> pd.DataFrame:
    """
    Make predictions for a batch of customers.
    
    Args:
        data: DataFrame with customer features
        model_path: Path to trained model
    
    Returns:
        DataFrame with predictions added
    """
    model = load_model(model_path)
    
    # Make predictions
    predictions_proba = model.predict_proba(data)[:, 1]
    predictions_label = (predictions_proba >= 0.5).astype(int)
    
    # Add to dataframe
    data['churn_probability'] = predictions_proba
    data['churn_prediction'] = predictions_label
    
    return data
