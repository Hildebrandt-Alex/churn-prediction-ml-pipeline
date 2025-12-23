"""
Training script for churn prediction model.
"""
import argparse
import joblib
import json
from pathlib import Path
import sys
from datetime import datetime

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, classification_report, confusion_matrix
)
import logging

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from src.preprocessing import preprocess_pipeline

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def train_model(X_train, y_train, model_type='random_forest', **params):
    """
    Train a classification model.
    
    Args:
        X_train: Training features
        y_train: Training target
        model_type: Type of model to train
        **params: Model hyperparameters
    
    Returns:
        Trained model
    """
    if model_type == 'random_forest':
        model = RandomForestClassifier(
            n_estimators=params.get('n_estimators', 100),
            max_depth=params.get('max_depth', 10),
            random_state=params.get('random_state', 42),
            n_jobs=-1
        )
    elif model_type == 'logistic_regression':
        model = LogisticRegression(
            max_iter=params.get('max_iter', 1000),
            random_state=params.get('random_state', 42),
            n_jobs=-1
        )
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    logger.info(f"Training {model_type} model...")
    model.fit(X_train, y_train)
    logger.info("Training completed!")
    
    return model


def evaluate_model(model, X_test, y_test):
    """
    Evaluate model performance.
    
    Args:
        model: Trained model
        X_test: Test features
        y_test: Test target
    
    Returns:
        Dictionary with metrics
    """
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred),
        'recall': recall_score(y_test, y_pred),
        'f1_score': f1_score(y_test, y_pred),
        'roc_auc': roc_auc_score(y_test, y_pred_proba)
    }
    
    logger.info("Model Evaluation:")
    for metric_name, value in metrics.items():
        logger.info(f"  {metric_name}: {value:.4f}")
    
    return metrics


def save_model(model, output_path, metadata=None):
    """
    Save trained model to disk.
    
    Args:
        model: Trained model
        output_path: Path to save model
        metadata: Optional metadata dictionary
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Save model
    joblib.dump(model, output_path)
    logger.info(f"Model saved to {output_path}")
    
    # Save metadata if provided
    if metadata:
        metadata_path = output_path.with_suffix('.json')
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        logger.info(f"Metadata saved to {metadata_path}")


def main():
    parser = argparse.ArgumentParser(description='Train churn prediction model')
    parser.add_argument('--data', type=str, required=True, help='Path to training data CSV')
    parser.add_argument('--output', type=str, default='media/models/churn_model.joblib',
                        help='Output path for trained model')
    parser.add_argument('--model-type', type=str, default='random_forest',
                        choices=['random_forest', 'logistic_regression'],
                        help='Type of model to train')
    parser.add_argument('--test-size', type=float, default=0.2,
                        help='Proportion of data for testing')
    parser.add_argument('--random-state', type=int, default=42,
                        help='Random seed for reproducibility')
    
    args = parser.parse_args()
    
    logger.info("="*60)
    logger.info("Churn Prediction Model Training")
    logger.info("="*60)
    
    # Preprocess data
    logger.info(f"Loading and preprocessing data from {args.data}")
    data = preprocess_pipeline(
        filepath=args.data,
        target_col='Churn',
        test_size=args.test_size
    )
    
    X_train = data['X_train']
    X_test = data['X_test']
    y_train = data['y_train']
    y_test = data['y_test']
    feature_names = data['feature_names']
    
    # Train model
    model = train_model(
        X_train, y_train,
        model_type=args.model_type,
        random_state=args.random_state
    )
    
    # Evaluate
    metrics = evaluate_model(model, X_test, y_test)
    
    # Prepare metadata
    metadata = {
        'model_type': args.model_type,
        'training_date': datetime.now().isoformat(),
        'data_path': args.data,
        'metrics': metrics,
        'feature_names': feature_names,
        'n_features': len(feature_names),
        'train_samples': len(X_train),
        'test_samples': len(X_test),
        'random_state': args.random_state
    }
    
    # Save model
    save_model(model, args.output, metadata)
    
    logger.info("="*60)
    logger.info("Training completed successfully!")
    logger.info("="*60)


if __name__ == '__main__':
    main()
