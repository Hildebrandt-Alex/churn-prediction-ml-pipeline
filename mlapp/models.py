from django.db import models
from django.utils import timezone
import json


class ModelRun(models.Model):
    """
    Stores metadata about trained models.
    """
    name = models.CharField(max_length=255, unique=True)
    created_at = models.DateTimeField(default=timezone.now)
    params = models.JSONField(default=dict, help_text="Training parameters as JSON")
    metrics = models.JSONField(default=dict, help_text="Model metrics (AUC, accuracy, etc.)")
    artifact_path = models.CharField(max_length=500, help_text="Path to model artifact (joblib)")
    model_type = models.CharField(max_length=100, default='scikit-learn', help_text="Model framework")
    is_active = models.BooleanField(default=True, help_text="Is this model currently in use?")
    description = models.TextField(blank=True, null=True)
    
    class Meta:
        ordering = ['-created_at']
        verbose_name = 'Model Run'
        verbose_name_plural = 'Model Runs'
    
    def __str__(self):
        return f"{self.name} ({self.created_at.strftime('%Y-%m-%d')})"
    
    def get_metrics_display(self):
        """Format metrics for display"""
        if not self.metrics:
            return "No metrics available"
        return json.dumps(self.metrics, indent=2)


class Prediction(models.Model):
    """
    Stores individual predictions made by models.
    """
    model_run = models.ForeignKey(
        ModelRun, 
        on_delete=models.CASCADE, 
        related_name='predictions'
    )
    input_data = models.JSONField(help_text="Input features as JSON")
    output = models.JSONField(help_text="Prediction output (probability, label, etc.)")
    shap_values = models.JSONField(
        null=True, 
        blank=True, 
        help_text="SHAP values for explainability"
    )
    created_at = models.DateTimeField(default=timezone.now)
    prediction_time_ms = models.FloatField(
        null=True, 
        blank=True, 
        help_text="Time taken for prediction in milliseconds"
    )
    
    class Meta:
        ordering = ['-created_at']
        verbose_name = 'Prediction'
        verbose_name_plural = 'Predictions'
        indexes = [
            models.Index(fields=['-created_at']),
            models.Index(fields=['model_run', '-created_at']),
        ]
    
    def __str__(self):
        pred_label = self.output.get('label', 'unknown')
        return f"Prediction #{self.id} - {pred_label} ({self.created_at.strftime('%Y-%m-%d %H:%M')})"
    
    @property
    def probability(self):
        """Get prediction probability"""
        return self.output.get('prediction_proba', None)
    
    @property
    def label(self):
        """Get prediction label"""
        return self.output.get('label', None)
