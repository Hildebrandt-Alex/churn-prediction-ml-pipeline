from django.contrib import admin
from .models import ModelRun, Prediction


@admin.register(ModelRun)
class ModelRunAdmin(admin.ModelAdmin):
    list_display = ['name', 'model_type', 'created_at', 'is_active']
    list_filter = ['is_active', 'model_type', 'created_at']
    search_fields = ['name', 'description']
    readonly_fields = ['created_at']
    fieldsets = (
        ('Basic Information', {
            'fields': ('name', 'model_type', 'description', 'is_active')
        }),
        ('Model Details', {
            'fields': ('artifact_path', 'params', 'metrics')
        }),
        ('Metadata', {
            'fields': ('created_at',)
        }),
    )


@admin.register(Prediction)
class PredictionAdmin(admin.ModelAdmin):
    list_display = ['id', 'model_run', 'label', 'probability', 'created_at']
    list_filter = ['model_run', 'created_at']
    search_fields = ['id']
    readonly_fields = ['created_at', 'prediction_time_ms']
    fieldsets = (
        ('Prediction Info', {
            'fields': ('model_run', 'created_at', 'prediction_time_ms')
        }),
        ('Data', {
            'fields': ('input_data', 'output', 'shap_values')
        }),
    )
    
    def probability(self, obj):
        return f"{obj.probability:.4f}" if obj.probability else "N/A"
    probability.short_description = 'Probability'
