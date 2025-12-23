from django.shortcuts import render
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_http_methods
from rest_framework.decorators import api_view
from rest_framework.response import Response
from rest_framework import status
import json
import time
import logging

from .models import ModelRun, Prediction
from src.inference import load_model, predict_churn

logger = logging.getLogger(__name__)


@api_view(['POST'])
def predict_api(request):
    """
    API endpoint for churn prediction.
    
    Accepts JSON with customer features and returns prediction.
    """
    try:
        # Get input data
        input_data = request.data
        
        if not input_data:
            return Response(
                {'error': 'No input data provided'}, 
                status=status.HTTP_400_BAD_REQUEST
            )
        
        # Get active model
        try:
            model_run = ModelRun.objects.filter(is_active=True).latest('created_at')
        except ModelRun.DoesNotExist:
            return Response(
                {'error': 'No active model found. Please train a model first.'}, 
                status=status.HTTP_404_NOT_FOUND
            )
        
        # Load model and make prediction
        start_time = time.time()
        
        try:
            result = predict_churn(input_data, model_run.artifact_path)
        except Exception as e:
            logger.error(f"Prediction error: {str(e)}")
            return Response(
                {'error': f'Prediction failed: {str(e)}'}, 
                status=status.HTTP_500_INTERNAL_SERVER_ERROR
            )
        
        prediction_time_ms = (time.time() - start_time) * 1000
        
        # Save prediction to database
        prediction = Prediction.objects.create(
            model_run=model_run,
            input_data=input_data,
            output=result,
            prediction_time_ms=prediction_time_ms,
            shap_values=result.get('explainability', {})
        )
        
        # Add metadata to response
        result['prediction_id'] = prediction.id
        result['model_run_id'] = model_run.id
        result['model_name'] = model_run.name
        result['prediction_time_ms'] = round(prediction_time_ms, 2)
        
        return Response(result, status=status.HTTP_200_OK)
    
    except Exception as e:
        logger.error(f"Unexpected error in predict_api: {str(e)}")
        return Response(
            {'error': 'Internal server error'}, 
            status=status.HTTP_500_INTERNAL_SERVER_ERROR
        )


@require_http_methods(["GET"])
def test_page(request):
    """
    Render test page with form for manual predictions.
    """
    try:
        active_model = ModelRun.objects.filter(is_active=True).latest('created_at')
        model_info = {
            'name': active_model.name,
            'created_at': active_model.created_at,
            'metrics': active_model.metrics
        }
    except ModelRun.DoesNotExist:
        model_info = None
    
    context = {
        'model_info': model_info,
        'page_title': 'Churn Prediction - Test Page'
    }
    
    return render(request, 'mlapp/test_page.html', context)


@api_view(['GET'])
def model_list(request):
    """
    List all available models with their metadata.
    """
    models = ModelRun.objects.all()
    
    model_data = []
    for model in models:
        model_data.append({
            'id': model.id,
            'name': model.name,
            'model_type': model.model_type,
            'created_at': model.created_at.isoformat(),
            'is_active': model.is_active,
            'metrics': model.metrics,
            'prediction_count': model.predictions.count()
        })
    
    return Response({
        'count': len(model_data),
        'models': model_data
    })
