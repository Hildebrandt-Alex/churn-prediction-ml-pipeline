from django.urls import path
from . import views

app_name = 'mlapp'

urlpatterns = [
    path('predict/', views.predict_api, name='predict_api'),
    path('test-page/', views.test_page, name='test_page'),
    path('models/', views.model_list, name='model_list'),
]
