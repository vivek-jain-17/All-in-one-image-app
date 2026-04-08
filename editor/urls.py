from django.urls import path
from . import views

urlpatterns = [
    path('', views.editor_home, name='editor_home'),
    path('process/', views.process_image, name='process_image'), # API endpoint for real-time updates
]