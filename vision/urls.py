from django.urls import path
from . import views

urlpatterns = [
    path('', views.vision_home, name='vision_home'),
    path('remove-bg/', views.remove_bg, name='remove_bg'),
    path('censor-face/', views.censor_face, name='censor_face'),
]