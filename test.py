from ultralytics import YOLO
import torch

model_path = 'best_overcrowded.pt'
try:
    model = YOLO(model_path)
    print("Model loaded successfully!")
except Exception as e:
    print(f"Error loading model: {e}")