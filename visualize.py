from ultralytics import YOLO
import os
import glob

def visualize_predictions():
    # Path to the best model (will be available after training)
    # The training script saves to runs/detect/flower_teddy_train/weights/best.pt
    model_path = "best.pt"
    
    if not os.path.exists(model_path):
        print(f"Model not found at {model_path}. Please wait for training to finish.")
        return

    model = YOLO(model_path)

    # Run inference on validation images
    source_dir = "dataset/valid/images"
    # save=True saves images with boxes to runs/detect/predict
    # conf=0.25 is default confidence threshold
    results = model.predict(source=source_dir, save=True, conf=0.25, project="runs/detect", name="predict")
    
    print(f"Predictions saved to runs/detect/predict")

if __name__ == "__main__":
    visualize_predictions()
