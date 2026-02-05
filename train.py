from ultralytics import YOLO
import os

def train_model():
    # Load a model
    model = YOLO("yolov8n.pt")  # load a pretrained model (recommended for training)

    # Use absolute path to dataset.yaml to avoid confusion
    dataset_yaml = os.path.abspath("dataset/dataset.yaml")

    # Train the model
    # epochs=50 is a good starting point. img=640 is standard.
    results = model.train(data=dataset_yaml, epochs=50, imgsz=640, project="runs/detect", name="flower_teddy_train")
    
    print("Training complete.")

if __name__ == "__main__":
    train_model()
