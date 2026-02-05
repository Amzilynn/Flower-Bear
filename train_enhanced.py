from ultralytics import YOLO
import os

def train_enhanced_model():
    """
    Enhanced training with better hyperparameters for improved accuracy
    """
    # Load a model - using YOLOv8s (small) instead of n (nano) for better accuracy
    # Options: yolov8n.pt (fastest, least accurate) -> yolov8s.pt -> yolov8m.pt -> yolov8l.pt (slowest, most accurate)
    model = YOLO("yolov8s.pt")  # Small model - good balance of speed and accuracy
    
    # Use absolute path to dataset.yaml
    dataset_yaml = os.path.abspath("data.yaml")
    
    # Enhanced training parameters
    results = model.train(
        data=dataset_yaml,
        epochs=100,              # More epochs for better learning (increased from 50)
        imgsz=640,               # Image size
        batch=16,                # Batch size - adjust based on GPU memory
        patience=20,             # Early stopping patience
        save=True,               # Save checkpoints
        
        # Optimization parameters
        optimizer='AdamW',       # AdamW optimizer (better than SGD for small datasets)
        lr0=0.001,              # Initial learning rate
        lrf=0.01,               # Final learning rate (lr0 * lrf)
        momentum=0.937,         # SGD momentum/Adam beta1
        weight_decay=0.0005,    # Optimizer weight decay
        
        # Augmentation parameters (helps with low-quality images)
        hsv_h=0.015,            # HSV-Hue augmentation
        hsv_s=0.7,              # HSV-Saturation augmentation
        hsv_v=0.4,              # HSV-Value augmentation
        degrees=10.0,           # Rotation augmentation (+/- deg)
        translate=0.1,          # Translation augmentation (+/- fraction)
        scale=0.5,              # Scaling augmentation (+/- gain)
        shear=0.0,              # Shear augmentation (+/- deg)
        perspective=0.0,        # Perspective augmentation (+/- fraction)
        flipud=0.0,             # Vertical flip probability
        fliplr=0.5,             # Horizontal flip probability
        mosaic=1.0,             # Mosaic augmentation probability
        mixup=0.1,              # Mixup augmentation probability
        copy_paste=0.0,         # Copy-paste augmentation probability
        
        # Model improvements
        dropout=0.0,            # Dropout regularization
        
        # Output settings
        project="runs/detect",
        name="flower_teddy_enhanced",
        exist_ok=True,
        
        # Additional settings
        pretrained=True,        # Use pretrained weights
        verbose=True,           # Verbose output
        seed=0,                 # Random seed for reproducibility
        deterministic=True,     # Deterministic training
        single_cls=False,       # Train as multi-class
        rect=False,             # Rectangular training
        cos_lr=True,            # Cosine learning rate scheduler
        close_mosaic=10,        # Disable mosaic augmentation for final epochs
        amp=True,               # Automatic Mixed Precision training
        
        # Validation settings
        val=True,               # Validate/test during training
        plots=True,             # Save plots
    )
    
    # Save the best model to root directory for easy access
    best_model_path = os.path.join("runs/detect/flower_teddy_enhanced/weights/best.pt")
    if os.path.exists(best_model_path):
        import shutil
        shutil.copy(best_model_path, "best_enhanced.pt")
        print(f"\n✓ Best model saved to: best_enhanced.pt")
    
    print("\n" + "="*50)
    print("Enhanced Training Complete!")
    print("="*50)
    print(f"Results saved to: runs/detect/flower_teddy_enhanced")
    print(f"Best model: best_enhanced.pt")
    print("="*50)

if __name__ == "__main__":
    train_enhanced_model()
