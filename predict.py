"""
Simple prediction script for FlowerTeddy model.
Auto-detects best available model and saves results to predictions/ folder.
"""
from ultralytics import YOLO
import os

def predict(image_path="I1.jpg", conf=0.25):
    # Auto-detect best model
    model = "best_enhanced.pt" if os.path.exists("best_enhanced.pt") else "best.pt"
    
    if not os.path.exists(model):
        print("❌ No model found!")
        return
    
    # Run prediction
    print(f"\n{'='*60}")
    print(f"Model: {model} | Image: {image_path} | Confidence: {conf:.0%}")
    print(f"{'='*60}\n")
    
    results = YOLO(model).predict(
        source=image_path,
        save=True,
        conf=conf,
        project="predictions",
        name="latest",
        exist_ok=True
    )
    
    # Show results
    for r in results:
        if len(r.boxes) > 0:
            print(f"✓ Detected {len(r.boxes)} object(s):\n")
            for i, box in enumerate(r.boxes):
                cls_name = r.names[int(box.cls[0])]
                confidence = float(box.conf[0])
                print(f"  {i+1}. {cls_name.upper():12} - {confidence:.1%}")
        else:
            print(f"✗ No objects detected at {conf:.0%} confidence")
    
    print(f"\n📁 Results saved to: predictions/latest/")
    print(f"{'='*60}\n")

if __name__ == "__main__":
    predict()
