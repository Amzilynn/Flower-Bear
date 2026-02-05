# FlowerTeddy Detection Project

## Quick Start

### Run Prediction
```bash
python predict.py
```

This will:
- Auto-detect the best available model (`best_enhanced.pt` or `best.pt`)
- Run prediction on `I1.jpg` with 25% confidence threshold
- Save annotated image to `predictions/latest/I1.jpg`

### Custom Predictions
```python
from predict import predict

# Different image
predict("path/to/image.jpg")

# Lower confidence threshold
predict("I1.jpg", conf=0.10)
```

## Files

- `predict.py` - Main prediction script (use this!)
- `best.pt` - Trained YOLOv8n model
- `best_enhanced.pt` - Enhanced YOLOv8s model (if training completed)
- `train.py` - Basic training script
- `train_enhanced.py` - Enhanced training script

## Model Performance

**On Training Data (Ted movie clips):**
- Teddy Bear: 95% precision, 90% recall
- Flower: 93% precision, 47% recall

**On I1.jpg (Real teddy):**
- Low confidence (~10%) due to domain mismatch
- Training data: Animated Ted character
- I1.jpg: Real plush teddy bear

## Output Location

Results save to: `C:\Users\Dr.console\Desktop\IA-Camera-Challenge\runs\detect\predictions\latest\`

Note: YOLO automatically saves to this location regardless of project settings on your system.
