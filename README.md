# FlowerTeddy Detection Project

## Quick Start

### Run Prediction
```bash
python predict.py
```

This will:
- Auto-detect the best available model (`best_enhanced.pt` or `best.pt`)
- Run prediction with 25% confidence threshold
- Save annotated image to `/predictions`

### Custom Predictions
```python
from predict import predict

# Different image
predict("path/to/image.jpg")

```

## Files

- `predict.py` - Main prediction script (use this!)
- `best.pt` - Trained YOLOv8n model
- `best_enhanced.pt` - Enhanced YOLOv8s model 
- `train.py` - Training script
- `train_enhanced.py` - Enhanced training script

## Model Performance

**On Training Data (Ted movie clips):**
- Teddy Bear: 95% precision, 90% recall
- Flower: 93% precision, 87% recall




