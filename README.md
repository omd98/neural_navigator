# Neural Navigator

A multi-modal deep learning model that acts as a "Smart GPS" - given a 2D map image and a text command (e.g., "Go to the Red Circle"), it predicts a sequence of (x, y) coordinates representing the path to the target.

## Project Structure

```
neural_navigator/
├── data_loader.py       # PyTorch Dataset & DataLoader implementation
├── model.py             # Multi-modal neural network architecture
├── train.py             # Training loop with MSE loss and logging
├── predict.py           # Inference script with path visualization
├── evaluate.py          # Accuracy evaluation metrics
├── plot_loss.py         # Loss curve plotting utility
├── requirements.txt     # Python dependencies
├── outputs/             # Training artifacts
│   ├── best_model.pt              # Best model checkpoint
│   ├── training_loss_curves.png   # Loss visualization
│   └── training_history.json      # Training metrics
└── predictions/         # Sample prediction visualizations
```
dataset: https://github.com/omd98/neural_nvaigator_assignment_dataset

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Training
```bash
python train.py --epochs 50 --batch_size 32 --lr 0.001
```

### Inference
```bash
# Predict on test set
python predict.py --num_samples 10

# Single image prediction
python predict.py --image path/to/image.png --text "Go to the Blue Triangle"
```

### Evaluation
```bash
python evaluate.py
```

## Model Architecture

The Neural Navigator uses a multi-modal architecture with three main components:

1. **Vision Encoder (CNN)**
   - 5-layer convolutional network: 3→32→64→128→256→512 channels
   - Outputs both global features (via pooling) and spatial features (4x4 grid)
   - BatchNorm and ReLU activations

2. **Text Encoder**
   - Learnable token embeddings (vocabulary size: 15)
   - Positional encoding for sequence awareness
   - Projects to global text representation

3. **Fusion + Transformer Decoder**
   - Concatenates global image and text features
   - 4-layer Transformer decoder with cross-attention to combined memory
   - Outputs 10 (x, y) coordinate pairs via MLP head with Sigmoid activation

**Total Parameters:** 8.8M trainable

## Training Results

- **Best Validation MSE:** 0.0101 (epoch 12)
- **Final Training MSE:** 0.0018
- **Training Time:** ~2 minutes on CUDA GPU

![Training Loss Curves](outputs/training_loss_curves.png)

---

## Challenges & Solutions

### What was the hardest part of this task?

The most challenging aspect was **designing the multi-modal fusion architecture** to effectively combine visual and textual information. The core difficulty lies in ensuring the model learns to:

1. **Spatially ground language** - The text "Red Circle" must be associated with specific pixel regions in the image
2. **Generate coherent sequential outputs** - The 10-point path must form a smooth trajectory, not just random coordinates

My initial approach of simply concatenating global image and text features performed poorly because it lost spatial information. The solution was a **hybrid fusion strategy**:
- Use global features for high-level semantic understanding (which shape to target)
- Preserve spatial CNN features (4x4 grid = 16 spatial tokens) for the decoder to attend to
- Let the Transformer's cross-attention mechanism learn where to look based on the text

This required careful dimensionality management to ensure the decoder could attend to both modalities simultaneously.

### Specific Bug: NumPy/Matplotlib Version Incompatibility

**The Bug:** After training completed successfully, the loss curve plotting failed with a cryptic error:
```
AttributeError: _ARRAY_API not found
ImportError: numpy.core.multiarray failed to import
```

**How I Identified It:**
1. The error occurred only when importing matplotlib, not during the PyTorch training
2. The traceback showed `matplotlib._path` failing to load
3. The warning message mentioned "NumPy 1.x cannot be run in NumPy 2.2.6"

**Debugging Process:**
1. **Hypothesis:** System matplotlib was compiled against NumPy 1.x but the environment has NumPy 2.x (installed with PyTorch)
2. **Verification:** Ran `python3 -c "import numpy; print(numpy.__version__)"` → confirmed NumPy 2.2.6
3. **Root Cause:** The system-installed matplotlib (`/usr/lib/python3/dist-packages/matplotlib`) was built for NumPy 1.x ABI, which is binary-incompatible with NumPy 2.x

**Solution:**
Rather than modifying the system environment (which could break other tools), I implemented a **graceful fallback**:

```python
def try_import_matplotlib():
    """Try to import matplotlib, return None if unavailable."""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        return plt
    except (ImportError, AttributeError):
        return None
```

Then created `plot_loss.py` with a PIL-based plotting fallback that renders loss curves using only Pillow (which works with any NumPy version). This made the codebase robust to environment inconsistencies without requiring system changes.

**Lesson Learned:** Always design for graceful degradation when dealing with visualization libraries, as they often have complex native dependencies.

### Accuracy Achieved on Test Dataset

Since the test set does not include ground-truth paths (only target shape/color), evaluation was performed on the **validation set** (100 samples, 10% of training data held out):

| Metric | Value |
|--------|-------|
| **Average MSE (normalized)** | 0.0111 |
| **RMSE** | 13.51 pixels |
| **Average Endpoint Error** | 27.29 pixels |
| **Relative Error** | 21.3% of image size |
| **Accuracy (within 10px)** | 15.0% |
| **Accuracy (within 5px)** | 7.0% |

**Interpretation:**
- The model achieves reasonable path prediction with ~13.5 pixel RMSE along the trajectory
- Endpoint accuracy is lower because errors accumulate over the 10-point sequence
- The 21.3% relative error indicates the model generally identifies the correct target region but lacks pixel-precise accuracy

**Factors Limiting Accuracy:**
1. **Small dataset** (1000 training samples) limits generalization
2. **No data augmentation** (rotations, color jitter could help)
3. **Simple vocabulary** (15 tokens) - could benefit from subword tokenization
4. **Short training** (50 epochs) - more epochs with early stopping might improve results

**Visual Quality:** Despite numerical metrics, the predicted paths visually navigate toward the correct targets, demonstrating the model successfully learned the multi-modal grounding task. See `predictions/` folder for examples.

---

## Sample Predictions

The model correctly identifies and navigates to different targets based on text commands:

| Command | Prediction |
|---------|------------|
| "Go to the Green Square" | ![](predictions/prediction_0000.png) |
| "Go to the Red Circle" | ![](predictions/prediction_0003.png) |
| "Go to the Blue Triangle" | ![](predictions/prediction_0007.png) |

## Future Improvements

1. **Data Augmentation:** Random rotations, flips, color jitter
2. **Larger Model:** ViT-style patch embeddings instead of CNN
3. **Beam Search Decoding:** For smoother path generation
4. **Curriculum Learning:** Start with nearby targets, gradually increase difficulty
