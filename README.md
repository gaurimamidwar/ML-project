# Multilabel Image Classification — Aimonk Assignment

A clean, modular PyTorch solution for multilabel image classification
using a fine-tuned ResNet-50 backbone.

---

## Project Structure

```
ML project/
├── images/              # Input images
├── labels.txt           # Annotation file
├── config.py            # All hyperparameters and paths
├── dataset.py           # Dataset, transforms, NA masking, imbalance helpers
├── model.py             # ResNet-50 model definition
├── train.py             # Training loop + loss curve
├── inference.py         # Inference/prediction script
├── requirements.txt     # Python dependencies
└── README.md            # This file
```

---

## Setup

```bash
pip install -r requirements.txt
```

> **GPU (recommended):** Make sure you have CUDA installed and a compatible `torch` version.
> CPU training will work but will be significantly slower.

---

## Training

```bash
python train.py
```

**Outputs produced:**
- `model_weights.pth` — best checkpoint (lowest validation loss)
- `loss_curve.png` — per-iteration training loss plot

You can adjust all hyperparameters (learning rate, epochs, batch size, etc.)
in `config.py` without touching any other file.

---

## Inference

```bash
python inference.py --image images/image_0.jpg
```

Optional arguments:

| Flag | Default | Description |
|---|---|---|
| `--image` | *(required)* | Path to input image |
| `--weights` | `model_weights.pth` | Path to saved model weights |
| `--threshold` | `0.5` | Probability threshold for positive prediction |

**Example output:**
```
==================================================
Image     : images/image_0.jpg
Threshold : 0.5
--------------------------------------------------
Attribute Scores:
  Attr1     0.9132   ✓ PRESENT
  Attr2     0.1023     absent
  Attr3     0.0421     absent
  Attr4     0.7865   ✓ PRESENT
--------------------------------------------------
Attributes PRESENT: ['Attr1', 'Attr4']
==================================================
```

---

## Key Design Decisions

### 1. Model — ResNet-50 Fine-tuning
- `torchvision.models.resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)` loads ImageNet pretrained weights.
- The final FC layer is replaced with `Linear(2048, 4)` for our 4 attributes.
- All layers are trainable (full fine-tuning). To freeze early layers for faster training, uncomment the block in `model.py`.

### 2. Handling NA Values — Masked Loss
- NA labels are stored internally as `-1.0` (a sentinel value that cannot be a valid label).
- A boolean mask `(label != -1)` is computed per batch.
- The `BCEWithLogitsLoss` is computed with `reduction='none'`, then **NA positions are zeroed out** before averaging. This ensures NA entries contribute neither to the loss value nor to the gradient update.
- The image is still used for training on its non-NA attributes — no data is wasted.

### 3. Class Imbalance — Two-pronged Approach
**a) Positive class weighting:**
- `pos_weight[i] = N_negative[i] / N_positive[i]` computed from the training split.
- Passed to `BCEWithLogitsLoss(pos_weight=...)`, so false negatives on minority classes are penalised more.

**b) Weighted sampling:**
- Each training image is assigned a sampling weight based on its rarest positive attribute.
- `WeightedRandomSampler` draws these images more frequently, exposing the model to positive examples more often per epoch.

### 4. Data Augmentation (Training)
- Random resized crop (scale 0.7–1.0)
- Random horizontal flip
- Random rotation (±15°)
- Color jitter (brightness, contrast, saturation, hue)
- ImageNet normalisation

---

## Ideas for Further Improvement

The following techniques were NOT implemented due to time constraints but would likely
improve performance:

| Technique | Reason / Expected Benefit |
|---|---|
| **Focal Loss** | Better handling of extreme class imbalance by down-weighting easy negatives |
| **Label Smoothing** | Reduces overconfidence, acts as regularisation |
| **Test-Time Augmentation (TTA)** | Average predictions over multiple augmented views at inference |
| **Stratified K-Fold CV** | More robust evaluation, especially with small and imbalanced datasets |
| **EfficientNet / ViT backbone** | Higher accuracy than ResNet-50 for the same compute |
| **Mixup / CutMix** | Data augmentation at the feature level, often boosts multilabel performance |
| **Partial Label Learning** | More principled handling of NA beyond masking (e.g., EM-based approaches) |
| **LR Warmup + Cosine Annealing** | Better convergence than StepLR for fine-tuning transformers |
| **Threshold tuning per attribute** | Instead of a global 0.5, find optimal threshold per attribute on a held-out set |
| **Multi-scale / multi-crop inference** | Ensemble predictions at multiple image scales |
