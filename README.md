# Road sign classification

> Archived (2024).

Traffic sign classifier on [GTSRB](https://www.kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign)
(43 classes, images resized to 64×64). Four architectures compared on the same split, the two best tuned with
Optuna, then tested on degraded images to see what survives outside clean data.

## Architectures

| Model | Design |
|---|---|
| Simple CNN | two convolution + pooling stages, one dense layer |
| Regularized CNN | three convolution stages (32, 64, 128 filters) with batch normalization, dropout before and between the dense layers, He initialization |
| Transfer learning | pre-trained ResNet50 backbone, new dense head with dropout |
| ResNet-inspired | 7×7 stem convolution, then residual blocks and global average pooling |

The ResNet-inspired model is built from residual blocks: two 3×3 convolutions, and a shortcut that adds the
block's input straight to its output (through a 1×1 convolution when the number of channels changes).

```
input ──► conv 3×3 ─► BN ─► ReLU ─► conv 3×3 ─► BN ──► (+) ─► ReLU ──► output
  │                                                     ▲
  └──────────── shortcut (1×1 conv if needed) ──────────┘
```

The shortcut gives gradients a direct path back through the network, so stacking blocks does not stall training.
Global average pooling replaces the usual dense stack and keeps the parameter count low. The tuned version uses
four residual blocks of 128 filters.

## Results

Held-out test set (70 / 15 / 15 split).

| Model | Accuracy | F1 | ROC-AUC |
|---|---|---|---|
| Simple CNN | 94.0 % | 93.9 % | 0.9988 |
| **Regularized CNN** (dropout, batch norm) | **98.6 %** | **98.6 %** | **0.9999** |
| Transfer learning | 84.2 % | 84.2 % | 0.9941 |
| ResNet-inspired | 94.7 % | 94.6 % | 0.9996 |

After Optuna tuning: ResNet-inspired **99.4 %**, regularized CNN **98.2 %**
(best parameters in [`src/output/params`](road-sign-classification/src/output/params)).

### Robustness under degraded conditions

Test images perturbed with Gaussian noise (σ = 25), random occlusion (up to 32×32 px, half the image), colour shift
(±15 per channel) and motion blur (kernel 10).

| Model | Before retraining | After retraining on perturbed data |
|---|---|---|
| ResNet-inspired | 94.4 % | **99.5 %** |
| Regularized CNN | 92.2 % | **98.7 %** |

## Takeaways

- Before tuning, a small well-regularized CNN beat both a deeper residual network and transfer learning:
  training quality mattered more than model size.
- Once tuned and retrained on perturbed data, the ResNet-inspired model holds up best; the regularized CNN stays
  within about a point with a much simpler architecture.
- Remaining errors are telling: the regularized CNN mixes up speed limits (20 to 80), the ResNet-inspired model
  confuses a few triangular warning signs (road narrows, children crossing).
- Layer activations and Grad-CAM were used to check what each model actually looks at.

### What the model looks at

![Grad-CAM on test images, ResNet-inspired model](docs/gradcam.png)

Top: test images, all correctly classified. Bottom: Grad-CAM on the last convolution layer of the ResNet-inspired
model; blue marks the areas that weigh most in the prediction. On speed limits, the model reads the digits, not
the red ring shared by every limit sign.

## Contents

- [`notebook_1`](road-sign-classification/src/ipynb/notebook_1_road-sign-classification-models.ipynb): data, the four
  architectures, tuning, interpretation
- [`notebook_2`](road-sign-classification/src/ipynb/notebook_2_adverse-conditions-tests.ipynb): degraded-conditions tests
- [`src/output`](road-sign-classification/src/output): trained models and best hyperparameters

Stack: TensorFlow / Keras, Optuna, OpenCV, Albumentations, scikit-learn.
