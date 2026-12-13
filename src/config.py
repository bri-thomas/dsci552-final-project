"""
This file was created by AI
config.py - every setting for the project lives here.
"""
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
# This file lives in "Final Project/src/config.py", so the project folder
# ("Final Project") is two levels up. seg_train and seg_test sit inside it.
PROJECT_DIR = Path(__file__).resolve().parent.parent
TRAIN_DIR = PROJECT_DIR / "seg_train"
TEST_DIR = PROJECT_DIR / "seg_test"
OUTPUT_DIR = PROJECT_DIR / "outputs"        # plots, metrics, saved weights

# Accept .jpg and .jpeg (the desert folder uses .jpeg) plus .png just in case.
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

# ---------------------------------------------------------------------------
# Pre-processing  (instructions part b)
# ---------------------------------------------------------------------------
# All four pre-trained networks were trained on ImageNet at 224 x 224, so every
# image is resized to that size. Set RESIZE_METHOD = "pad" to keep the aspect
# ratio and zero-pad instead of stretching.
IMG_SIZE = (224, 224)
RESIZE_METHOD = "resize"                     # "resize" or "pad"
VALIDATION_FRACTION = 0.20                   # 20 % of EACH class -> validation
SEED = 42

# ---------------------------------------------------------------------------
# Augmentation strengths  (instructions part c-ii)
# ---------------------------------------------------------------------------
CROP_MIN_FRACTION = 0.80     # random crop keeps 80-100 % of the side length
ZOOM_FACTOR = 0.20           # zoom in/out by up to 20 %
ROTATION_FACTOR = 0.05       # fraction of a full turn (0.05 * 360 = +/-18 deg)
TRANSLATE_FACTOR = 0.10      # shift up to 10 % of height/width
CONTRAST_FACTOR = 0.20       # contrast changed by up to +/-20 %

# ---------------------------------------------------------------------------
# Model head + training  (instructions part c-iii and c-iv)
# ---------------------------------------------------------------------------
# Keras has no "ResNet100"; ResNet101 is the closest available model.
MODEL_NAMES = ["ResNet50", "ResNet101", "EfficientNetB0", "VGG16"]

# VGG16's original penultimate layer is "fc2" (4096 features), which sits in
# the top block. True = use fc2 exactly as the instructions say (bigger weight
# download, ~530 MB). False = use the global-average-pooled conv features.
VGG16_USE_FC2 = True

DENSE_UNITS = 256            # size of the trainable ReLU layer
L2_STRENGTH = 1e-4           # L2 regularisation on the trainable layers
DROPOUT_RATE = 0.20          # 20 % dropout (required)
LEARNING_RATE = 1e-3         # Adam learning rate
BATCH_SIZE = 5               # suggested in the instructions
EPOCHS = 50                  # at least 20; 50-100 preferred
EARLY_STOPPING_PATIENCE = 10 # stop after this many epochs with no improvement
MONITOR = "val_loss"         # "validation error" used for early stopping
