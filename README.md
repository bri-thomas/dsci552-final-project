# DSCI 552 — Final Project

This repository contains my final project for DSCI 552: a transfer-learning image classifier that distinguishes seven scene types (buildings, desert, forest, glacier, mountain, sea, and street). Four networks pre-trained on ImageNet are used as frozen feature extractors, and only the final fully connected layers are trained.

## Contents

1. **Data Exploration and Pre-processing (b):** Load the images from `seg_train` and `seg_test`, hold out a stratified 20% of each training class as a validation set, one-hot encode the labels, check image sizes, and resize all images to 224 × 224.
2. **Transfer Learning (c)i:** Use ResNet50, ResNet101, EfficientNetB0, and VGG16 with all layers frozen, taking the output of each network's original penultimate layer as the image features.
3. **Image Augmentation (c)ii:** Randomly crop, zoom, rotate, flip, adjust contrast, and translate training images for empirical regularization.
4. **Network Training (c)iii–iv:** Train a Dense + L2 → Batch Normalization → ReLU → Dropout (20%) → Softmax head with the ADAM optimizer and categorical cross-entropy loss (batch size 5). Use early stopping on the validation set, keep the weights with the lowest validation error, and plot training and validation errors vs. epochs.
5. **Evaluation (c)v:** Report training, validation, and test precision, recall, F1 score, and AUC (macro-averaged, one-vs-rest), and compare the four models.

## Results

### Test-set evaluation (macro averages)

| Model | Precision | Recall | F1 Score | AUC |
| --- | ---: | ---: | ---: | ---: |
| ResNet50 | | | | |
| ResNet101 | | | | |
| EfficientNetB0 | | | | |
| VGG16 | | | | |

Training and validation scores for every model are saved in `outputs/summary_metrics.csv`.

## Repository Structure

```text
Final Project/
├── Final_Project.ipynb
├── README.md
├── .gitignore
├── src/
│   ├── config.py        # all settings (paths, image size, hyper-parameters)
│   ├── data.py          # loading, stratified split, resizing, one-hot labels
│   ├── augment.py       # crop, zoom, rotate, flip, contrast, translate
│   ├── models.py        # frozen backbones + trainable classification head
│   ├── train.py         # early stopping and training/validation plots
│   ├── evaluate.py      # precision, recall, F1, AUC, confusion matrices
│   └── requirements.txt
├── seg_train/           # not tracked in git (see Dataset)
├── seg_test/            # not tracked in git (see Dataset)
└── outputs/             # created when the notebook runs
```

## Requirements

- Python 3.11 or 3.12
- Jupyter Notebook or PyCharm with notebook support
- TensorFlow (Keras), scikit-learn, pandas, NumPy, Matplotlib, and Pillow

Install the Python packages with:

```bash
pip install -r src/requirements.txt
```

## How to Run

1. Place the `seg_train` and `seg_test` folders in the main `Final Project` folder, each containing the seven class folders.
2. Open `Final_Project.ipynb` in Jupyter Notebook or PyCharm, with the working directory set to the `Final Project` folder.
3. Optionally set `QUICK = True` in the Run Settings cell for a short test run (2 epochs on 20 images per class), then set it back to `False`.
4. Run the notebook cells from top to bottom.

Each model trains in its own cell, so the models can be trained one at a time. The best weights for each model are saved to `outputs/<model>/best.weights.h5`, and section (c)v reloads them if the kernel restarts. Training all four models can take several hours on a CPU.

## Notes

- Keras does not provide a ResNet100, so **ResNet101** is used instead.
- VGG16 features come from its original penultimate layer, `fc2` (4,096 features).
- If a data folder contains an extra wrapper folder (for example `seg_train/seg_train/`), `data.py` detects it and reads the class folders inside.

## Dataset

The dataset contains scene images in seven classes: buildings, desert, forest, glacier, mountain, sea, and street. Images are provided in separate `seg_train` and `seg_test` folders, with one subfolder per class. The image folders are not included in this repository because of their size.
