"""
data.py - finding the images, splitting them, and turning them into TensorFlow datasets.
"""
from collections import Counter
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split

import config

def list_images(root, max_per_class=None):
    """Class names are sorted alphabetically"""
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"Folder not found: {root}")

    class_names = sorted(p.name for p in root.iterdir()
                         if p.is_dir() and not p.name.startswith("."))
    paths, labels = [], []
    for idx, name in enumerate(class_names):
        files = sorted(f for f in (root / name).iterdir()
                       if f.suffix.lower() in config.IMAGE_EXTENSIONS)
        if max_per_class:                       # only for quick test runs
            files = files[:max_per_class]
        paths += [str(f) for f in files]
        labels += [idx] * len(files)
    return np.array(paths), np.array(labels), class_names


def load_splits(max_per_class=None):
    """Load seg_train and seg_test, then split 20% for validation
    set out of seg_train (20 % of EACH class, chosen at random)."""
    train_paths, train_labels, class_names = list_images(config.TRAIN_DIR, max_per_class)
    test_paths, test_labels, test_classes = list_images(config.TEST_DIR, max_per_class)

    if class_names != test_classes:
        raise ValueError(f"Train classes {class_names} != test classes {test_classes}")

    # stratify=labels keeps the class proportions identical in both parts
    tr_p, va_p, tr_y, va_y = train_test_split(
        train_paths, train_labels,
        test_size=config.VALIDATION_FRACTION,
        stratify=train_labels,
        random_state=config.SEED,
    )
    return {
        "class_names": class_names,
        "train": (tr_p, tr_y),
        "val": (va_p, va_y),
        "test": (test_paths, test_labels),
    }


def print_split_summary(splits):
    """Print number of images of each class in each split."""
    names = splits["class_names"]
    print(f"\n{'class':<12}{'train':>8}{'val':>8}{'test':>8}")
    counts = {k: Counter(splits[k][1]) for k in ("train", "val", "test")}
    for i, n in enumerate(names):
        print(f"{n:<12}{counts['train'][i]:>8}{counts['val'][i]:>8}{counts['test'][i]:>8}")
    print(f"{'TOTAL':<12}{len(splits['train'][0]):>8}"
          f"{len(splits['val'][0]):>8}{len(splits['test'][0]):>8}\n")


# Read + resize one image
def load_image(path):
    raw = tf.io.read_file(path)
    # channels=3 converts any grayscale image to RGB
    img = tf.io.decode_image(raw, channels=3, expand_animations=False)
    img.set_shape([None, None, 3])
    if config.RESIZE_METHOD == "pad":
        img = tf.image.resize_with_pad(img, *config.IMG_SIZE)   # zero-pad
    else:
        img = tf.image.resize(img, config.IMG_SIZE)             # stretch
    return tf.cast(img, tf.float32)


# Build a data pipeline
def make_dataset(paths, labels, num_classes, preprocess_fn,
                 augmenter=None, shuffle=False, batch_size=config.BATCH_SIZE):
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if shuffle:
        ds = ds.shuffle(len(paths), seed=config.SEED, reshuffle_each_iteration=True)

    def _load(path, label):
        return load_image(path), tf.one_hot(label, num_classes)   # one-hot encoding

    ds = ds.map(_load, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size)

    if augmenter is not None:
        ds = ds.map(lambda x, y: (augmenter(x), y), num_parallel_calls=tf.data.AUTOTUNE)

    ds = ds.map(lambda x, y: (preprocess_fn(x), y), num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)
