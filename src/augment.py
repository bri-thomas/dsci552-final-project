import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

import config


class RandomCropResize(layers.Layer):
    """Crop a random window (80-100 % of each side) out of every image in
    the batch, then resize it back to 224x224."""

    def __init__(self, min_fraction=config.CROP_MIN_FRACTION, seed=config.SEED, **kw):
        super().__init__(**kw)
        self.min_fraction = min_fraction
        self.seed = seed

    def call(self, images, training=True):
        if not training:
            return images
        batch = tf.shape(images)[0]
        frac = tf.random.uniform([batch, 2], self.min_fraction, 1.0)   # height, width kept
        top_left = tf.random.uniform([batch, 2]) * (1.0 - frac)       # where the box starts
        boxes = tf.concat([top_left, top_left + frac], axis=1)        # [y1, x1, y2, x2]
        return tf.image.crop_and_resize(
            images, boxes, box_indices=tf.range(batch), crop_size=config.IMG_SIZE)


def build_augmenter():
    """This function applies all six augmentations"""
    s = config.SEED
    aug = keras.Sequential([
        RandomCropResize(seed=s),                                       # crop
        layers.RandomZoom(config.ZOOM_FACTOR, seed=s),                  # zoom
        layers.RandomRotation(config.ROTATION_FACTOR, seed=s),          # rotate
        layers.RandomFlip("horizontal", seed=s),                        # flip
        layers.RandomContrast(config.CONTRAST_FACTOR, seed=s),          # contrast
        layers.RandomTranslation(config.TRANSLATE_FACTOR,
                                 config.TRANSLATE_FACTOR, seed=s),      # translate
    ], name="augmentation")

    def augment(images):
        return tf.clip_by_value(aug(images, training=True), 0.0, 255.0)

    return augment
