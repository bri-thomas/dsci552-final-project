"""
models.py - the four transfer-learning models (part c-i, c-iii).
"""
from tensorflow import keras
from tensorflow.keras import layers, regularizers, applications

import config

BACKBONES = {
    "ResNet50": (applications.ResNet50, applications.resnet.preprocess_input),
    "ResNet101": (applications.ResNet101, applications.resnet.preprocess_input),
    "EfficientNetB0": (applications.EfficientNetB0, applications.efficientnet.preprocess_input),
    "VGG16": (applications.VGG16, applications.vgg16.preprocess_input),
}

def get_preprocess_fn(name): # To let build feature extractor know which one its building
    return BACKBONES[name][1]

def build_feature_extractor(name):
    """Load the pre-trained network and freeze it"""
    constructor, _ = BACKBONES[name]
    shape = config.IMG_SIZE + (3,)

    if name == "VGG16" and config.VGG16_USE_FC2:
        full = constructor(include_top=True, weights="imagenet", input_shape=shape)
        base = keras.Model(full.input, full.get_layer("fc2").output, name="VGG16_fc2")
    else:
        base = constructor(include_top=False, weights="imagenet",
                           input_shape=shape, pooling="avg")

    base.trainable = False          # freeze: these weights never change
    return base


def build_model(name, num_classes):
    """Frozen backbone + the trainable head"""
    base = build_feature_extractor(name)
    l2 = regularizers.l2(config.L2_STRENGTH)

    inputs = keras.Input(shape=config.IMG_SIZE + (3,), name="image")
    features = base(inputs, training=False)

    x = layers.Dense(config.DENSE_UNITS, kernel_regularizer=l2, name="fc")(features)
    x = layers.BatchNormalization(name="batch_norm")(x)
    x = layers.Activation("relu", name="relu")(x)
    x = layers.Dropout(config.DROPOUT_RATE, name="dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax",
                           kernel_regularizer=l2, name="softmax")(x)

    model = keras.Model(inputs, outputs, name=f"{name}_transfer")
    model.compile(
        optimizer=keras.optimizers.Adam(config.LEARNING_RATE),     # ADAM
        loss=keras.losses.CategoricalCrossentropy(),                # multinomial cross-entropy
        metrics=["accuracy"],
    )
    return model
