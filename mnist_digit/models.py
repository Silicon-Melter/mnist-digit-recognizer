"""The three member architectures and the averaging ensemble.

The layer graphs match the members inside ``mnist_ensemble.keras`` exactly (same
layers, order and parameter counts), so trained weights move between them with
``set_weights``; tests/test_models.py checks this against the shipped file.

    branch  2,571,754 params  Inception-like: parallel 3x3 / 5x5 / 1x1 convs, concatenated
    resnet    679,882 params  pre-activation ResNet (He et al., 2016), 5 blocks, GAP head
    vgg       346,442 params  VGG-style 3x3 stacks; strided 5x5 convs instead of pooling

Every downsampling step is a learned strided convolution rather than max-pooling.
"""

from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import layers

from . import NUM_CLASSES

INPUT_SHAPE = (28, 28, 1)


# ----------------------------------------------------------------------------- branch


def _branch_block(x, filters):
    """Three parallel convolutions (3x3, 5x5, 1x1), each ReLU + BN, then concatenated."""
    convs = [layers.Conv2D(filters, k, padding="same", activation="relu")(x) for k in (3, 5, 1)]
    return layers.Concatenate()([layers.BatchNormalization()(c) for c in convs])


def _down(x, filters, dropout=0.4):
    """Learned 2x downsampling: 5x5 stride-2 conv, BN, dropout."""
    x = layers.Conv2D(filters, 5, strides=2, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    return layers.Dropout(dropout)(x)


def build_branch(name: str = "branch") -> tf.keras.Model:
    inp = layers.Input(INPUT_SHAPE)
    x = inp
    for f in (32, 64, 128):  # 28 -> 14 -> 7 -> 4
        x = _branch_block(x, f)
        x = _down(x, f)
    x = layers.Conv2D(256, 4, activation="relu")(x)  # 4x4 -> 1x1
    x = layers.BatchNormalization()(x)
    x = layers.Flatten()(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(NUM_CLASSES, activation="softmax")(x)
    return tf.keras.Model(inp, out, name=name)


# ----------------------------------------------------------------------------- vgg


def _conv_bn(x, filters, kernel=3):
    x = layers.Conv2D(filters, kernel, padding="same", activation="relu")(x)
    return layers.BatchNormalization()(x)


def build_vgg(name: str = "vgg") -> tf.keras.Model:
    inp = layers.Input(INPUT_SHAPE)
    x = inp
    for f in (32, 64):  # 28 -> 14 -> 7
        x = _conv_bn(x, f)
        x = _conv_bn(x, f)
        x = _down(x, f)
    x = layers.Conv2D(128, 4, activation="relu")(x)  # 7x7 -> 4x4
    x = layers.BatchNormalization()(x)
    x = layers.Flatten()(x)
    x = layers.Dropout(0.4)(x)
    out = layers.Dense(NUM_CLASSES, activation="softmax")(x)
    return tf.keras.Model(inp, out, name=name)


# ----------------------------------------------------------------------------- resnet


def _bn_relu(x):
    return layers.Activation("relu")(layers.BatchNormalization()(x))


def _preact_block(x, filters, stride=1):
    """BN-ReLU-conv-BN-ReLU-conv; identity shortcut, or 1x1 strided conv when the shape changes."""
    a = _bn_relu(x)
    shortcut = x
    if stride != 1:
        shortcut = layers.Conv2D(filters, 1, strides=stride)(a)
    r = layers.Conv2D(filters, 3, strides=stride, padding="same")(a)
    r = layers.Conv2D(filters, 3, padding="same")(_bn_relu(r))
    return layers.Add()([shortcut, r])


def build_resnet(name: str = "resnet") -> tf.keras.Model:
    inp = layers.Input(INPUT_SHAPE)
    x = layers.Conv2D(32, 3, padding="same")(inp)
    x = _preact_block(x, 32)
    x = _preact_block(x, 64, stride=2)  # 28 -> 14
    x = _preact_block(x, 64)
    x = _preact_block(x, 128, stride=2)  # 14 -> 7
    x = _preact_block(x, 128)
    x = _bn_relu(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(NUM_CLASSES, activation="softmax")(x)
    return tf.keras.Model(inp, out, name=name)


# ----------------------------------------------------------------------------- registry

BUILDERS = {"branch": build_branch, "vgg": build_vgg, "resnet": build_resnet}


def build(arch: str, name: str | None = None) -> tf.keras.Model:
    if arch not in BUILDERS:
        raise ValueError(f"unknown arch {arch!r}; choose from {sorted(BUILDERS)}")
    return BUILDERS[arch](name or arch)


def arch_of(model_name: str) -> str:
    """'vgg_s12' -> 'vgg'."""
    return model_name.split("_")[0]


def build_ensemble(members: list[tf.keras.Model], name: str = "mnist_ensemble") -> tf.keras.Model:
    """Average the softmax outputs of the members (the app expects these layer names)."""
    inp = layers.Input(INPUT_SHAPE, name="digit")
    outs = [m(inp) for m in members]
    out = layers.Average(name="mean_probs")(outs) if len(outs) > 1 else outs[0]
    return tf.keras.Model(inp, out, name=name)
