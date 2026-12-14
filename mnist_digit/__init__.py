"""Training, ensembling and evaluation code for the MNIST digit recognizer.

Modules:
    preprocess  canvas -> MNIST-style input (used by the app; no TensorFlow)
    data        pooled 70k split, normalisation, augmentation, tf.data pipelines
    models      the three member architectures and the averaging ensemble
    train       train one member (CLI)
    ensemble    select members on validation and export the float16 ensemble (CLI)
    evaluate    accuracy, calibration, confusion matrix, error gallery (CLI)
"""

SEED = 42
NUM_CLASSES = 10
