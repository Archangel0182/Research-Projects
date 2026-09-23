"""Soft overlap metrics retained from the notebook.

The logged `iou` is batch-wide soft overlap, not thresholded per-image IoU.
"""

import tensorflow as tf
import tf_keras as keras
from tf_keras import backend as K


@keras.utils.register_keras_serializable(package="polypsegnet")
def dice_coef(y_true, y_pred, smooth=1):
    """Mean soft Dice across images; smoothing matches the notebook."""
    intersection = K.sum(y_true * y_pred, axis=[1, 2, 3])
    union = K.sum(y_true, axis=[1, 2, 3]) + K.sum(y_pred, axis=[1, 2, 3])
    dice = K.mean((2.0 * intersection + smooth) / (union + smooth), axis=0)
    return dice


@keras.utils.register_keras_serializable(package="polypsegnet")
def jaccard_coef(y_true, y_pred, smooth=1):
    """Mean soft Jaccard across images; smoothing matches the notebook."""
    intersection = K.sum(y_true * y_pred, axis=[1, 2, 3])
    union = K.sum(y_true, axis=[1, 2, 3]) + K.sum(y_pred, axis=[1, 2, 3]) - intersection
    jaccard = K.mean((intersection + smooth) / (union + smooth), axis=0)
    return jaccard


@keras.utils.register_keras_serializable(package="polypsegnet")
def dice_jaccard_loss(y_true, y_pred):
    """Hybrid loss with notebook parentheses; the paper equation has an ambiguous sign."""
    dice = dice_coef(y_true, y_pred)
    jaccard = jaccard_coef(y_true, y_pred)
    loss = 1 - (0.5 * dice + 0.5 * jaccard)
    return loss


@keras.utils.register_keras_serializable(package="polypsegnet")
def iou(y_true, y_pred):
    """Batch-wide soft IoU, implemented in TensorFlow for serialization."""
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    intersection = tf.reduce_sum(y_true * y_pred)
    union = tf.reduce_sum(y_true) + tf.reduce_sum(y_pred) - intersection
    return (intersection + 1e-15) / (union + 1e-15)


def training_metrics():
    """Return fresh stateful metrics for each compile operation."""
    return [
        "acc",
        keras.metrics.Recall(name="recall"),
        keras.metrics.Precision(name="precision"),
        iou,
    ]
