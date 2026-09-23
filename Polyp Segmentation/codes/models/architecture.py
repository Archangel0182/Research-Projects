
import tf_keras as keras
from tf_keras import layers

from .paper_blocks import encoder_block, residual_block


def build_model(input_shape=(256, 256, 3), weights_path=None):
    if len(input_shape) != 3 or input_shape[2] != 3:
        raise ValueError("Expected a three-channel input shape.")
    if any(size is None or size < 32 or size % 16 for size in input_shape[:2]):
        raise ValueError("Spatial dimensions must be multiples of 16 and at least 32.")
    inputs = layers.Input(input_shape)
    x = inputs
    features = []
    for index, filters in enumerate((64, 128, 256, 512, 1024)):
        x = residual_block(encoder_block(x, filters), filters)
        features.append(x)
        if index < 4:
            x = layers.MaxPooling2D(2)(x)
    for skip, filters in zip(reversed(features[:-1]), (512, 256, 128, 64)):
        x = layers.UpSampling2D(2)(x)
        x = layers.Conv2D(filters, 1)(x)
        x = layers.Activation("relu")(x)
        x = layers.Add()([x, skip])
        for _ in range(2):
            x = layers.Conv2D(filters, 3, padding="same")(x)
            x = layers.Activation("relu")(x)
    outputs = layers.Conv2D(1, 1, activation="sigmoid")(x)
    model = keras.Model(inputs, outputs, name="PolypSegNet")
    if weights_path is not None:
        model.load_weights(weights_path)
    return model


def build_ensemble(backbone_weights=None, segmentation_weights=None, classification_weights=None):
    """Average a segmentation mask and a MobileNetV2 image-level score.

    Pass backbone_weights="imagenet" for pretrained initialization as described
    in the paper. The default None permits offline construction and tests.
    All backbone layers remain trainable. Training config selects ImageNet.
    """
    segmentation = build_model(weights_path=segmentation_weights)
    inputs = layers.Input((256, 256, 3))
    backbone = keras.applications.MobileNetV2(
        input_tensor=inputs, include_top=False, weights=backbone_weights, alpha=1.0
    )
    x = layers.GlobalAveragePooling2D()(backbone.output)
    x = layers.Dense(1024, activation="relu")(x)
    score = layers.Dense(1, activation="sigmoid")(x)
    classifier = keras.Model(inputs, score, name="MobileNetV2_branch")
    if classification_weights is not None:
        classifier.load_weights(classification_weights)
    inputs = layers.Input((256, 256, 3))
    outputs = layers.Average()([segmentation(inputs), classifier(inputs)])
    return keras.Model(inputs, outputs, name="PolypSegNet_ensemble")
