
from tf_keras import layers


def squeeze_excitation(x):
    """Standard channel SE with a reduction ratio of 16."""
    channels = x.shape[-1]
    weights = layers.GlobalAveragePooling2D()(x)
    weights = layers.Dense(channels // 16, activation="relu")(weights)
    weights = layers.Dense(channels, activation="sigmoid")(weights)
    weights = layers.Reshape((1, 1, channels))(weights)
    return layers.Multiply()([x, weights])


def encoder_block(x, filters):
    """Two convolution/BatchNorm/ReLU stages followed by channel attention."""
    for _ in range(2):
        x = layers.Conv2D(filters, 3, padding="same")(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
    return squeeze_excitation(x)


def residual_block(x, filters):
    """Two convolution/GroupNorm/ReLU/dropout stages with an additive shortcut."""
    shortcut = x
    for _ in range(2):
        x = layers.Conv2D(filters, 3, padding="same")(x)
        x = layers.GroupNormalization(groups=32)(x)
        x = layers.Activation("relu")(x)
        x = layers.Dropout(0.2)(x)
    return layers.Add()([shortcut, x])
