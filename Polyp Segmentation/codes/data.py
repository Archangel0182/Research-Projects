"""Image-mask pairing, deterministic splits, and notebook-compatible preprocessing.

Image-only augmentation is deliberately retained for source fidelity.
"""

from dataclasses import dataclass
from pathlib import Path

import cv2
import imgaug.augmenters as iaa
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tf_keras.preprocessing.image import ImageDataGenerator

IMAGE_SIZE = (256, 256)
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


@dataclass(frozen=True)
class ImageMaskPair:
    image: Path
    mask: Path


@dataclass(frozen=True)
class DatasetSplits:
    train: tuple[ImageMaskPair, ...]
    validation: tuple[ImageMaskPair, ...]
    test: tuple[ImageMaskPair, ...]


def _index_images(directory):
    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(f"Missing dataset directory: {directory}")
    files = sorted(p for p in directory.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    indexed = {}
    for path in files:
        if path.stem in indexed:
            raise ValueError(f"Duplicate image identifier: {path.stem} in {directory}")
        indexed[path.stem] = path
    return indexed


def discover_pairs(dataset_dir):
    """Pair by filename stem and fail early on missing or extra masks."""
    root = Path(dataset_dir)
    images = _index_images(root / "images")
    masks = _index_images(root / "masks")
    if not images:
        raise ValueError(f"No images found in {root / 'images'}")
    if images.keys() != masks.keys():
        raise ValueError(
            f"Unpaired files. Missing masks: {sorted(images.keys() - masks.keys())[:5]}; "
            f"missing images: {sorted(masks.keys() - images.keys())[:5]}"
        )
    return tuple(ImageMaskPair(path, masks[path.stem]) for path in sorted(images.values()))


def split_pairs(pairs, split_fraction=0.1, seed=42):
    """Match the notebook's two consecutive seeded train_test_split calls."""
    holdout_size = int(len(pairs) * split_fraction)
    if holdout_size < 1 or len(pairs) - 2 * holdout_size < 1:
        raise ValueError("Dataset is too small for the requested train/validation/test split.")
    train, validation = train_test_split(pairs, test_size=holdout_size, random_state=seed)
    train, test = train_test_split(train, test_size=holdout_size, random_state=seed)
    return DatasetSplits(tuple(train), tuple(validation), tuple(test))


def _read(path, flag):
    result = cv2.imread(str(path), flag)
    if result is None:
        raise ValueError(f"Could not decode image: {path}")
    return cv2.resize(result, IMAGE_SIZE, interpolation=cv2.INTER_LINEAR)


def read_image(path):
    """Return normalized BGR pixels, retaining the notebook's channel order."""
    return _read(path, cv2.IMREAD_COLOR) / 255.0


def read_mask(path):
    """Retain linear resizing and fractional boundary labels from the notebook."""
    return np.expand_dims(_read(path, cv2.IMREAD_GRAYSCALE) / 255.0, axis=-1)


def make_augmenters():
    """Construct the two augmentation stages used by the original notebook."""
    geometric = ImageDataGenerator(
        rotation_range=10,
        width_shift_range=0.1,
        height_shift_range=0.1,
        shear_range=5,
        zoom_range=0.1,
        horizontal_flip=True,
        vertical_flip=True,
        fill_mode="constant",
        cval=0,
    )
    additional = iaa.Sequential(
        [
            iaa.LinearContrast(alpha=(0.75, 1.25)),
            iaa.Multiply(mul=(0.8, 1.2)),
            iaa.ChannelShuffle(p=0.5),
            iaa.ElasticTransformation(alpha=(0.5, 3.5), sigma=0.25),
        ],
        random_order=True,
    )
    return geometric, additional


def make_dataset(pairs, batch_size=2, augment=False, cache=True, repeat=False):
    """Build a dataset with fixed shapes; validation augmentation is caller-controlled.

    Augmentation transforms images only, exactly as in the source. Caching
    freezes those transforms after the first traversal. Evaluation is finite
    and unaugmented by default.
    """
    if not pairs:
        raise ValueError("Cannot construct a dataset from an empty split.")
    geometric, additional = make_augmenters() if augment else (None, None)

    def parse_numpy(image_path, mask_path):
        image_path = image_path.decode("utf-8")
        mask_path = mask_path.decode("utf-8")
        if augment:
            image = _read(image_path, cv2.IMREAD_COLOR)
            image = geometric.random_transform(image)
            image = additional.augment_image(image) / 255.0
        else:
            image = read_image(image_path)
        return image.astype(np.float64), read_mask(mask_path).astype(np.float64)

    def parse_tensor(image_path, mask_path):
        image, mask = tf.numpy_function(
            parse_numpy, [image_path, mask_path], [tf.float64, tf.float64]
        )
        image.set_shape((256, 256, 3))
        mask.set_shape((256, 256, 1))
        return image, mask

    dataset = tf.data.Dataset.from_tensor_slices(
        ([str(pair.image) for pair in pairs], [str(pair.mask) for pair in pairs])
    ).map(parse_tensor)
    if cache:
        dataset = dataset.cache()
    dataset = dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return dataset.repeat() if repeat else dataset
