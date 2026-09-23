"""Load a checkpoint and export binary polyp masks."""

import argparse
from pathlib import Path


def load_checkpoint(path):
    """Load an inference model with the registered overlap functions."""
    import tf_keras as keras

    from .metrics import dice_coef, dice_jaccard_loss, iou, jaccard_coef
    return keras.models.load_model(
        str(path),
        compile=False,
        custom_objects={"dice_coef": dice_coef, "jaccard_coef": jaccard_coef,
                        "dice_jaccard_loss": dice_jaccard_loss, "iou": iou},
    )


def predict_image(model, image_path, threshold=0.5):
    """Return a uint8 256 x 256 mask and its unthresholded probability map."""
    import numpy as np

    from .data import read_image

    if not 0 < threshold < 1:
        raise ValueError("threshold must be between 0 and 1.")
    image = read_image(image_path)
    probabilities = np.asarray(model(image[None, ...], training=False))[0, ..., 0]
    return ((probabilities > threshold) * 255).astype(np.uint8), probabilities


def export_predictions(model_path, input_path, output_dir, threshold=0.5):
    """Process one image or the supported image files in a directory."""
    import cv2

    from .data import IMAGE_SUFFIXES

    input_path = Path(input_path)
    if input_path.is_dir():
        images = sorted(p for p in input_path.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    elif input_path.is_file() and input_path.suffix.lower() in IMAGE_SUFFIXES:
        images = [input_path]
    else:
        raise ValueError(f"Expected an image or image directory: {input_path}")
    if not images:
        raise ValueError(f"No supported images found: {input_path}")
    model = load_checkpoint(model_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    for image in images:
        mask, _ = predict_image(model, image, threshold)
        # Include the source extension to avoid collisions such as a.jpg/a.png.
        target = output_dir / f"{image.name}.mask.png"
        if not cv2.imwrite(str(target), mask):
            raise OSError(f"Could not write mask: {target}")
    return output_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Saved .keras or compatible .h5 model")
    parser.add_argument("--input", required=True, help="Image file or image directory")
    parser.add_argument("--output", required=True, help="New output directory")
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()
    output = export_predictions(args.model, args.input, args.output, args.threshold)
    print(f"Masks saved to {output.resolve()}")


if __name__ == "__main__":
    main()
