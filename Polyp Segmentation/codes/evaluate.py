"""Evaluate a checkpoint on the held-out test split and save fresh metrics."""

import argparse
import json
from pathlib import Path

from .config import ExperimentConfig


def evaluate(config, model_path, output_path):
    """Evaluate every test image once, without augmentation or repetition.

    Report notebook-style Keras metrics separately from thresholded, per-image
    Dice/IoU.
    """
    import numpy as np
    import tf_keras as keras

    from .data import discover_pairs, make_dataset, read_image, read_mask, split_pairs
    from .metrics import dice_jaccard_loss, training_metrics
    from .predict import load_checkpoint

    output_path = Path(output_path)
    if output_path.exists():
        raise FileExistsError(f"Refusing to replace existing metrics: {output_path}")
    pairs = split_pairs(discover_pairs(config.dataset_dir), config.split_fraction, config.seed).test
    model = load_checkpoint(model_path)
    model.compile(
        optimizer=keras.optimizers.SGD(config.learning_rate, momentum=config.momentum),
        loss=dice_jaccard_loss,
        metrics=training_metrics(),
    )
    dataset = make_dataset(pairs, config.batch_size, augment=False, cache=False, repeat=False)
    logged_metrics = model.evaluate(dataset, return_dict=True, verbose=1)
    records = []
    for pair in pairs:
        probabilities = np.asarray(model(read_image(pair.image)[None, ...], training=False))[0]
        predicted = probabilities > config.threshold
        truth = read_mask(pair.mask) > 0.5
        intersection = int(np.logical_and(truth, predicted).sum())
        union = int(np.logical_or(truth, predicted).sum())
        total = int(truth.sum() + predicted.sum())
        records.append(
            {
                "image": pair.image.name,
                "dice": 2.0 * intersection / total if total else 1.0,
                "iou": intersection / union if union else 1.0,
            }
        )
    result = {
        "checkpoint": str(Path(model_path).resolve()),
        "sample_count": len(records),
        "threshold": config.threshold,
        "preprocessing": "Unaugmented BGR, 256x256, linear mask resize; truth threshold=0.5",
        "empty_mask_policy": "Dice and IoU are 1 when both binary masks are empty",
        "keras_metrics": {key: float(value) for key, value in logged_metrics.items()},
        "binary_per_image_mean": {
            "dice": float(np.mean([record["dice"] for record in records])),
            "iou": float(np.mean([record["iou"] for record in records])),
        },
        "per_image": records,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", help="Optional experiment JSON file")
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True, help="New metrics JSON file")
    args = parser.parse_args()
    config = ExperimentConfig.load(args.config) if args.config else ExperimentConfig()
    result = evaluate(config, args.model, args.output)
    print(json.dumps(result["binary_per_image_mean"], indent=2))


if __name__ == "__main__":
    main()
