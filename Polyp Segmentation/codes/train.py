"""Train the ensemble and write a self-contained run directory."""

import argparse
import json
import logging
import math
from pathlib import Path

from .config import ExperimentConfig

LOGGER = logging.getLogger(__name__)


def train(config):
    """Train from a configuration; never overwrite an existing run directory."""
    import numpy as np
    import tensorflow as tf
    import tf_keras as keras

    from .data import discover_pairs, make_dataset, split_pairs
    from .metrics import dice_jaccard_loss, training_metrics
    from .models import build_ensemble

    np.random.seed(config.seed)
    tf.random.set_seed(config.seed)
    splits = split_pairs(discover_pairs(config.dataset_dir), config.split_fraction, config.seed)
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    config.save(output_dir / "config.json")
    split_manifest = {
        name: [
            {"image": str(pair.image.resolve()), "mask": str(pair.mask.resolve())}
            for pair in getattr(splits, name)
        ]
        for name in ("train", "validation", "test")
    }
    (output_dir / "splits.json").write_text(
        json.dumps(split_manifest, indent=2) + "\n", encoding="utf-8"
    )
    LOGGER.info(
        "Split sizes: train=%d, validation=%d, test=%d",
        len(splits.train),
        len(splits.validation),
        len(splits.test),
    )
    if config.augment_training or config.augment_validation:
        LOGGER.warning(
            "Notebook-compatible augmentation transforms images without their masks. "
            "See docs; this is retained for historical fidelity."
        )
    training = make_dataset(
        splits.train, config.batch_size, config.augment_training, config.cache_dataset, repeat=True
    )
    validation = make_dataset(
        splits.validation,
        config.batch_size,
        config.augment_validation,
        config.cache_dataset,
        repeat=True,
    )
    model = build_ensemble(backbone_weights=config.backbone_weights)
    model.compile(
        optimizer=keras.optimizers.SGD(
            learning_rate=config.learning_rate, momentum=config.momentum
        ),
        loss=dice_jaccard_loss,
        metrics=training_metrics(),
    )
    with (output_dir / "model_summary.txt").open("w", encoding="utf-8") as stream:
        model.summary(print_fn=lambda line: stream.write(line + "\n"))
    callbacks = [
        keras.callbacks.ModelCheckpoint(str(output_dir / "last.keras")),
        keras.callbacks.ModelCheckpoint(
            str(output_dir / "best.keras"), monitor="val_loss", save_best_only=True
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=config.lr_factor, patience=config.lr_patience
        ),
        keras.callbacks.CSVLogger(str(output_dir / "history.csv")),
        keras.callbacks.TensorBoard(log_dir=str(output_dir / "tensorboard")),
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=config.early_stopping_patience, restore_best_weights=True
        ),
    ]
    history = model.fit(
        training,
        validation_data=validation,
        epochs=config.epochs,
        steps_per_epoch=config.steps_per_epoch or math.ceil(len(splits.train) / config.batch_size),
        validation_steps=math.ceil(len(splits.validation) / config.batch_size),
        callbacks=callbacks,
    )
    (output_dir / "history.json").write_text(
        json.dumps(
            {key: [float(value) for value in values] for key, values in history.history.items()},
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    LOGGER.info("Run saved to %s; use best.keras for evaluation.", output_dir.resolve())
    return history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", help="Optional experiment JSON file")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    train(ExperimentConfig.load(args.config) if args.config else ExperimentConfig())


if __name__ == "__main__":
    main()
