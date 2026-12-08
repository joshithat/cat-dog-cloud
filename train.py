"""Train and evaluate a binary CNN on the Kaggle Dogs vs Cats dataset."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import tensorflow as tf

SIZE = 64


def load_image(path):
    try:
        with Image.open(path) as image:
            rgb = ImageOps.exif_transpose(image).convert("RGB")
            return np.asarray(rgb.resize((SIZE, SIZE), Image.Resampling.BILINEAR))
    except OSError:
        print(f"Skipping unreadable image {path}", flush=True)
        return None


def load_split(directory, max_per_class, seed):
    rng = np.random.default_rng(seed)
    examples = []
    for label, name in enumerate(("cats", "dogs")):
        paths = sorted(directory.joinpath(name).glob("*.jpg"))
        if not paths:
            raise ValueError(f"No JPEGs found in {directory / name}")
        rng.shuffle(paths)
        examples.extend((path, label) for path in paths[:max_per_class])
    rng.shuffle(examples)
    with ThreadPoolExecutor(max_workers=8) as pool:
        images = pool.map(load_image, (path for path, _ in examples))
        valid = [(image, label) for image, (_, label) in zip(images, examples) if image is not None]
    return np.stack([image for image, _ in valid]), np.array([label for _, label in valid])


def build_model():
    layers = tf.keras.layers
    return tf.keras.Sequential([
        layers.Input(shape=(SIZE, SIZE, 3)),
        layers.Rescaling(1.0 / 255),
        layers.Conv2D(24, 3, strides=2, padding="same", activation="relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(48, 3, padding="same", activation="relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(64, 3, padding="same", activation="relu"),
        layers.MaxPooling2D(),
        layers.Flatten(),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.25),
        layers.Dense(1, activation="sigmoid"),
    ], name="cats_vs_dogs")


def batches(images, labels, training=False):
    dataset = tf.data.Dataset.from_tensor_slices((images, labels))
    if training:
        dataset = dataset.shuffle(len(labels), seed=42)
    options = tf.data.Options()
    options.threading.private_threadpool_size = 2
    return dataset.batch(128).with_options(options).prefetch(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Directory containing train/ and test/")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--per-class", type=int, default=10000)
    parser.add_argument("--output", type=Path, default=Path("cats-vs-dogs.keras"))
    args = parser.parse_args()

    tf.keras.utils.set_random_seed(42)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    tf.config.threading.set_intra_op_parallelism_threads(min(8, os.cpu_count() or 2))
    images, labels = load_split(args.dataset / "train", args.per_class, 42)
    test_images, test_labels = load_split(args.dataset / "test", 2500, 43)
    validation_count = max(1, len(labels) // 10)

    model = build_model()
    model.compile(
        optimizer="adam", loss="binary_crossentropy",
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc")],
    )
    checkpoint_path = args.output.with_suffix(".weights.h5")
    history = model.fit(
        batches(images[validation_count:], labels[validation_count:], training=True),
        validation_data=batches(images[:validation_count], labels[:validation_count]),
        epochs=args.epochs,
        callbacks=[
            tf.keras.callbacks.ModelCheckpoint(
                checkpoint_path, monitor="val_accuracy", mode="max",
                save_best_only=True, save_weights_only=True,
            ),
            tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", mode="max", patience=4),
        ],
        verbose=2,
    )
    inference_model = build_model()
    inference_model.set_weights(model.get_weights())
    inference_model.load_weights(checkpoint_path)
    inference_model.save(args.output)
    inference_model.compile(loss="binary_crossentropy", metrics=["accuracy", tf.keras.metrics.AUC(name="auc")])
    results = inference_model.evaluate(batches(test_images, test_labels), verbose=0, return_dict=True)
    report = {
        "training_images": len(labels) - validation_count,
        "validation_images": validation_count,
        "test_images": len(test_labels),
        "epochs_run": len(history.history["loss"]),
        "best_validation_epoch": int(np.argmax(history.history["val_accuracy"])) + 1,
        "test": results,
    }
    args.output.with_name("metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    checkpoint_path.unlink()
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
