"""Serve the cat/dog classifier and its upload page."""

from functools import lru_cache
from io import BytesIO
import os
from pathlib import Path
import warnings

from flask import Flask, jsonify, request, send_from_directory
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from werkzeug.exceptions import RequestEntityTooLarge

app = Flask(__name__)
MAX_IMAGE_BYTES = 5 * 1024 * 1024
MAX_PIXELS = 4096 * 4096
FORMATS = {"JPEG", "PNG", "WEBP"}
app.config.update(
    MAX_CONTENT_LENGTH=MAX_IMAGE_BYTES + 64 * 1024,
    MAX_FORM_PARTS=4,
)
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")
os.environ.setdefault("TF_DATA_PRIVATE_THREADPOOL_SIZE", "2")


@lru_cache(maxsize=1)
def load_model():
    import tensorflow as tf

    path = Path(os.environ.get("MODEL_PATH", Path(__file__).with_name("cats-vs-dogs.keras")))
    return tf.keras.models.load_model(path, compile=False)


def preprocess(data, size):
    with warnings.catch_warnings():
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        with Image.open(BytesIO(data)) as image:
            if image.format not in FORMATS:
                raise ValueError("Use a JPEG, PNG, or WebP image.")
            width, height = image.size
            if min(width, height) < 16 or max(width, height) > 4096 or width * height > MAX_PIXELS:
                raise ValueError("Image dimensions must be between 16 and 4,096 pixels per side.")
            if getattr(image, "is_animated", False):
                raise ValueError("Upload a still image.")
            image.verify()
        with Image.open(BytesIO(data)) as image:
            rgb = ImageOps.exif_transpose(image).convert("RGB")
            return np.asarray(rgb.resize(size, Image.Resampling.BILINEAR), dtype=np.float32)[None, ...]


@app.get("/")
def index():
    return send_from_directory(Path(__file__).parent, "index.html")


@app.get("/health")
def health():
    try:
        load_model()
    except (OSError, ValueError):
        app.logger.exception("Could not load CNN model")
        return jsonify(status="unavailable"), 503
    return jsonify(status="ok")


@app.errorhandler(RequestEntityTooLarge)
def too_large(_error):
    return jsonify(error="Upload one image that is 5 MB or smaller."), 413


@app.post("/predict")
def predict():
    uploads = request.files.getlist("image")
    if len(uploads) != 1 or len(request.files) != 1 or not uploads[0].filename:
        return jsonify(error="Upload one image in the image field."), 400
    data = uploads[0].stream.read(MAX_IMAGE_BYTES + 1)
    if not data:
        return jsonify(error="The uploaded image is empty."), 400
    if len(data) > MAX_IMAGE_BYTES:
        return too_large(None)

    try:
        pixels = preprocess(data, (64, 64))
    except (UnidentifiedImageError, OSError, SyntaxError):
        return jsonify(error="The file could not be decoded as a complete image."), 400
    except (Image.DecompressionBombError, Image.DecompressionBombWarning):
        return jsonify(error="The image is too large to decode safely."), 400
    except ValueError as error:
        return jsonify(error=str(error)), 400

    try:
        dog_score = float(load_model().predict(pixels, verbose=0)[0, 0])
    except Exception:
        app.logger.exception("CNN inference failed")
        return jsonify(error="Prediction is currently unavailable."), 503

    return jsonify(
        label="dog" if dog_score >= 0.5 else "cat",
        confidence=round(max(dog_score, 1 - dog_score), 4),
    )
