"""Fixed source-blind symmetric trim before the original resize; no random ops."""
from __future__ import annotations

import hashlib
from pathlib import Path

NAME = "symmetric_dark_trim_v1"
POLICY = {
    "name": NAME,
    "dark_rgb_max": 20,
    "margin_fraction": .02,
    "max_trim_fraction": .10,
    "formula": "m=min(top/H,(H-1-bottom)/H,left/W,(W-1-right)/W); f=max(0,min(.10,m-.02)); trim_y=floor(f*H); trim_x=floor(f*W)",
    "all_black": "unchanged",
}
ROOT = Path(__file__).resolve().parent


def file_sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def recipe_config():
    return {"border_treatment": NAME, "border_policy": dict(POLICY),
        "border_preprocessing_sha256": file_sha(Path(__file__)),
        "border_training_wrapper_sha256": file_sha(ROOT / "train_bcn_border.py")}


def require_recipe(config):
    expected = recipe_config()
    if any(config.get(key) != value for key, value in expected.items()):
        raise ValueError("Border preprocessing recipe or source hash differs from the candidate training recipe.")
    return expected


def crop_box(image):
    """Return int32 [top,left,height,width] for decoded uint8 RGB pixels."""
    import tensorflow as tf
    image = tf.convert_to_tensor(image)
    if image.dtype != tf.uint8:
        raise TypeError("Border trimming requires original decoded uint8 RGB pixels.")
    image = tf.ensure_shape(image, [None, None, 3])
    shape = tf.shape(image)
    height, width = shape[0], shape[1]
    tf.debugging.assert_positive(height)
    tf.debugging.assert_positive(width)
    bright = tf.reduce_max(image, axis=-1) > POLICY["dark_rgb_max"]
    # Row/column reductions avoid allocating two int64 coordinates per bright
    # pixel in high-resolution photographs.
    rows = tf.reshape(tf.where(tf.reduce_any(bright, axis=1)), [-1])
    columns = tf.reshape(tf.where(tf.reduce_any(bright, axis=0)), [-1])

    def bounded_box():
        lower = tf.stack([rows[0], columns[0]])
        upper = tf.stack([rows[-1], columns[-1]])
        dimensions = tf.cast(tf.stack([height, width]), tf.float64)
        first = tf.cast(lower, tf.float64) / dimensions
        last = (dimensions - 1. - tf.cast(upper, tf.float64)) / dimensions
        margin = tf.reduce_min(tf.concat([first, last], axis=0))
        fraction = tf.maximum(tf.constant(0., tf.float64), tf.minimum(
            tf.constant(POLICY["max_trim_fraction"], tf.float64),
            margin - tf.constant(POLICY["margin_fraction"], tf.float64)))
        trim = tf.cast(tf.floor(fraction * dimensions), tf.int32)
        return tf.stack([trim[0], trim[1], height - 2 * trim[0], width - 2 * trim[1]])

    return tf.cond(tf.size(rows) > 0, bounded_box,
        lambda: tf.stack([0, 0, height, width]))


def trim_image(image):
    import tensorflow as tf
    image = tf.convert_to_tensor(image)
    box = crop_box(image)
    # Preserve the original tensor on the null path instead of roundtripping it.
    return tf.cond(tf.reduce_all(tf.equal(box[:2], 0)), lambda: image,
        lambda: tf.slice(image, [box[0], box[1], 0], [box[2], box[3], 3]))


def install(training):
    """Patch only decoded-image preprocessing; return the original callable."""
    original = training.resize_and_normalize_image
    if getattr(original, "border_treatment", None) is not None:
        raise ValueError("Border preprocessing is already installed.")

    def resize_and_normalize_image(image, image_size):
        return original(trim_image(image), image_size)

    resize_and_normalize_image.border_treatment = NAME
    training.resize_and_normalize_image = resize_and_normalize_image
    return original
