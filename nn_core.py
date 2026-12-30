"""
Neural network model factory and training utilities.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import tensorflow as tf
from PIL import Image
from tensorflow.keras import layers, models


@dataclass
class NetworkConfig:
    """Defines the architecture and training hyperparameters for the neural network."""
    hidden_layers: list[int]      # e.g. [64, 32] -> two hidden layers
    activation: str = "relu"      # relu | tanh | sigmoid
    learning_rate: float = 0.001
    optimizer: str = "adam"       # adam | sgd | rmsprop

    def describe(self) -> str:
        """Return a human-readable description of the network architecture."""
        sizes = [784, *self.hidden_layers, 10]
        return " → ".join(str(s) for s in sizes)


def load_mnist():
    """Load MNIST and normalize to [0, 1] flat vectors."""
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    x_train = x_train.reshape(-1, 784).astype("float32") / 255.0
    x_test = x_test.reshape(-1, 784).astype("float32") / 255.0
    return (x_train, y_train), (x_test, y_test)


def canvas_to_mnist(rgba: np.ndarray) -> np.ndarray | None:
    """Turn a canvas drawing into a 28x28 image laid out like an MNIST digit.

    MNIST digits were scaled to fit a 20x20 box and then centered in the 28x28
    image by center of mass. The network only ever sees digits prepared that
    way, so a drawing has to go through the same steps: just shrinking the
    canvas loses most of the accuracy as soon as the digit is off-center.

    Returns float32 pixels in [0, 1], or None if nothing has been drawn.
    """
    drawing = Image.fromarray(rgba.astype("uint8")).convert("L")
    box = drawing.getbbox()
    if box is None:
        return None
    digit = drawing.crop(box)
    scale = 20 / max(digit.size)
    size = tuple(max(1, round(side * scale)) for side in digit.size)
    pixels = np.asarray(digit.resize(size, Image.LANCZOS), dtype="float32") / 255.0

    height, width = pixels.shape
    total = pixels.sum()
    if total == 0:
        return None
    center_y = (pixels.sum(axis=1) @ np.arange(height)) / total
    center_x = (pixels.sum(axis=0) @ np.arange(width)) / total
    # Keep the digit inside the image even when its mass is far to one side
    top = int(np.clip(round(13.5 - center_y), 0, 28 - height))
    left = int(np.clip(round(13.5 - center_x), 0, 28 - width))

    image = np.zeros((28, 28), dtype="float32")
    image[top:top + height, left:left + width] = pixels
    return image


def build_model(cfg: NetworkConfig) -> tf.keras.Model:
    """Construct a Keras model based on the provided configuration."""
    model = models.Sequential(name="DigitNet")
    model.add(layers.Input(shape=(784,), name="pixels"))
    for i, units in enumerate(cfg.hidden_layers, start=1):
        model.add(layers.Dense(units, activation=cfg.activation, name=f"hidden_{i}"))
    model.add(layers.Dense(10, activation="softmax", name="output"))

    opt = {
        "adam": tf.keras.optimizers.Adam,
        "sgd": tf.keras.optimizers.SGD,
        "rmsprop": tf.keras.optimizers.RMSprop,
    }[cfg.optimizer](learning_rate=cfg.learning_rate)

    model.compile(
        optimizer=opt,
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


class StreamlitProgress(tf.keras.callbacks.Callback):
    """Push per-epoch metrics back into the Streamlit UI."""

    def __init__(self, on_epoch_end: Callable[[int, dict], None]):
        super().__init__()
        self._on_epoch_end = on_epoch_end

    def on_epoch_end(self, epoch, logs=None):  # noqa: D401
        """Called by Keras after each epoch. Delegates to the provided callback."""
        self._on_epoch_end(epoch, logs or {})


def train_model(
    model: tf.keras.Model,
    data,
    epochs: int = 5,
    batch_size: int = 128,
    train_size: int = 10000,
    on_epoch_end: Callable[[int, dict], None] | None = None,
):
    """Train the model on the provided data, optionally reporting progress after each epoch."""
    (x_train, y_train), (x_test, y_test) = data
    # Use a subset for snappy interactive training
    x_train = x_train[:train_size]
    y_train = y_train[:train_size]

    callbacks = []
    if on_epoch_end is not None:
        callbacks.append(StreamlitProgress(on_epoch_end))

    history = model.fit(
        x_train,
        y_train,
        epochs=epochs,
        batch_size=batch_size,
        # All 10,000 test digits: the first 2,000 alone are harder than average
        # and under-report accuracy by 2-3 points
        validation_data=(x_test, y_test),
        validation_batch_size=1024,
        verbose=0,
        callbacks=callbacks,
    )
    return history


def get_layer_activations(model: tf.keras.Model, x: np.ndarray) -> list[np.ndarray]:
    """Return activations from every Dense layer for input x (shape (1, 784)).

    The last entry is the output layer, i.e. the probability of each digit.
    """
    outputs = [layer.output for layer in model.layers if isinstance(layer, layers.Dense)]
    activation_model = tf.keras.Model(inputs=model.inputs[0], outputs=outputs)
    # Calling the model directly skips predict()'s per-call setup, which costs
    # ~50 ms for a single image; this runs on every stroke drawn on the canvas.
    acts = activation_model(x, training=False)
    if not isinstance(acts, (list, tuple)):
        acts = [acts]
    return [np.asarray(a) for a in acts]
