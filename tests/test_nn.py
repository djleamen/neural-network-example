"""Run with: python -m pytest"""
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import nn_core  # noqa: E402
from nn_core import (  # noqa: E402
    NetworkConfig, build_model, canvas_to_mnist, get_layer_activations)


def draw_seven(size=160, left=60, top=60):
    """RGBA canvas holding a 7 whose bounding box starts at (left, top)."""
    img = Image.new("RGBA", (280, 280), "black")
    ImageDraw.Draw(img).line(
        [(left, top), (left + size * 0.7, top), (left + size * 0.3, top + size)],
        fill="white", width=18)
    return np.asarray(img)


def center_of_mass(image):
    grid = np.arange(28)
    return (image.sum(1) @ grid) / image.sum(), (image.sum(0) @ grid) / image.sum()


def test_blank_canvas_is_not_a_digit():
    blank = np.zeros((280, 280, 4), dtype="uint8")
    assert canvas_to_mnist(blank) is None
    blank[..., 3] = 255  # opaque black, which is what the canvas really sends
    assert canvas_to_mnist(blank) is None


@pytest.mark.parametrize("size,left,top", [
    (160, 60, 60), (160, 10, 10), (160, 150, 100), (60, 20, 200), (240, 20, 20)])
def test_digit_is_scaled_and_centered_like_mnist(size, left, top):
    image = canvas_to_mnist(draw_seven(size, left, top))
    assert image.shape == (28, 28)
    assert 0 <= image.min() and image.max() <= 1
    rows, cols = np.nonzero(image > 0.05)
    assert max(np.ptp(rows), np.ptp(cols)) + 1 in (19, 20)
    assert center_of_mass(image) == pytest.approx((13.5, 13.5), abs=0.75)


def test_position_on_the_canvas_does_not_matter():
    a = canvas_to_mnist(draw_seven(left=15, top=15))
    b = canvas_to_mnist(draw_seven(left=140, top=95))
    np.testing.assert_array_equal(a, b)


def test_activations_end_with_the_prediction():
    model = build_model(NetworkConfig([12, 8]))
    x = np.random.default_rng(0).random((1, 784), dtype="float32")
    acts = get_layer_activations(model, x)
    assert [a.shape[1] for a in acts] == [12, 8, 10]
    np.testing.assert_allclose(acts[-1], model.predict(x, verbose=0), atol=1e-5)


@pytest.fixture
def app(monkeypatch):
    """The Streamlit app with a tiny random dataset instead of MNIST."""
    from streamlit.testing.v1 import AppTest
    rng = np.random.default_rng(0)

    def split(n):
        return rng.random((n, 784), dtype="float32"), rng.integers(0, 10, n)

    monkeypatch.setattr(nn_core, "load_mnist", lambda: (split(256), split(64)))
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()
    assert not at.exception
    return at


def button(at, label):
    return next(b for b in at.button if b.label == label)


def test_app_builds_and_trains(app):
    button(app, "Create network").click().run()
    assert not app.exception
    button(app, "Train network").click().run()
    assert not app.exception
    assert any("Final validation accuracy" in s.value for s in app.success)


def test_interrupted_training_keeps_the_trained_model(app, monkeypatch):
    button(app, "Create network").click().run()
    button(app, "Train network").click().run()
    trained = app.session_state["model"]

    def stop(*args, **kwargs):
        raise RuntimeError("stopped")

    monkeypatch.setattr(nn_core, "train_model", stop)
    button(app, "Train network").click().run()
    assert app.session_state["model"] is trained
