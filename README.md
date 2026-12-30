# Neural Network Playground

An interactive web app for **teaching** how neural networks work.

Designed to walk a beginner through:

1. **Building** a network (pick hidden layers, neurons, activation, optimizer, learning rate).
2. **Training** it on real handwritten digits (MNIST) with a live loss/accuracy chart.
3. **Predicting** — draw your own digit and watch each layer light up.

A small 3 drawn in the corner of the box, recognized by a network trained for five epochs:

![Predict tab: a hand-drawn 3, the prediction with its confidence, and the activations of each layer](docs/predict.png)

## Quick start

```bash
# 1. Create a virtual environment (recommended)
python3 -m venv .venv
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch the app
streamlit run app.py
```

A browser tab opens at `http://localhost:8501`.

## How to demo it (suggested flow for your brother)

1. Open the **How it works** tab and read the 1-paragraph intro together.
2. Go to **Build**:
   - Start tiny: **1 hidden layer, 8 neurons**. Click ✨ Create.
   - On **Train**, run 3 epochs. Note the accuracy (about 80-83%).
3. Go back to **Build** and make it bigger: **2 hidden layers, 64 + 32 neurons**.
   - Re-train for 5 epochs. Accuracy jumps to about 93%. → "More neurons = more patterns it can learn."
   - Now set **Training examples** to 60,000 and **Epochs** to 10: about 97%. → "More
     practice helps too."
4. On **Predict**, draw a `3`, then a `7`, then something messy. Look at the activation
   diagram — point out which output neuron is brightest. Hover over the box for
   undo and reset.
5. Try changing the **learning rate** to `0.1` and re-train. Accuracy drops to about 83% →
   "Too big a step makes it fall off the mountain."

![Train tab after five epochs: 92.8% validation accuracy with loss and accuracy curves](docs/train.png)

Accuracy is measured on all 10,000 MNIST test digits and varies by a point or two between runs.

## How a drawing becomes an input

MNIST digits were scaled to fit a 20×20 box and centered by center of mass in a 28×28
image, and the network only ever sees digits prepared that way. `canvas_to_mnist()` does
the same to your drawing. To check it, 1,000 MNIST test digits were placed on the canvas
at different sizes and positions and classified by the 64 + 32 network (91% on the
original images):

| Digit on the canvas | Canvas just shrunk to 28×28 | `canvas_to_mnist()` |
| --- | --- | --- |
| Large, centered | 66% | 87% |
| Large, 30 px off-center | 17% | 87% |
| Small, centered | 37% | 87% |
| Small, in a corner | 5% | 87% |

## Files

| File | What it does |
| --- | --- |
| `app.py` | Streamlit UI with 4 tabs |
| `nn_core.py` | Keras model factory, training loop, drawing preparation, activation extractor |
| `visualize.py` | Matplotlib network diagram, training curves, prediction bars |
| `requirements.txt` | Python dependencies |
| `tests/` | `pip install pytest && python -m pytest` |

## Requirements

- Python 3.10+
- macOS / Linux / Windows (TensorFlow installs the right wheel for your platform; Apple Silicon works fine)
