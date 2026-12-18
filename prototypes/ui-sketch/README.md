# UI sketch

A throwaway prototype of the browser view. It lets us see and argue about the interface before building it properly. It is not part of the package, and none of this code will be reused as-is.

Open `index.html` in a browser. Nothing needs to be installed or running.

## What it shows

A 2 → 8 → 8 → 2 network trained on "two moons": 400 points on the plane, in two interleaved crescents. The network's job is to say which crescent a point belongs to. Every input is a single point (x, y), so the whole input space fits on screen, and each neuron's behavior can be drawn as a map over that plane.

Each panel is one zoom level, from farthest out to closest in:

- **Model strip** (top): one block per layer, as `activiscope.record` would list them. The lit block is the current step of the forward pass. Use the step buttons or the ← and → keys to move through it.
- **Network** (middle): every neuron and weight. Click a column title to zoom into that layer's weight matrix.
- **Inspector** (right): one neuron's weighted sum, ReLU output, bias and incoming weights. While a neuron is selected, the input plane shows that neuron's activation at every possible input.
- **Paths** (bottom): each output logit split into the contributions of individual paths, which start at an input or a bias and pass only through neurons that are on. The contributions add up exactly to the logit. Hover a path to trace it through the network.

## How it works

The page can't run PyTorch, so `export_model.py` trains the network and writes its weights to `model-data.js`. The forward pass is repeated in JavaScript in `js/network.js`. To retrain:

```bash
python prototypes/ui-sketch/export_model.py
```
