# Architecture

Activiscope is built in layers. Each layer may depend only on the layers above it in this list, which keeps framework details out of the analysis and keeps the browser view independent of both.

1. **`activiscope.core`**: framework-independent data structures (`Recording`, `ActivationRecord`), built on NumPy alone.
2. **`activiscope.adapters`**: one subpackage per deep-learning framework, each translating that framework's models into core structures. Only `adapters.pytorch` exists. The registry in `adapters/registry.py` picks an adapter by inspecting a model's class, and imports the framework only once a model is recognized.
3. **`activiscope.analysis`** (planned): computations on recordings and weights, such as path enumeration, path strengths, and spectra of weight matrices.
4. **`activiscope.server`** (planned): a local web server that `activiscope.view(model)` starts. It answers the browser's requests using the layers above.
5. **`frontend/`** (planned): the browser view, written in TypeScript. It talks only to the server and never to Python code directly.

## Languages

- **Python** for everything that touches models, because PyTorch and TensorFlow are Python libraries.
- **TypeScript** for the browser view, because browsers run only JavaScript (and WebAssembly). Drawing large networks will need WebGL or WebGPU. The built frontend will ship inside the Python package as static files, so users never install Node.
- **Rust**, possibly later, for computations NumPy cannot do fast enough, such as searching billions of paths. It can be called from Python through PyO3, or compiled to WebAssembly to run in the browser. We will add it only once profiling shows a need.

The Python server and the browser will communicate over HTTP and WebSockets: JSON for structure, raw binary arrays for large blocks of numbers.

## Known limitations of the PyTorch adapter

- Only leaf modules are recorded. Operations written as function calls inside `forward` (`torch.relu(x)`, `x + y`, attention's matrix products) are invisible to module hooks. Tracing the model with `torch.fx` would expose them.
- Modules must return a single tensor. Modules returning tuples or dicts, such as `nn.LSTM`, are not supported yet.
- Models must take one tensor as input.
