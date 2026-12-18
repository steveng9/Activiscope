// The math behind the sketch: forward pass, neuron columns and path decomposition.
// Mirrors what activiscope.record produces: one record per layer, in execution order.

const Net = (() => {
  const relu = (v) => Math.max(0, v);
  const dot = (row, v) => row.reduce((sum, w, i) => sum + w * v[i], 0);

  /** Run the layers on input x and return one record per layer: {step, name, kind, output}. */
  function forward(layers, x) {
    let values = x;
    return layers.map((layer, step) => {
      values = layer.kind === "Linear"
        ? layer.weight.map((row, j) => dot(row, values) + layer.bias[j])
        : values.map(relu);
      return { step, name: layer.name, kind: layer.kind, output: values };
    });
  }

  const softmax = (logits) => {
    const top = Math.max(...logits);
    const exps = logits.map((l) => Math.exp(l - top));
    const total = exps.reduce((a, b) => a + b, 0);
    return exps.map((e) => e / total);
  };

  /**
   * Group layers into columns of neurons, the way networks are usually drawn.
   * Each Linear layer creates a column; a ReLU right after it is that column's activation.
   * preStep/postStep say at which forward-pass step the column's values appear.
   */
  function columns(layers) {
    const inputSize = layers.find((l) => l.kind === "Linear").weight[0].length;
    const cols = [{ label: "input", size: inputSize, preStep: -1, postStep: -1, linear: null }];
    layers.forEach((layer, step) => {
      if (layer.kind !== "Linear") return;
      const activated = layers[step + 1]?.kind === "ReLU";
      cols.push({
        label: "",
        size: layer.weight.length,
        preStep: step,
        postStep: activated ? step + 1 : step,
        linear: step,
        activated,
      });
    });
    const hidden = cols.slice(1, -1);
    hidden.forEach((col, i) => (col.label = `hidden ${i + 1}`));
    cols[cols.length - 1].label = "output";
    return cols;
  }

  /** Values a column shows once `step` has run; null if it has not been computed yet. */
  function columnValues(col, records, input, step) {
    if (col.preStep < 0) return input;
    if (step < col.preStep) return null;
    return records[step < col.postStep ? col.preStep : col.postStep].output;
  }

  /**
   * Split each output logit exactly into contributions from individual paths.
   *
   * For a ReLU network and a fixed input, every neuron is either on or off, so the network is
   * linear along paths through "on" neurons. A path starts at an input x_i or at a bias b_j and
   * multiplies by each weight it crosses:  x_i * w1 * w2 * w3,  or  b_j * w2 * w3.
   * Paths through an "off" neuron contribute exactly zero and are left out.
   * The contributions of all paths ending at an output sum to that output's logit.
   *
   * Each path's `nodes` has one entry per column; bias paths have null before their start.
   */
  function paths(layers, records, input) {
    const cols = columns(layers);
    let partial = input.map((x, i) => ({ nodes: [i], value: x, fromBias: false }));
    let inputPaths = input.length;
    cols.slice(1).forEach((col, c) => {
      const { weight, bias } = layers[col.linear];
      const pre = records[col.preStep].output;
      const on = (j) => !col.activated || pre[j] > 0;
      inputPaths *= col.size;
      const extended = partial.flatMap((p) =>
        weight.map((row, j) => ({ ...p, nodes: [...p.nodes, j], value: p.value * row[p.nodes.at(-1)] })),
      );
      const seeded = bias.map((b, j) => ({
        nodes: [...Array(c + 1).fill(null), j], value: b, fromBias: true,
      }));
      partial = [...extended, ...seeded].filter((p) => on(p.nodes.at(-1)));
    });
    return { paths: partial, inputPaths };
  }

  return { forward, softmax, columns, columnValues, paths };
})();

if (typeof module !== "undefined") module.exports = Net; // lets Node test this file
