// The most zoomed-in view: one neuron, or (with nothing selected) the model's prediction.

const Inspector = (() => {
  const fmt = (v) => (v >= 0 ? "+" : "") + v.toFixed(3);

  function bars(values, labelOf) {
    const scale = Colors.maxAbs(values);
    return `<div class="bars">${values.map((v, i) => `
      <div class="bar-row"><span>${labelOf(i)}</span>
        <div class="bar-track"><div class="bar" style="
          ${v >= 0 ? "left:50%" : `right:50%`}; width:${(50 * Math.abs(v)) / scale}%;
          background:${Colors.diverging(v, scale)}"></div></div>
        <code>${fmt(v)}</code></div>`).join("")}</div>`;
  }

  function prediction(model) {
    const logits = model.records.at(-1).output;
    const probs = Net.softmax(logits);
    return `<h3>Prediction</h3>
      ${model.data.classes.map((name, k) => `
        <div class="prob"><span style="color:${Colors.CLASSES[k]}">${name}</span>
          <div class="bar-track"><div class="bar" style="left:0;width:${100 * probs[k]}%;background:${Colors.CLASSES[k]}"></div></div>
          <code>${(100 * probs[k]).toFixed(1)}%</code></div>`).join("")}
      <p class="note">Logits ${logits.map((l) => l.toFixed(2)).join(" and ")}.
      Click any neuron to inspect it. Click a column title to zoom into its weights.</p>`;
  }

  function neuron(sel, model) {
    const col = model.cols[sel.col];
    if (col.preStep < 0) {
      return `<h3>Input ${sel.index}</h3>
        <p>Value <code>${fmt(model.input[sel.index])}</code> (the ${sel.index ? "y" : "x"} coordinate of the point you chose).</p>
        <p class="note">The input plane now shows this coordinate everywhere.</p>`;
    }
    const { weight, bias } = model.layers[col.linear];
    const pre = model.records[col.preStep].output[sel.index];
    const post = model.records[col.postStep].output[sel.index];
    const prevLabel = model.cols[sel.col - 1].label;
    const through = model.paths.filter((p) => p.nodes[sel.col] === sel.index);
    return `<h3>${col.label}, neuron ${sel.index}</h3>
      <p>Weighted sum <code>${fmt(pre)}</code>${col.activated
        ? `, after ReLU <code>${fmt(post)}</code> ${pre > 0 ? "(on)" : "(off: passes nothing on)"}` : ""}</p>
      <p>Bias <code>${fmt(bias[sel.index])}</code></p>
      <h4>Incoming weights, from ${prevLabel}</h4>
      ${bars(weight[sel.index], (i) => `${i}`)}
      <h4>Paths through this neuron</h4>
      <p>${through.length} active paths pass through it, contributing
        ${model.data.classes.map((name, k) => `<code>${fmt(through.filter((p) => p.nodes.at(-1) === k)
          .reduce((s, p) => s + p.value, 0))}</code> to ${name}`).join(" and ")}.</p>
      <p class="note">The input plane now shows this neuron's ${col.activated ? "activation" : "value"}
        at every possible input: warm where it is positive, cool where negative.</p>
      <button class="link" data-action="deselect">← back to prediction</button>`;
  }

  function render(element, state, model, actions) {
    element.innerHTML = state.selected ? neuron(state.selected, model) : prediction(model);
    element.querySelector("[data-action=deselect]")?.addEventListener("click", () => actions.select(null));
  }

  return { render };
})();
