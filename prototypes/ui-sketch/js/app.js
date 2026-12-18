// Holds the sketch's state and redraws the views when it changes.

const App = (() => {
  const data = window.MODEL_DATA;
  const layers = data.layers;
  const cols = Net.columns(layers);
  const $ = (id) => document.getElementById(id);

  const state = {
    input: [0.0, 1.0],
    step: layers.length - 1, // -1 means "before the forward pass"
    selected: null,          // {col, index} of the inspected neuron
    zoomCol: null,           // column whose weight matrix is shown, or null for the full network
    mode: "weights",         // edges show "weights" or the "signal" each one carries
    pathTarget: 0,           // which output's paths are listed
    hoverPath: null,
  };

  /** Everything derived from the current input: the recording and its path decomposition. */
  function derive() {
    const records = Net.forward(layers, state.input);
    const { paths, inputPaths } = Net.paths(layers, records, state.input);
    return { data, layers, cols, records, paths, inputPaths, input: state.input };
  }

  let model = derive();

  const actions = {
    pick(input) { state.input = input.map((v) => +v.toFixed(3)); model = derive(); render(); },
    goToStep(step) { state.step = Math.max(-1, Math.min(layers.length - 1, step)); render(); },
    select(sel) { state.selected = sel; render(); },
    zoomTo(col) { state.zoomCol = col; render(); },
    setPathTarget(k) { state.pathTarget = k; render(); },
    hoverPath(path) { state.hoverPath = path; renderNetwork(); },
  };

  function stepLabel() {
    if (state.step < 0) return "Before the forward pass: only the input is known.";
    const layer = layers[state.step];
    const col = cols.find((c) => c.preStep === state.step || c.postStep === state.step);
    const what = layer.kind === "Linear"
      ? `each neuron in ${col.label} takes a weighted sum of the previous column, plus its bias`
      : `ReLU turns every negative value in ${col.label} into 0 (that neuron is "off")`;
    return `Step ${state.step + 1} of ${layers.length}: ${layer.kind} "${layer.name}": ${what}.`;
  }

  function breadcrumb() {
    const crumbs = [["Model", () => { state.zoomCol = null; state.selected = null; }],
                    ["Network", () => { state.zoomCol = null; }]];
    if (state.zoomCol !== null) crumbs.push([`${cols[state.zoomCol].label} weights`, () => {}]);
    if (state.selected) crumbs.push([`${cols[state.selected.col].label}, neuron ${state.selected.index}`, () => {}]);
    $("breadcrumb").innerHTML = crumbs.map(([name], i) => `<button data-i="${i}">${name}</button>`).join("<span>›</span>");
    $("breadcrumb").querySelectorAll("button").forEach((b) =>
      b.addEventListener("click", () => { crumbs[b.dataset.i][1](); render(); }));
  }

  const renderNetwork = () => NetworkView.render($("network"), state, model, actions);

  function render() {
    breadcrumb();
    ArchitectureStrip.render($("strip"), state, model, actions);
    InputPlane.render(state, model);
    renderNetwork();
    Inspector.render($("inspector"), state, model, actions);
    PathsPanel.render($("paths"), state, model, actions);
    $("step-label").textContent = stepLabel();
    $("input-label").textContent = `input = (${state.input.map((v) => v.toFixed(2)).join(", ")})`;
    document.querySelectorAll("[data-mode]").forEach((b) => b.classList.toggle("active", b.dataset.mode === state.mode));
  }

  let timer = null;
  function play() {
    clearInterval(timer);
    state.step = -1;
    render();
    timer = setInterval(() => {
      if (state.step >= layers.length - 1) return clearInterval(timer);
      actions.goToStep(state.step + 1);
    }, 900);
  }

  function init() {
    InputPlane.init($("plane"), actions.pick);
    $("first").onclick = () => actions.goToStep(-1);
    $("prev").onclick = () => actions.goToStep(state.step - 1);
    $("next").onclick = () => actions.goToStep(state.step + 1);
    $("last").onclick = () => actions.goToStep(layers.length - 1);
    $("play").onclick = play;
    document.querySelectorAll("[data-mode]").forEach((b) =>
      b.addEventListener("click", () => { state.mode = b.dataset.mode; render(); }));
    document.addEventListener("keydown", (e) => {
      if (e.key === "ArrowRight") actions.goToStep(state.step + 1);
      if (e.key === "ArrowLeft") actions.goToStep(state.step - 1);
      if (e.key === "Escape") { state.selected = null; state.zoomCol = null; render(); }
    });
    render();
  }

  return { init };
})();

App.init();
