// The most zoomed-out view: the model as a row of blocks, one per layer.
// The block for the current forward-pass step is lit; later steps are dim.

const ArchitectureStrip = (() => {
  function describe(layer) {
    if (layer.kind === "Linear") return `${layer.weight[0].length} → ${layer.weight.length}`;
    return layer.kind === "ReLU" ? "max(0, x)" : "";
  }

  function render(element, state, model, actions) {
    const blocks = [
      `<button class="block ${state.step >= -1 ? "done" : ""}" data-step="-1">
         <b>Input</b><small>${model.cols[0].size} values</small></button>`,
      ...model.layers.map((layer, step) => `
        <span class="arrow">→</span>
        <button class="block ${step <= state.step ? "done" : ""} ${step === state.step ? "current" : ""}"
                data-step="${step}">
          <b>${layer.kind}</b><small>${describe(layer)} · "${layer.name}"</small>
        </button>`),
    ];
    element.innerHTML = blocks.join("");
    element.querySelectorAll(".block").forEach((block) =>
      block.addEventListener("click", () => actions.goToStep(Number(block.dataset.step))));
  }

  return { render };
})();
