// The path view: every active input-to-output path, as a histogram and as a ranked list.
// Hovering a path in the list traces it through the network view.

const PathsPanel = (() => {
  const BINS = 24;

  function routeName(path, model) {
    const names = path.nodes.map((n, c) => {
      if (n === null) return null;
      if (c === 0) return `in${n}`;
      if (c === model.cols.length - 1) return model.data.classes[n];
      return `h${c}·${n}`;
    }).filter(Boolean);
    return (path.fromBias ? "bias → " : "") + names.join(" → ");
  }

  function histogram(model, target) {
    const values = model.paths.map((p) => p.value);
    const scale = Colors.maxAbs(values);
    const width = (2 * scale) / BINS;
    const counts = model.data.classes.map((_, k) => {
      const bins = Array(BINS).fill(0);
      model.paths.filter((p) => p.nodes.at(-1) === k).forEach((p) =>
        bins[Math.min(BINS - 1, Math.floor((p.value + scale) / width))]++);
      return bins;
    });
    const tallest = Math.max(1, ...counts.flat());
    const W = 420, H = 120, bw = W / BINS;
    const rects = counts.flatMap((bins, k) => bins.map((n, b) => n
      ? `<rect x="${b * bw + (k ? bw / 2 : 1)}" y="${H - (H - 20) * (n / tallest)}" width="${bw / 2 - 1}"
           height="${(H - 20) * (n / tallest)}" fill="${Colors.CLASSES[k]}"
           opacity="${k === target ? 1 : 0.45}"><title>${n} paths</title></rect>` : ""));
    return `<svg viewBox="0 0 ${W} ${H + 16}" class="histogram">
      ${rects.join("")}
      <line x1="${W / 2}" y1="0" x2="${W / 2}" y2="${H}" class="zero"/>
      <text x="2" y="${H + 13}">${(-scale).toFixed(1)}</text>
      <text x="${W / 2}" y="${H + 13}" text-anchor="middle">0</text>
      <text x="${W - 2}" y="${H + 13}" text-anchor="end">+${scale.toFixed(1)}</text>
    </svg>`;
  }

  function render(element, state, model, actions) {
    const target = state.pathTarget;
    const intoTarget = model.paths.filter((p) => p.nodes.at(-1) === target);
    const top = [...intoTarget].sort((a, b) => Math.abs(b.value) - Math.abs(a.value)).slice(0, 12);
    const sum = intoTarget.reduce((s, p) => s + p.value, 0);
    element.innerHTML = `
      <div class="paths-left">
        <h3>Paths</h3>
        <p class="note">Every route from an input (or a bias) to an output, through neurons that are on.
          Each route's contribution is the product of the weights along it. Routes through an off
          neuron contribute nothing and are left out.</p>
        ${histogram(model, target)}
        <p class="note">Contributions of the ${model.paths.length} active paths
          (out of ${model.inputPaths} possible input paths, plus bias paths), split by which logit they end at.</p>
      </div>
      <div class="paths-right">
        <div class="tabs">${model.data.classes.map((name, k) =>
          `<button class="tab ${k === target ? "active" : ""}" data-k="${k}" style="--c:${Colors.CLASSES[k]}">into ${name}</button>`).join("")}</div>
        <ol class="path-list">${top.map((p, r) => `
          <li data-rank="${r}"><span>${routeName(p, model)}</span>
            <code style="color:${Colors.diverging(p.value, 1)}">${p.value >= 0 ? "+" : ""}${p.value.toFixed(2)}</code></li>`).join("")}
        </ol>
        <p class="note">${intoTarget.length} paths sum to <code>${sum.toFixed(3)}</code>, which is exactly the logit.
          Hover a path to trace it.</p>
      </div>`;
    element.querySelectorAll(".tab").forEach((t) =>
      t.addEventListener("click", () => actions.setPathTarget(Number(t.dataset.k))));
    element.querySelectorAll(".path-list li").forEach((li) => {
      li.addEventListener("mouseenter", () => actions.hoverPath(top[Number(li.dataset.rank)]));
      li.addEventListener("mouseleave", () => actions.hoverPath(null));
    });
  }

  return { render };
})();
