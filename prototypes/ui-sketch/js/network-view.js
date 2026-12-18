// The middle zoom levels: every neuron and connection, or one layer's weight matrix.

const NetworkView = (() => {
  const W = 680, H = 430, MARGIN = 54, RADIUS = 14;

  const fmt = (v) => (v === null || v === undefined ? "" : v.toFixed(1));

  function layout(cols) {
    return cols.map((col, c) => {
      const x = MARGIN + (c * (W - 2 * MARGIN)) / (cols.length - 1);
      const gap = Math.min(46, (H - 2 * MARGIN) / Math.max(1, col.size - 1));
      const top = H / 2 - (gap * (col.size - 1)) / 2 + 10;
      return Array.from({ length: col.size }, (_, j) => [x, top + j * gap]);
    });
  }

  /** Edges into column c: color and width from the weight, or from the signal it carries. */
  function edges(c, state, model, positions, values) {
    const col = model.cols[c];
    const weight = model.layers[col.linear].weight;
    const prev = values[c - 1];
    const live = state.mode === "signal" && prev !== null && state.step >= col.preStep;
    const strength = (w, i) => (live ? w * prev[i] : w);
    const scale = Colors.maxAbs(weight.flatMap((row) => row.map(strength)));
    return weight.flatMap((row, j) => row.map((w, i) => {
      const s = strength(w, i);
      const t = Math.abs(s) / scale;
      const [x1, y1] = positions[c - 1][i], [x2, y2] = positions[c][j];
      const color = s >= 0 ? Colors.rgb(Colors.POSITIVE, 0.1 + 0.8 * t) : Colors.rgb(Colors.NEGATIVE, 0.1 + 0.8 * t);
      return `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${color}" stroke-width="${0.4 + 4 * t}"/>`;
    }));
  }

  function nodes(c, state, model, positions, values) {
    const vals = values[c];
    const scale = Colors.maxAbs(values.filter(Boolean).slice(1, -1).flat());
    return positions[c].map(([x, y], j) => {
      const v = vals?.[j];
      const selected = state.selected?.col === c && state.selected.index === j;
      const fill = v === undefined ? "#161b24" : Colors.diverging(v, c === 0 ? 2 : scale);
      return `<g class="neuron" data-col="${c}" data-index="${j}">
        <circle cx="${x}" cy="${y}" r="${RADIUS}" fill="${fill}"
                stroke="${selected ? "#fff" : "#4a5568"}" stroke-width="${selected ? 3 : 1}"
                ${v === undefined ? 'stroke-dasharray="3 3"' : ""}/>
        <text x="${x}" y="${y + 3.5}">${fmt(v)}</text></g>`;
    });
  }

  function highlightedPath(path, positions) {
    if (!path) return "";
    const points = path.nodes.map((n, c) => (n === null ? null : positions[c][n])).filter(Boolean);
    return `<polyline points="${points.map((p) => p.join(",")).join(" ")}" class="path-highlight"/>`;
  }

  function renderGraph(svg, state, model, actions) {
    const positions = layout(model.cols);
    const values = model.cols.map((col) => Net.columnValues(col, model.records, state.input, state.step));
    const labels = model.cols.map((col, c) =>
      `<text class="col-label ${c ? "zoomable" : ""}" data-col="${c}" x="${positions[c][0][0]}" y="22">
         ${col.label}${c ? " 🔍" : ""}</text>`);
    svg.innerHTML = [
      ...model.cols.slice(1).flatMap((_, k) => edges(k + 1, state, model, positions, values)),
      highlightedPath(state.hoverPath, positions),
      ...model.cols.flatMap((_, c) => nodes(c, state, model, positions, values)),
      ...labels,
    ].join("");
    svg.querySelectorAll(".neuron").forEach((g) => g.addEventListener("click", () =>
      actions.select({ col: Number(g.dataset.col), index: Number(g.dataset.index) })));
    svg.querySelectorAll(".col-label.zoomable").forEach((t) =>
      t.addEventListener("click", () => actions.zoomTo(Number(t.dataset.col))));
  }

  function renderLayer(svg, state, model, actions) {
    const c = state.zoomCol;
    const col = model.cols[c], prevCol = model.cols[c - 1];
    const { weight, bias } = model.layers[col.linear];
    const cell = Math.min(38, (H - 110) / col.size, (W - 200) / (prevCol.size + 2));
    const left = (W - cell * (prevCol.size + 2)) / 2, top = 80;
    const scale = Colors.maxAbs([...weight.flat(), ...bias]);
    const square = (x, y, v, attrs = "") =>
      `<rect x="${x}" y="${y}" width="${cell - 2}" height="${cell - 2}" fill="${Colors.diverging(v, scale)}" ${attrs}/>
       <text class="cell" x="${x + cell / 2 - 1}" y="${y + cell / 2 + 3}">${v.toFixed(1)}</text>`;
    const parts = [
      `<text class="title" x="${W / 2}" y="28">Weights from ${prevCol.label} (${prevCol.size}) into ${col.label} (${col.size})</text>`,
      `<text class="hint" x="${W / 2}" y="50">row = neuron in ${col.label} · column = neuron in ${prevCol.label} · click a row to inspect that neuron</text>`,
      ...weight.flatMap((row, j) => [
        ...row.map((w, i) => square(left + i * cell, top + j * cell, w, `class="row" data-index="${j}"`)),
        square(left + (prevCol.size + 1) * cell, top + j * cell, bias[j], `class="row" data-index="${j}"`),
        `<text class="axis" x="${left - 8}" y="${top + j * cell + cell / 2 + 3}" text-anchor="end">${j}</text>`,
      ]),
      ...weight[0].map((_, i) =>
        `<text class="axis" x="${left + i * cell + cell / 2}" y="${top - 8}">${i}</text>`),
      `<text class="axis" x="${left + (prevCol.size + 1.5) * cell}" y="${top - 8}">bias</text>`,
    ];
    svg.innerHTML = parts.join("");
    svg.querySelectorAll(".row").forEach((r) =>
      r.addEventListener("click", () => actions.select({ col: c, index: Number(r.dataset.index) })));
  }

  function render(svg, state, model, actions) {
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
    (state.zoomCol === null ? renderGraph : renderLayer)(svg, state, model, actions);
  }

  return { render };
})();
