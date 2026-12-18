// The input view: the 2-D plane of possible inputs, with the training points drawn on it.
// Click or drag to choose the input. The background shows either the network's decision
// (which class it predicts everywhere) or, when a neuron is selected, that neuron's activation.

const InputPlane = (() => {
  const DOMAIN = { x: [-1.6, 2.6], y: [-1.2, 1.7] };
  const GRID = 70;
  const cache = new Map();
  let canvas, ctx;

  const toPixel = ([x, y]) => [
    ((x - DOMAIN.x[0]) / (DOMAIN.x[1] - DOMAIN.x[0])) * canvas.width,
    canvas.height - ((y - DOMAIN.y[0]) / (DOMAIN.y[1] - DOMAIN.y[0])) * canvas.height,
  ];
  const toData = (px, py) => [
    DOMAIN.x[0] + (px / canvas.width) * (DOMAIN.x[1] - DOMAIN.x[0]),
    DOMAIN.y[0] + (1 - py / canvas.height) * (DOMAIN.y[1] - DOMAIN.y[0]),
  ];

  function init(element, onPick) {
    canvas = element;
    ctx = canvas.getContext("2d");
    const pick = (event) => {
      const box = canvas.getBoundingClientRect();
      const scale = canvas.width / box.width;
      onPick(toData((event.clientX - box.left) * scale, (event.clientY - box.top) * scale));
    };
    canvas.addEventListener("pointerdown", (e) => { canvas.setPointerCapture(e.pointerId); pick(e); });
    canvas.addEventListener("pointermove", (e) => e.buttons && pick(e));
  }

  /** Evaluate fn at every grid cell once, and remember the result under `key`. */
  function field(key, fn) {
    if (!cache.has(key)) {
      const cells = [];
      for (let r = 0; r < GRID; r++)
        for (let c = 0; c < GRID; c++)
          cells.push(fn(toData(((c + 0.5) / GRID) * canvas.width, ((r + 0.5) / GRID) * canvas.height)));
      cache.set(key, cells);
    }
    return cache.get(key);
  }

  function drawField(values, colorOf) {
    const w = canvas.width / GRID, h = canvas.height / GRID;
    values.forEach((v, i) => {
      ctx.fillStyle = colorOf(v);
      ctx.fillRect((i % GRID) * w, Math.floor(i / GRID) * h, w, h);
    });
  }

  function render(state, model) {
    const { layers, cols, data } = model;
    const sel = state.selected;
    if (sel) {
      const col = cols[sel.col];
      const values = field(`neuron ${sel.col}/${sel.index}`, (x) =>
        col.preStep < 0 ? x[sel.index] : Net.forward(layers, x)[col.postStep].output[sel.index]);
      const scale = Colors.maxAbs(values);
      drawField(values, (v) => Colors.diverging(v, scale));
    } else {
      const values = field("decision", (x) => Net.softmax(Net.forward(layers, x).at(-1).output)[1]);
      drawField(values, (p) => (p > 0.5 ? "rgba(126,231,135," : "rgba(179,136,255,") + (0.08 + 0.3 * Math.abs(p - 0.5)) + ")");
    }

    for (const [x, y, label] of data.points) {
      const [px, py] = toPixel([x, y]);
      ctx.fillStyle = Colors.CLASSES[label];
      ctx.globalAlpha = 0.75;
      ctx.beginPath();
      ctx.arc(px, py, 2.4, 0, 2 * Math.PI);
      ctx.fill();
    }
    ctx.globalAlpha = 1;

    const [px, py] = toPixel(state.input);
    ctx.strokeStyle = "#fff";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(px, py, 8, 0, 2 * Math.PI);
    ctx.moveTo(px - 13, py); ctx.lineTo(px - 4, py);
    ctx.moveTo(px + 4, py); ctx.lineTo(px + 13, py);
    ctx.moveTo(px, py - 13); ctx.lineTo(px, py - 4);
    ctx.moveTo(px, py + 4); ctx.lineTo(px, py + 13);
    ctx.stroke();
  }

  return { init, render };
})();
