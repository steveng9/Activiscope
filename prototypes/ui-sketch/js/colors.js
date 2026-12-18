// Shared color scales. Positive values are warm, negative values are cool, zero is the background.

const Colors = (() => {
  const POSITIVE = [255, 140, 66];
  const NEGATIVE = [78, 168, 222];
  const ZERO = [34, 40, 52];
  const CLASSES = ["#b388ff", "#7ee787"];

  const mix = (a, b, t) => a.map((v, i) => Math.round(v + (b[i] - v) * t));
  const rgb = ([r, g, b], alpha = 1) => `rgba(${r},${g},${b},${alpha})`;

  /** Color for value v, at full strength once |v| reaches `scale`. */
  const diverging = (v, scale, alpha = 1) => {
    const t = Math.min(1, Math.abs(v) / (scale || 1));
    return rgb(mix(ZERO, v >= 0 ? POSITIVE : NEGATIVE, t), alpha);
  };

  const maxAbs = (values) => Math.max(1e-9, ...values.map(Math.abs));

  return { diverging, maxAbs, CLASSES, rgb, POSITIVE, NEGATIVE };
})();
