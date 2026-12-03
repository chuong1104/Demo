export function computeEllipsePolygon(
  mean: [number, number],
  cov: [[number, number], [number, number]],
  nStd = 2.0,
  steps = 72
): [number, number][] {
  const [[a, b], [, d]] = cov;
  const tr = a + d;
  const det = a * d - b * b;
  const disc = Math.sqrt(Math.max(0, (tr * tr) / 4 - det));
  const l1 = Math.max(0, tr / 2 + disc);
  const l2 = Math.max(0, tr / 2 - disc);
  const theta = Math.abs(b) < 1e-12 ? (a >= d ? 0 : Math.PI / 2) : Math.atan2(l1 - a, b);

  const rx = nStd * Math.sqrt(l1);
  const ry = nStd * Math.sqrt(l2);
  const cosT = Math.cos(theta);
  const sinT = Math.sin(theta);

  const pts: [number, number][] = [];
  for (let i = 0; i <= steps; i++) {
    const t = (2 * Math.PI * i) / steps;
    const x = rx * Math.cos(t);
    const y = ry * Math.sin(t);
    pts.push([mean[0] + x * cosT - y * sinT, mean[1] + x * sinT + y * cosT]);
  }
  return pts;
}

