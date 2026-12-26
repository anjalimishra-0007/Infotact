/**
 * Maps scalar temperature values to RGB triplets [0..1] along a scientific thermal gradient:
 * Blue (cooled root) -> Cyan -> Green -> Amber -> Red -> Incandescent Yellow (hot leading edge/tip).
 */
const STOPS = [
  { t: 0.0, rgb: [0.11, 0.31, 0.85] },
  { t: 0.28, rgb: [0.02, 0.71, 0.83] },
  { t: 0.5, rgb: [0.13, 0.77, 0.37] },
  { t: 0.75, rgb: [0.96, 0.62, 0.04] },
  { t: 0.92, rgb: [0.94, 0.27, 0.27] },
  { t: 1.0, rgb: [0.99, 0.94, 0.54] },
];

export function temperatureToRgb(value, minTemp, maxTemp) {
  const span = Math.max(maxTemp - minTemp, 1e-5);
  const norm = Math.min(1, Math.max(0, (value - minTemp) / span));

  for (let i = 0; i < STOPS.length - 1; i++) {
    const a = STOPS[i];
    const b = STOPS[i + 1];
    if (norm >= a.t && norm <= b.t) {
      const local = (norm - a.t) / Math.max(b.t - a.t, 1e-6);
      return [
        a.rgb[0] + local * (b.rgb[0] - a.rgb[0]),
        a.rgb[1] + local * (b.rgb[1] - a.rgb[1]),
        a.rgb[2] + local * (b.rgb[2] - a.rgb[2]),
      ];
    }
  }
  return STOPS[STOPS.length - 1].rgb;
}
