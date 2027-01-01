/**
 * Local fallback turbine blade mesh + physics-consistent thermal field used only when
 * the FastAPI PINN backend is not running locally. Mirrors backend/physics/blade_mesh.py.
 */
function nacaHalfThickness(s, maxThickness) {
  const sc = Math.min(1, Math.max(0, s));
  return (
    5.0 *
    maxThickness *
    (0.2969 * Math.sqrt(sc) -
      0.126 * sc -
      0.3516 * sc ** 2 +
      0.2843 * sc ** 3 -
      0.1036 * sc ** 4)
  );
}

export function generateFallbackMesh(nSpan = 28, nChord = 32) {
  const vertices = [];
  const faces = [];

  for (let i = 0; i < nSpan; i++) {
    const z = i / (nSpan - 1);
    const taper = 1.0 - 0.32 * z;
    const chord = 0.52 * taper;
    const twist = (26.0 * z * Math.PI) / 180.0;
    const cosTw = Math.cos(twist);
    const sinTw = Math.sin(twist);

    for (let j = 0; j < nChord; j++) {
      const theta = (2.0 * Math.PI * j) / nChord;
      const s = 0.5 * (1.0 - Math.cos(theta));
      const sign = theta <= Math.PI ? 1.0 : -1.0;
      const camber = 0.055 * (1.0 - 0.3 * z) * Math.sin(Math.PI * s);
      const halfT = nacaHalfThickness(s, 0.16 * taper);

      const xLocal = (s - 0.45) * chord;
      const yLocal = camber + sign * halfT * chord;

      vertices.push(xLocal * cosTw - yLocal * sinTw, xLocal * sinTw + yLocal * cosTw, z);
    }
  }

  for (let i = 0; i < nSpan - 1; i++) {
    const rowA = i * nChord;
    const rowB = (i + 1) * nChord;
    for (let j = 0; j < nChord; j++) {
      const jNext = (j + 1) % nChord;
      faces.push(rowA + j, rowB + j, rowB + jNext);
      faces.push(rowA + j, rowB + jNext, rowA + jNext);
    }
  }

  const collocationPoints = [];
  for (let k = 0; k < 220; k++) {
    const z = ((k * 73) % 100) / 100;
    const s = ((k * 37) % 90) / 100 + 0.05;
    const taper = 1.0 - 0.32 * z;
    const chord = 0.52 * taper;
    const twist = (26.0 * z * Math.PI) / 180.0;
    const xL = (s - 0.45) * chord;
    const yL = 0.04 * Math.sin(Math.PI * s);
    collocationPoints.push(
      xL * Math.cos(twist) - yL * Math.sin(twist),
      xL * Math.sin(twist) + yL * Math.cos(twist),
      z
    );
  }

  const sensorPoints = [];
  for (let k = 0; k < 24; k++) {
    const idx = Math.floor((k * vertices.length) / (3 * 24)) * 3;
    sensorPoints.push(vertices[idx], vertices[idx + 1], vertices[idx + 2]);
  }

  return {
    vertices,
    faces,
    vertexCount: vertices.length / 3,
    faceCount: faces.length / 3,
    collocationPoints,
    sensorPoints,
  };
}

export function evaluateFallbackField(vertices, t = 0.5) {
  const alpha = 0.08;
  const temps = [];
  const stresses = [];
  const errors = [];
  let minTemp = Infinity;
  let maxTemp = -Infinity;
  let minStress = Infinity;
  let maxStress = -Infinity;
  let sum = 0;

  const kx1 = Math.PI * 1.5;
  const ky1 = Math.PI * 2.0;
  const kz1 = Math.PI * 1.0;
  const d1 = Math.exp(-alpha * (kx1 ** 2 + ky1 ** 2 + kz1 ** 2) * t);
  const thermoCoeff = (0.35 * 200000 * 13e-6) / 0.7;

  for (let i = 0; i < vertices.length; i += 3) {
    const x = vertices[i];
    const y = vertices[i + 1];
    const z = vertices[i + 2];
    const steady = 0.15 + 0.55 * z - 0.45 * x - 0.35 * x * z;
    const mode1 = 0.35 * d1 * Math.cos(kx1 * x) * Math.cos(ky1 * y) * Math.sin(kz1 * (z + 0.25));
    const norm = Math.min(1.15, Math.max(0.0, steady + mode1));
    const temp = 650 + 600 * norm;
    const stress = thermoCoeff * Math.abs(temp - 650);
    temps.push(temp);
    stresses.push(stress);
    errors.push(0);
    if (temp < minTemp) minTemp = temp;
    if (temp > maxTemp) maxTemp = temp;
    if (stress < minStress) minStress = stress;
    if (stress > maxStress) maxStress = stress;
    sum += temp;
  }

  return {
    time: t,
    temperatures: temps,
    stresses,
    errors,
    minTemp,
    maxTemp,
    meanTemp: sum / Math.max(temps.length, 1),
    minStress,
    maxStress,
    maxError: 0,
    surfaceRmseKelvin: 0,
  };
}
