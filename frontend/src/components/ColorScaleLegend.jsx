const MODE_META = {
  temperature: { title: "Blade Surface Temperature (K)", unit: "K" },
  stress: { title: "Inconel 718 Thermal Stress (MPa)", unit: "MPa" },
  error: { title: "PINN Residual Error |ΔT| (K)", unit: "K" },
};

export default function ColorScaleLegend({ fieldData, colorMode = "temperature" }) {
  const meta = MODE_META[colorMode] ?? MODE_META.temperature;

  let minRaw = fieldData?.minTemp ?? 650;
  let maxRaw = fieldData?.maxTemp ?? 1250;
  if (colorMode === "stress") {
    minRaw = fieldData?.minStress ?? 0;
    maxRaw = fieldData?.maxStress ?? 600;
  } else if (colorMode === "error") {
    minRaw = 0;
    maxRaw = fieldData?.maxError ?? 50;
  }

  const minVal = Math.round(minRaw);
  const midVal = Math.round((minRaw + maxRaw) / 2);
  const maxVal = Math.round(maxRaw);

  return (
    <div className="legend-card">
      <div style={{ fontSize: 12, fontWeight: 600 }}>{meta.title}</div>
      <div className="legend-bar" />
      <div className="legend-labels">
        <span>
          {minVal} {meta.unit}
        </span>
        <span>
          {midVal} {meta.unit}
        </span>
        <span>
          {maxVal} {meta.unit}
        </span>
      </div>
    </div>
  );
}
