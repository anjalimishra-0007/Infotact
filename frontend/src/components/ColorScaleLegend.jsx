export default function ColorScaleLegend({ minTemp, maxTemp }) {
  const minVal = Math.round(minTemp ?? 650);
  const midVal = Math.round(((minTemp ?? 650) + (maxTemp ?? 1250)) / 2);
  const maxVal = Math.round(maxTemp ?? 1250);

  return (
    <div className="legend-card">
      <div style={{ fontSize: 12, fontWeight: 600 }}>Blade Surface Temperature (K)</div>
      <div className="legend-bar" />
      <div className="legend-labels">
        <span>{minVal} K</span>
        <span>{midVal} K</span>
        <span>{maxVal} K</span>
      </div>
    </div>
  );
}
