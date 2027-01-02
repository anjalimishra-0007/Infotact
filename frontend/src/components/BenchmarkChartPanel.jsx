export default function BenchmarkChartPanel({
  benchmarkData,
  isLive,
  runningBenchmark,
  onRunBenchmark,
}) {
  const rows = benchmarkData?.benchmarks ?? [];
  const peakRow = rows[rows.length - 1];

  return (
    <>
      <div className="card">
        <h2>Week 4 — Accelerator Profile</h2>
        {benchmarkData ? (
          <>
            <div className="metric-grid">
              <div className="metric">
                <div className="metric-label">Device</div>
                <div className="metric-value" style={{ color: "#38bdf8" }}>
                  {benchmarkData.accelerator_name}
                </div>
              </div>
              <div className="metric">
                <div className="metric-label">Peak Speedup</div>
                <div className="metric-value" style={{ color: "#4ade80" }}>
                  {peakRow ? `${peakRow.speedup_vs_cfd}x` : "—"}
                </div>
              </div>
              <div className="metric">
                <div className="metric-label">1M PINN Time</div>
                <div className="metric-value">
                  {peakRow ? `${peakRow.pinn_accel_ms.toFixed(1)} ms` : "—"}
                </div>
              </div>
              <div className="metric">
                <div className="metric-label">Throughput</div>
                <div className="metric-value">
                  {peakRow
                    ? `${(peakRow.throughput_pts_per_sec / 1e6).toFixed(2)}M/s`
                    : "—"}
                </div>
              </div>
            </div>
            <div style={{ marginTop: 10, display: "flex", gap: 8 }}>
              <button
                className="primary-btn"
                disabled={!isLive || runningBenchmark}
                onClick={onRunBenchmark}
              >
                {runningBenchmark ? "Benchmarking 1M..." : "Re-run Benchmark"}
              </button>
              <a
                className="toggle-btn"
                href={isLive ? "/api/report?download=true" : undefined}
                download="AeroTwin_Evaluation_Report.md"
                style={{
                  display: "inline-flex",
                  alignItems: "center",
                  justifyContent: "center",
                  textDecoration: "none",
                  whiteSpace: "nowrap",
                  opacity: isLive ? 1 : 0.5,
                  pointerEvents: isLive ? "auto" : "none",
                }}
              >
                Export Report
              </a>
            </div>
          </>
        ) : (
          <div style={{ fontSize: 12, color: "#94a3b8" }}>
            Connect the FastAPI backend to run live CPU vs. GPU/MPS vs. 3D CFD latency
            benchmarks up to 1,000,000 collocation points.
          </div>
        )}
      </div>

      {rows.length > 0 && (
        <div className="card">
          <h2>PINN vs. Traditional CFD Latency (Log10 ms)</h2>
          <LatencyComparisonChart rows={rows} />
          <div className="legend-row">
            <span>
              <i style={{ background: "#4ade80" }} /> PINN ({benchmarkData.accelerator_name})
            </span>
            <span>
              <i style={{ background: "#38bdf8" }} /> PINN (CPU)
            </span>
            <span>
              <i style={{ background: "#f97316" }} /> 3D CFD ({benchmarkData.cfd_timesteps_assumed}{" "}
              steps)
            </span>
          </div>
        </div>
      )}

      {rows.length > 0 && (
        <div className="card">
          <h2>Scaling Breakdown</h2>
          <table className="bench-table">
            <thead>
              <tr>
                <th>Points</th>
                <th>GPU/MPS</th>
                <th>CPU</th>
                <th>CFD Est.</th>
                <th>Speedup</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((row) => (
                <tr key={row.n_points}>
                  <td>{formatPoints(row.n_points)}</td>
                  <td>{row.pinn_accel_ms.toFixed(1)} ms</td>
                  <td>{row.pinn_cpu_ms.toFixed(1)} ms</td>
                  <td>{row.cfd_estimated_ms.toFixed(1)} ms</td>
                  <td style={{ color: "#4ade80", fontWeight: 600 }}>
                    {row.speedup_vs_cfd}x
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </>
  );
}

function formatPoints(n) {
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(0)}M`;
  return `${(n / 1_000).toFixed(0)}k`;
}

function LatencyComparisonChart({ rows }) {
  const width = 310;
  const height = 148;
  const padBottom = 22;
  const chartH = height - padBottom - 8;

  const allVals = rows.flatMap((r) => [
    r.pinn_accel_ms,
    r.pinn_cpu_ms,
    r.cfd_estimated_ms,
  ]);
  const maxLog = Math.log10(Math.max(...allVals, 10));
  const minLog = Math.min(0, Math.log10(Math.min(...allVals, 1)));
  const span = Math.max(maxLog - minLog, 1e-3);

  const barH = (ms) => {
    const norm = (Math.log10(Math.max(ms, 1)) - minLog) / span;
    return Math.max(4, norm * chartH);
  };

  const groupW = width / rows.length;
  const barW = 13;

  return (
    <svg viewBox={`0 0 ${width} ${height}`} style={{ width: "100%", height: 148 }}>
      {rows.map((r, idx) => {
        const cx = idx * groupW + groupW / 2;
        const hAccel = barH(r.pinn_accel_ms);
        const hCpu = barH(r.pinn_cpu_ms);
        const hCfd = barH(r.cfd_estimated_ms);
        const baseY = height - padBottom;

        return (
          <g key={r.n_points}>
            <rect
              x={cx - barW * 1.65}
              y={baseY - hAccel}
              width={barW}
              height={hAccel}
              rx="2"
              fill="#4ade80"
            />
            <rect
              x={cx - barW * 0.5}
              y={baseY - hCpu}
              width={barW}
              height={hCpu}
              rx="2"
              fill="#38bdf8"
            />
            <rect
              x={cx + barW * 0.65}
              y={baseY - hCfd}
              width={barW}
              height={hCfd}
              rx="2"
              fill="#f97316"
            />
            <text
              x={cx}
              y={height - 6}
              textAnchor="middle"
              fill="#94a3b8"
              fontSize="10"
            >
              {formatPoints(r.n_points)}
            </text>
          </g>
        );
      })}
    </svg>
  );
}
