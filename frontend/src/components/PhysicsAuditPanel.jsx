export default function PhysicsAuditPanel({ auditData, fieldData, isLive }) {
  const audit = auditData?.audit;
  const counts = auditData?.summary?.counts;
  const history = auditData?.lossHistory ?? [];

  return (
    <>
      <div className="card">
        <h2>Thermal Field Readout</h2>
        <div className="metric-grid">
          <div className="metric">
            <div className="metric-label">Peak Temp</div>
            <div className="metric-value">
              {fieldData ? `${fieldData.maxTemp.toFixed(1)} K` : "—"}
            </div>
          </div>
          <div className="metric">
            <div className="metric-label">Mean Temp</div>
            <div className="metric-value">
              {fieldData ? `${fieldData.meanTemp.toFixed(1)} K` : "—"}
            </div>
          </div>
          <div className="metric">
            <div className="metric-label">Surface RMSE</div>
            <div className="metric-value">
              {isLive && fieldData ? `${fieldData.surfaceRmseKelvin} K` : "Fallback"}
            </div>
          </div>
          <div className="metric">
            <div className="metric-label">Sensors Used</div>
            <div className="metric-value">{counts ? counts.sparse_sensors : 24}</div>
          </div>
        </div>
      </div>

      <div className="card">
        <h2>Mid-Review Physics Audit</h2>
        {audit ? (
          <div className="metric-grid">
            <div className="metric">
              <div className="metric-label">Audit Status</div>
              <div
                className="metric-value"
                style={{ color: audit.passed ? "#4ade80" : "#f87171" }}
              >
                {audit.passed ? "PASSED" : "CHECK"}
              </div>
            </div>
            <div className="metric">
              <div className="metric-label">Unseen Points</div>
              <div className="metric-value">{audit.n_unseen_points}</div>
            </div>
            <div className="metric">
              <div className="metric-label">PDE Residual RMSE</div>
              <div className="metric-value">{audit.normalized_pde_rmse}</div>
            </div>
            <div className="metric">
              <div className="metric-label">Relative L2 Error</div>
              <div className="metric-value">{audit.relative_l2_error_pct}%</div>
            </div>
          </div>
        ) : (
          <div style={{ fontSize: 12, color: "#94a3b8" }}>
            Start the FastAPI backend (`uvicorn backend.api.server:app`) to stream live
            PyTorch PINN residuals and Physics Audit metrics.
          </div>
        )}
      </div>

      {history.length > 1 && (
        <div className="card">
          <h2>PINN Loss Convergence</h2>
          <LossMiniChart history={history} />
          <div style={{ fontSize: 11, color: "#94a3b8", marginTop: 6 }}>
            Epoch 1: {history[0].total.toFixed(4)} → Epoch {history[history.length - 1].epoch}:{" "}
            {history[history.length - 1].total.toFixed(4)}
          </div>
        </div>
      )}
    </>
  );
}

function LossMiniChart({ history }) {
  const w = 300;
  const h = 72;
  const vals = history.map((d) => Math.log10(Math.max(d.total, 1e-6)));
  const minV = Math.min(...vals);
  const maxV = Math.max(...vals, minV + 1e-3);

  const pts = vals
    .map((v, idx) => {
      const x = (idx / Math.max(vals.length - 1, 1)) * w;
      const y = h - ((v - minV) / (maxV - minV)) * (h - 10) - 5;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");

  return (
    <svg viewBox={`0 0 ${w} ${h}`} style={{ width: "100%", height: 72 }}>
      <polyline fill="none" stroke="#38bdf8" strokeWidth="2" points={pts} />
    </svg>
  );
}
