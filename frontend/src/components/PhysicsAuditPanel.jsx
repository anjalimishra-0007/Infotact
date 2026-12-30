export default function PhysicsAuditPanel({
  auditData,
  fieldData,
  inverseData,
  stressData,
  isLive,
  runningInverse,
  onRunInverse,
}) {
  const audit = auditData?.audit;
  const counts = auditData?.summary?.counts;
  const history = auditData?.lossHistory ?? [];
  const alphaHistory = inverseData?.alpha_history ?? [];
  const spanBands = stressData?.spanwise_profile ?? [];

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

      {stressData && (
        <div className="card">
          <h2>Thermo-Mechanical Stress ({stressData.material})</h2>
          <div className="metric-grid">
            <div className="metric">
              <div className="metric-label">Peak Stress</div>
              <div className="metric-value">{stressData.peak_stress_mpa} MPa</div>
            </div>
            <div className="metric">
              <div className="metric-label">Safety Factor</div>
              <div
                className="metric-value"
                style={{ color: stressData.safety_factor >= 1.5 ? "#4ade80" : "#facc15" }}
              >
                {stressData.safety_factor}x
              </div>
            </div>
            <div className="metric">
              <div className="metric-label">Peak |∇T|</div>
              <div className="metric-value">{stressData.peak_gradient_k_per_unit} K/u</div>
            </div>
            <div className="metric">
              <div className="metric-label">Mean Stress</div>
              <div className="metric-value">{stressData.mean_stress_mpa} MPa</div>
            </div>
          </div>
          {spanBands.length > 1 && (
            <div style={{ marginTop: 10 }}>
              <SpanwiseStressChart bands={spanBands} />
              <div style={{ fontSize: 11, color: "#94a3b8", marginTop: 4 }}>
                Root (z=0) → Tip (z=1) mean thermal stress profile
              </div>
            </div>
          )}
        </div>
      )}

      <div className="card">
        <h2>Week 3 — Inverse Discovery (α)</h2>
        {inverseData ? (
          <>
            <div className="metric-grid">
              <div className="metric">
                <div className="metric-label">Initial Guess α₀</div>
                <div className="metric-value">{inverseData.initial_alpha.toFixed(4)}</div>
              </div>
              <div className="metric">
                <div className="metric-label">Discovered α</div>
                <div
                  className="metric-value"
                  style={{ color: inverseData.converged ? "#4ade80" : "#facc15" }}
                >
                  {inverseData.discovered_alpha.toFixed(4)}
                </div>
              </div>
              <div className="metric">
                <div className="metric-label">True α</div>
                <div className="metric-value">{inverseData.true_alpha.toFixed(4)}</div>
              </div>
              <div className="metric">
                <div className="metric-label">Discovery Error</div>
                <div className="metric-value">{inverseData.relative_error_pct}%</div>
              </div>
            </div>
            {alphaHistory.length > 1 && (
              <div style={{ marginTop: 10 }}>
                <AlphaMiniChart history={alphaHistory} trueAlpha={inverseData.true_alpha} />
                <div style={{ fontSize: 11, color: "#94a3b8", marginTop: 4 }}>
                  Recovered from {inverseData.n_mock_sensors} noisy probes (±
                  {inverseData.noise_std_kelvin} K)
                </div>
              </div>
            )}
            <div style={{ marginTop: 10 }}>
              <button
                className="primary-btn"
                disabled={!isLive || runningInverse}
                onClick={onRunInverse}
              >
                {runningInverse ? "Running Inverse PINN..." : "Re-run Inverse Discovery"}
              </button>
            </div>
          </>
        ) : (
          <div style={{ fontSize: 12, color: "#94a3b8" }}>
            Connect FastAPI backend to discover unknown thermal diffusivity α from mock
            thermocouple time-series data.
          </div>
        )}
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

function AlphaMiniChart({ history, trueAlpha }) {
  const w = 300;
  const h = 68;
  const alphas = history.map((d) => d.alpha);
  const minA = Math.min(...alphas, trueAlpha) * 0.9;
  const maxA = Math.max(...alphas, trueAlpha) * 1.1;

  const toY = (val) => h - ((val - minA) / Math.max(maxA - minA, 1e-6)) * (h - 10) - 5;
  const pts = alphas
    .map((a, idx) => {
      const x = (idx / Math.max(alphas.length - 1, 1)) * w;
      return `${x.toFixed(1)},${toY(a).toFixed(1)}`;
    })
    .join(" ");

  const refY = toY(trueAlpha).toFixed(1);

  return (
    <svg viewBox={`0 0 ${w} ${h}`} style={{ width: "100%", height: 68 }}>
      <line
        x1="0"
        y1={refY}
        x2={w}
        y2={refY}
        stroke="#4ade80"
        strokeDasharray="4 4"
        strokeWidth="1.2"
      />
      <polyline fill="none" stroke="#facc15" strokeWidth="2" points={pts} />
    </svg>
  );
}

function SpanwiseStressChart({ bands }) {
  const w = 300;
  const h = 64;
  const stresses = bands.map((b) => b.mean_stress_mpa);
  const minS = Math.min(...stresses) * 0.9;
  const maxS = Math.max(...stresses, minS + 1);

  const pts = stresses
    .map((s, idx) => {
      const x = (idx / Math.max(stresses.length - 1, 1)) * w;
      const y = h - ((s - minS) / Math.max(maxS - minS, 1e-6)) * (h - 12) - 6;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");

  return (
    <svg viewBox={`0 0 ${w} ${h}`} style={{ width: "100%", height: 64 }}>
      <polyline fill="none" stroke="#fb7185" strokeWidth="2" points={pts} />
    </svg>
  );
}
