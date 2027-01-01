import { useEffect, useState } from "react";
import BenchmarkChartPanel from "./components/BenchmarkChartPanel";
import ColorScaleLegend from "./components/ColorScaleLegend";
import PhysicsAuditPanel from "./components/PhysicsAuditPanel";
import TurbineCanvas from "./components/TurbineCanvas";
import { evaluateFallbackField, generateFallbackMesh } from "./utils/fallbackField";

const WINDOW_SECONDS = 10.0;

export default function App() {
  const [meshData, setMeshData] = useState(null);
  const [fieldData, setFieldData] = useState(null);
  const [auditData, setAuditData] = useState(null);
  const [inverseData, setInverseData] = useState(null);
  const [benchmarkData, setBenchmarkData] = useState(null);
  const [stressData, setStressData] = useState(null);
  const [isLive, setIsLive] = useState(false);

  // Normalized time t in [0, 1] maps linearly to a 10-second thermal propagation window
  const [timeValue, setTimeValue] = useState(0.5);
  const [isPlaying, setIsPlaying] = useState(false);
  const [playbackSpeed, setPlaybackSpeed] = useState(1.0);

  const [activeTab, setActiveTab] = useState("simulation");
  const [colorMode, setColorMode] = useState("temperature");
  const [showWireframe, setShowWireframe] = useState(false);
  const [showCollocation, setShowCollocation] = useState(true);
  const [showSensors, setShowSensors] = useState(true);
  const [autoRotate, setAutoRotate] = useState(false);

  const [retraining, setRetraining] = useState(false);
  const [runningInverse, setRunningInverse] = useState(false);
  const [runningBenchmark, setRunningBenchmark] = useState(false);

  useEffect(() => {
    let cancelled = false;
    async function loadInitial() {
      try {
        const [meshRes, auditRes, inverseRes, benchRes] = await Promise.all([
          fetch("/api/mesh"),
          fetch("/api/audit"),
          fetch("/api/inverse"),
          fetch("/api/benchmark"),
        ]);
        if (!meshRes.ok || !auditRes.ok) throw new Error("Backend unavailable");
        const [mesh, audit, inverse, bench] = await Promise.all([
          meshRes.json(),
          auditRes.json(),
          inverseRes.ok ? inverseRes.json() : Promise.resolve(null),
          benchRes.ok ? benchRes.json() : Promise.resolve(null),
        ]);
        if (cancelled) return;
        setMeshData(mesh);
        setAuditData(audit);
        setInverseData(inverse);
        setBenchmarkData(bench);
        setIsLive(true);
      } catch {
        if (cancelled) return;
        const fallbackMesh = generateFallbackMesh();
        setMeshData(fallbackMesh);
        setFieldData(evaluateFallbackField(fallbackMesh.vertices, timeValue));
        setIsLive(false);
      }
    }
    loadInitial();
    return () => {
      cancelled = true;
    };
  }, []);

  // 10-second time-series playback loop
  useEffect(() => {
    if (!isPlaying) return;
    const stepMs = 80;
    const timer = setInterval(() => {
      setTimeValue((prev) => {
        const next = prev + (stepMs / 1000 / WINDOW_SECONDS) * playbackSpeed;
        return next > 1.0 ? 0.0 : next;
      });
    }, stepMs);
    return () => clearInterval(timer);
  }, [isPlaying, playbackSpeed]);

  useEffect(() => {
    if (!meshData) return;
    if (!isLive) {
      setFieldData(evaluateFallbackField(meshData.vertices, timeValue));
      return;
    }

    let cancelled = false;
    async function loadField() {
      try {
        const [fieldRes, stressRes] = await Promise.all([
          fetch(`/api/field?t=${timeValue.toFixed(2)}`),
          fetch(`/api/thermal-stress?t=${timeValue.toFixed(2)}`),
        ]);
        if (cancelled) return;
        if (fieldRes.ok) setFieldData(await fieldRes.json());
        if (stressRes.ok) setStressData(await stressRes.json());
      } catch {
        // Keep last rendered field if request is interrupted
      }
    }
    loadField();
    return () => {
      cancelled = true;
    };
  }, [meshData, isLive, timeValue]);

  async function handleRetrain() {
    if (!isLive || retraining) return;
    setRetraining(true);
    try {
      await fetch("/api/retrain?epochs=220", { method: "POST" });
      const [auditRes, fieldRes] = await Promise.all([
        fetch("/api/audit"),
        fetch(`/api/field?t=${timeValue.toFixed(2)}`),
      ]);
      if (auditRes.ok) setAuditData(await auditRes.json());
      if (fieldRes.ok) setFieldData(await fieldRes.json());
    } finally {
      setRetraining(false);
    }
  }

  async function handleRunInverse() {
    if (!isLive || runningInverse) return;
    setRunningInverse(true);
    try {
      const res = await fetch("/api/inverse/run?initial_alpha=0.03&epochs=280", {
        method: "POST",
      });
      if (res.ok) setInverseData(await res.json());
    } finally {
      setRunningInverse(false);
    }
  }

  async function handleRunBenchmark() {
    if (!isLive || runningBenchmark) return;
    setRunningBenchmark(true);
    try {
      const res = await fetch("/api/benchmark/run", { method: "POST" });
      if (res.ok) setBenchmarkData(await res.json());
    } finally {
      setRunningBenchmark(false);
    }
  }

  const seconds = (timeValue * WINDOW_SECONDS).toFixed(1);

  return (
    <div className="layout">
      <header className="topbar">
        <div className="brand">
          <div>
            <h1>AeroTwin — Turbine Blade PINN Digital Twin</h1>
            <span>3D Heat Equation PDE • PyTorch & DeepXDE • Three.js Heatmap</span>
          </div>
        </div>
        <div className={`badge ${isLive ? "live" : "offline"}`}>
          {isLive ? "Connected to PINN Backend" : "Preview Mode (Start FastAPI for Live PINN)"}
        </div>
      </header>

      <main className="viewport">
        <div className="viewport-overlay">
          <button
            className={`toggle-btn ${showWireframe ? "active" : ""}`}
            onClick={() => setShowWireframe((v) => !v)}
          >
            Wireframe
          </button>
          <button
            className={`toggle-btn ${showCollocation ? "active" : ""}`}
            onClick={() => setShowCollocation((v) => !v)}
          >
            Collocation Points
          </button>
          <button
            className={`toggle-btn ${showSensors ? "active" : ""}`}
            onClick={() => setShowSensors((v) => !v)}
          >
            Thermocouple Sensors
          </button>
          <button
            className={`toggle-btn ${autoRotate ? "active" : ""}`}
            onClick={() => setAutoRotate((v) => !v)}
          >
            Auto-Rotate
          </button>
          <select
            className="speed-select"
            value={colorMode}
            onChange={(e) => setColorMode(e.target.value)}
            aria-label="Surface field color mode"
          >
            <option value="temperature">Field: Temperature (K)</option>
            <option value="stress">Field: Thermal Stress (MPa)</option>
            <option value="error">Field: Error |ΔT| (K)</option>
          </select>
        </div>

        <TurbineCanvas
          meshData={meshData}
          fieldData={fieldData}
          colorMode={colorMode}
          showWireframe={showWireframe}
          showCollocation={showCollocation}
          showSensors={showSensors}
          autoRotate={autoRotate}
        />

        <ColorScaleLegend fieldData={fieldData} colorMode={colorMode} />
      </main>

      <aside className="sidebar">
        <div className="tab-bar">
          <button
            className={`tab-btn ${activeTab === "simulation" ? "active" : ""}`}
            onClick={() => setActiveTab("simulation")}
          >
            Simulation & Audit
          </button>
          <button
            className={`tab-btn ${activeTab === "benchmark" ? "active" : ""}`}
            onClick={() => setActiveTab("benchmark")}
          >
            CFD Benchmarks
          </button>
        </div>

        {activeTab === "simulation" ? (
          <>
            <div className="card">
              <h2>Time-Series Playback (0–10s)</h2>
              <div className="slider-row">
                <div style={{ display: "flex", justifyContent: "space-between", fontSize: 12 }}>
                  <span>Elapsed Simulation Time</span>
                  <strong>
                    {seconds}s / {WINDOW_SECONDS.toFixed(0)}s (t={timeValue.toFixed(2)})
                  </strong>
                </div>
                <input
                  type="range"
                  min="0"
                  max="1"
                  step="0.02"
                  value={timeValue}
                  onChange={(e) => {
                    setIsPlaying(false);
                    setTimeValue(parseFloat(e.target.value));
                  }}
                />
              </div>

              <div className="playback-row">
                <button
                  className={`toggle-btn ${isPlaying ? "active" : ""}`}
                  onClick={() => setIsPlaying((p) => !p)}
                >
                  {isPlaying ? "Pause" : "Play 10s"}
                </button>
                <button
                  className="toggle-btn"
                  onClick={() => {
                    setIsPlaying(false);
                    setTimeValue(0.0);
                  }}
                >
                  Reset
                </button>
                <select
                  className="speed-select"
                  value={playbackSpeed}
                  onChange={(e) => setPlaybackSpeed(parseFloat(e.target.value))}
                  aria-label="Playback speed"
                >
                  <option value={0.5}>0.5x</option>
                  <option value={1}>1x</option>
                  <option value={2}>2x</option>
                </select>
              </div>

              <div style={{ marginTop: 12, display: "flex", gap: 8 }}>
                <button
                  className="primary-btn"
                  disabled={!isLive || retraining}
                  onClick={handleRetrain}
                >
                  {retraining ? "Retraining PINN..." : "Retrain PINN"}
                </button>
                <a
                  className="toggle-btn"
                  href={isLive ? `/api/export-csv?t=${timeValue.toFixed(2)}` : undefined}
                  download={`aerotwin_field_t${timeValue.toFixed(2)}.csv`}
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
                  Export CSV
                </a>
              </div>
            </div>

            <PhysicsAuditPanel
              auditData={auditData}
              fieldData={fieldData}
              inverseData={inverseData}
              stressData={stressData}
              isLive={isLive}
              runningInverse={runningInverse}
              onRunInverse={handleRunInverse}
            />
          </>
        ) : (
          <BenchmarkChartPanel
            benchmarkData={benchmarkData}
            isLive={isLive}
            runningBenchmark={runningBenchmark}
            onRunBenchmark={handleRunBenchmark}
          />
        )}
      </aside>
    </div>
  );
}
