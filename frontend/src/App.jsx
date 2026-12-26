import { useEffect, useState } from "react";
import ColorScaleLegend from "./components/ColorScaleLegend";
import PhysicsAuditPanel from "./components/PhysicsAuditPanel";
import TurbineCanvas from "./components/TurbineCanvas";
import { evaluateFallbackField, generateFallbackMesh } from "./utils/fallbackField";

export default function App() {
  const [meshData, setMeshData] = useState(null);
  const [fieldData, setFieldData] = useState(null);
  const [auditData, setAuditData] = useState(null);
  const [isLive, setIsLive] = useState(false);
  const [timeValue, setTimeValue] = useState(0.5);
  const [showWireframe, setShowWireframe] = useState(false);
  const [showCollocation, setShowCollocation] = useState(true);
  const [showSensors, setShowSensors] = useState(true);
  const [retraining, setRetraining] = useState(false);

  useEffect(() => {
    let cancelled = false;
    async function loadInitial() {
      try {
        const [meshRes, auditRes] = await Promise.all([
          fetch("/api/mesh"),
          fetch("/api/audit"),
        ]);
        if (!meshRes.ok || !auditRes.ok) throw new Error("Backend unavailable");
        const [mesh, audit] = await Promise.all([meshRes.json(), auditRes.json()]);
        if (cancelled) return;
        setMeshData(mesh);
        setAuditData(audit);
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

  useEffect(() => {
    if (!meshData) return;
    if (!isLive) {
      setFieldData(evaluateFallbackField(meshData.vertices, timeValue));
      return;
    }

    let cancelled = false;
    async function loadField() {
      try {
        const res = await fetch(`/api/field?t=${timeValue.toFixed(2)}`);
        if (!res.ok) return;
        const data = await res.json();
        if (!cancelled) setFieldData(data);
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
        </div>

        <TurbineCanvas
          meshData={meshData}
          fieldData={fieldData}
          showWireframe={showWireframe}
          showCollocation={showCollocation}
          showSensors={showSensors}
        />

        <ColorScaleLegend minTemp={fieldData?.minTemp} maxTemp={fieldData?.maxTemp} />
      </main>

      <aside className="sidebar">
        <div className="card">
          <h2>Simulation Controls</h2>
          <div className="slider-row">
            <div style={{ display: "flex", justifyContent: "space-between", fontSize: 12 }}>
              <span>Normalized Time (t)</span>
              <strong>{timeValue.toFixed(2)}</strong>
            </div>
            <input
              type="range"
              min="0"
              max="1"
              step="0.02"
              value={timeValue}
              onChange={(e) => setTimeValue(parseFloat(e.target.value))}
            />
          </div>
          <div style={{ marginTop: 12 }}>
            <button
              className="primary-btn"
              disabled={!isLive || retraining}
              onClick={handleRetrain}
            >
              {retraining ? "Retraining PINN..." : "Retrain PINN & Run Physics Audit"}
            </button>
          </div>
        </div>

        <PhysicsAuditPanel auditData={auditData} fieldData={fieldData} isLive={isLive} />
      </aside>
    </div>
  );
}
