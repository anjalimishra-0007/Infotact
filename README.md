# AeroTwin: Physics-Informed Neural Networks (PINNs)

**Track:** Data Science & Machine Learning (Batch-24.1 — Group 6)  
**Domain:** Industrial Digital Twins & Scientific Machine Learning (SciML)

AeroTwin predicts 3D transient temperature fields $T(x, y, z, t)$ across a twisted NACA-inspired gas turbine blade using a Physics-Informed Neural Network (PyTorch + DeepXDE). Instead of relying on dense CFD datasets, the model enforces the 3D heat equation directly via automatic differentiation over interior collocation points and sparse surface sensor measurements, streaming thermal predictions to a Three.js 3D Digital Twin dashboard.

---

## Implemented Milestones (Weeks 1–2 & Mid-Review)

- **Week 1 — Mathematical Modeling & 3D Scaffolding**
  - `backend/physics/heat_equation.py`: 3D transient heat PDE ($\partial_t T - \alpha \nabla^2 T = 0$), exact reference thermal field, and autograd residual operator.
  - `backend/physics/blade_mesh.py`: Parametric twisted/tapered 3D turbine blade triangle mesh generator with vertex normals.
  - `backend/pinn/model.py`: Smooth `Tanh` PyTorch MLP (`TurbinePINN`) predicting temperature from $(x, y, z, t)$.
  - `frontend/`: React + Vite + Three.js 3D canvas rendering the turbine blade mesh.

- **Week 2 — PINN Architecture & Collocation Sampling**
  - `backend/physics/collocation.py`: Interior, surface boundary, initial-time, and sparse thermocouple sampling across the blade volume.
  - `backend/pinn/loss.py`: Combined physics-informed loss ($\mathcal{L}_{\text{PDE}} + \mathcal{L}_{\text{BC}} + \mathcal{L}_{\text{IC}} + \mathcal{L}_{\text{sensor}}$).
  - `backend/pinn/deepxde_engine.py`: DeepXDE (`pytorch` backend) `TimePDE` formulation of the 3D heat equation.

- **Mid-Review Readiness — Physics Audit & 3D Thermal Heatmap**
  - `backend/pinn/audit.py` & `backend/pinn/trainer.py`: Unseen-point PDE residual audit and convergence tracking.
  - `backend/api/server.py`: FastAPI endpoints (`/api/health`, `/api/mesh`, `/api/field`, `/api/audit`, `/api/retrain`, `/api/inverse`).
  - `frontend/src/components/TurbineCanvas.jsx`: Vertex-colored smooth thermal heatmap + collocation point cloud & sensor markers.

- **Week 3 — Inverse Problem Solving & 10s Time-Series Playback**
  - `backend/pinn/inverse.py`: `InverseTurbinePINN` recovering unknown material thermal diffusivity $\alpha$ from noisy spatio-temporal mock thermocouple readings.
  - `frontend/src/App.jsx` & `frontend/src/components/PhysicsAuditPanel.jsx`: 0–10s Play/Pause/Speed time-series playback controls and live Inverse Discovery convergence panel.

- **Week 4 — Hardware Acceleration, CFD Benchmarks & Thermo-Mechanical Stress**
  - `backend/pinn/accelerator.py`: Device auto-selection (`CUDA` / Apple Silicon `MPS` / `CPU`), bounded-memory batched inference scaling up to `1,000,000` 3D collocation points, and `/api/benchmark` profiling PINN vs. explicit 3D finite-difference CFD.
  - `backend/physics/thermal_stress.py`: Inconel 718 thermo-elastic stress estimator (MPa), autograd spatial gradient norm $\|\nabla T\|$, safety factor, and root-to-tip spanwise stress profile (`/api/thermal-stress`).
  - `backend/pinn/checkpoint.py`: PyTorch model checkpoint persistence (`checkpoints/aerotwin_pinn.pt`) for instant server warm-starts and full-mesh CSV field export (`/api/export-csv`).
  - `backend/pinn/report.py`: Automated model evaluation & audit report generator (`docs/MODEL_EVALUATION_REPORT.md`, `GET /api/report`).
  - `frontend/src/components/BenchmarkChartPanel.jsx` & `frontend/src/App.jsx`: Analytic log-scale PINN vs. 3D CFD latency comparison chart, scaling speedup table, thermo-mechanical stress card, multi-mode 3D heatmap (`Temperature` / `Thermal Stress` / `Error |ΔT|`), CSV/Report export buttons, tabbed sidebar polish, and 3D Auto-Rotate control.

---

## Quick Start

### 1. Backend (PyTorch + DeepXDE + FastAPI)
```bash
pip install -r requirements.txt
pytest -v backend/tests
uvicorn backend.api.server:app --reload --port 8001
```

### 2. Frontend (React + Three.js)
```bash
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173` to inspect the 3D turbine blade thermal heatmap and Mid-Review Physics Audit metrics.
