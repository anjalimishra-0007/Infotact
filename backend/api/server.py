"""FastAPI backend serving the 3D turbine mesh, PINN thermal field, and Mid-Review audit."""

from dataclasses import asdict
from functools import lru_cache
from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
import numpy as np

from backend.physics.blade_mesh import BladeMesh, generate_turbine_blade_mesh
from backend.physics.heat_equation import ThermalConfig, reference_temperature_np
from backend.physics.thermal_stress import (
    compute_thermal_stress_report,
    compute_thermoelastic_stress_mpa,
)
from backend.pinn.accelerator import AccelerationReport, run_acceleration_benchmark
from backend.pinn.checkpoint import (
    DEFAULT_CHECKPOINT_PATH,
    export_field_csv,
    load_pinn_checkpoint,
    save_pinn_checkpoint,
)
from backend.pinn.inverse import InverseDiscoveryResult, run_inverse_discovery
from backend.pinn.report import build_evaluation_payload
from backend.pinn.trainer import TrainingResult, predict_mesh_temperatures, train_turbine_pinn

app = FastAPI(
    title="AeroTwin PINN Digital Twin API",
    description="Physics-Informed Neural Network thermal solver for 3D turbine blades.",
    version="0.2.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@lru_cache(maxsize=1)
def get_blade_mesh() -> BladeMesh:
    return generate_turbine_blade_mesh(n_span=34, n_chord=36)


@lru_cache(maxsize=1)
def get_training_result() -> TrainingResult:
    cached = load_pinn_checkpoint(DEFAULT_CHECKPOINT_PATH)
    if cached is not None:
        return cached
    result = train_turbine_pinn(epochs=220)
    save_pinn_checkpoint(result, DEFAULT_CHECKPOINT_PATH)
    return result


@lru_cache(maxsize=1)
def get_inverse_result() -> InverseDiscoveryResult:
    return run_inverse_discovery(epochs=280)


@lru_cache(maxsize=1)
def get_benchmark_result() -> AccelerationReport:
    training = get_training_result()
    return run_acceleration_benchmark(training.model, point_counts=(10_000, 100_000, 500_000, 1_000_000))


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok", "project": "AeroTwin PINN"}


@app.get("/api/mesh")
def get_mesh() -> dict:
    """Return 3D turbine blade vertices, triangle faces, normals, collocation & sensor points."""
    mesh = get_blade_mesh()
    training = get_training_result()
    # Send a visual subset of collocation points so WebGL renders smoothly
    colloc_xyz = training.dataset.interior_coords[:450, :3]
    sensor_xyz = training.dataset.sensor_coords[:, :3]

    return {
        "vertices": mesh.vertices.flatten().tolist(),
        "faces": mesh.faces.flatten().tolist(),
        "normals": mesh.normals.flatten().tolist(),
        "vertexCount": int(len(mesh.vertices)),
        "faceCount": int(len(mesh.faces)),
        "collocationPoints": colloc_xyz.flatten().tolist(),
        "sensorPoints": sensor_xyz.flatten().tolist(),
    }


@app.get("/api/field")
def get_thermal_field(t: float = Query(default=0.5, ge=0.0, le=1.0)) -> dict:
    """Evaluate PINN temperature, thermo-elastic stress, and residual error at time t."""
    mesh = get_blade_mesh()
    training = get_training_result()
    temps = predict_mesh_temperatures(training.model, mesh.vertices, time_value=t)

    t_arr = np.full(len(mesh.vertices), t, dtype=np.float32)
    ref_temps = reference_temperature_np(
        mesh.vertices[:, 0], mesh.vertices[:, 1], mesh.vertices[:, 2], t_arr, ThermalConfig()
    )
    abs_errors = np.abs(temps - ref_temps)
    stresses = compute_thermoelastic_stress_mpa(temps)
    surface_rmse = float(np.sqrt(np.mean(abs_errors**2)))

    return {
        "time": t,
        "temperatures": temps.tolist(),
        "stresses": stresses.tolist(),
        "errors": abs_errors.tolist(),
        "minTemp": float(np.min(temps)),
        "maxTemp": float(np.max(temps)),
        "meanTemp": float(np.mean(temps)),
        "minStress": float(np.min(stresses)),
        "maxStress": float(np.max(stresses)),
        "maxError": float(np.max(abs_errors)),
        "surfaceRmseKelvin": round(surface_rmse, 2),
    }


@app.get("/api/audit")
def get_physics_audit() -> dict:
    """Return Mid-Review Physics Audit report, loss convergence curve, and dataset sizes."""
    training = get_training_result()
    return {
        "summary": training.to_summary_dict(),
        "audit": asdict(training.audit),
        "lossHistory": training.loss_history,
    }


@app.post("/api/retrain")
def retrain(epochs: int = Query(default=220, ge=40, le=1000)) -> dict:
    """Clear cached model, retrain PINN with the requested epoch budget, and persist checkpoint."""
    get_training_result.cache_clear()
    result = train_turbine_pinn(epochs=epochs)
    save_pinn_checkpoint(result, DEFAULT_CHECKPOINT_PATH)
    return result.to_summary_dict()


@app.get("/api/inverse")
def get_inverse_discovery() -> dict:
    """Return Week 3 Inverse Discovery result recovering thermal diffusivity from sensor data."""
    return get_inverse_result().to_dict()


@app.post("/api/inverse/run")
def run_inverse_endpoint(
    initial_alpha: float = Query(default=0.03, gt=0.001, le=0.5),
    epochs: int = Query(default=280, ge=60, le=800),
) -> dict:
    """Re-run Week 3 Inverse Discovery from a custom initial diffusivity guess."""
    get_inverse_result.cache_clear()
    result = run_inverse_discovery(initial_alpha=initial_alpha, epochs=epochs)
    return result.to_dict()


@app.get("/api/benchmark")
def get_benchmark() -> dict:
    """Return Week 4 hardware acceleration & PINN vs. 3D CFD inference benchmark report."""
    return get_benchmark_result().to_dict()


@app.post("/api/benchmark/run")
def run_benchmark_endpoint() -> dict:
    """Clear cached benchmark and run a fresh hardware acceleration & CFD comparison."""
    get_benchmark_result.cache_clear()
    return get_benchmark_result().to_dict()


@app.get("/api/thermal-stress")
def get_thermal_stress(t: float = Query(default=0.5, ge=0.0, le=1.0)) -> dict:
    """Compute Inconel 718 thermo-elastic stress, gradients, and spanwise profile at time t."""
    mesh = get_blade_mesh()
    training = get_training_result()
    return compute_thermal_stress_report(training.model, mesh.vertices, time_value=t).to_dict()


@app.get("/api/export-csv")
def export_csv(t: float = Query(default=0.5, ge=0.0, le=1.0)) -> Response:
    """Download blade mesh coordinates, predicted temperatures, and thermal stress as CSV."""
    mesh = get_blade_mesh()
    training = get_training_result()
    csv_body = export_field_csv(training.model, mesh.vertices, time_value=t)
    filename = f"aerotwin_field_t{t:.2f}.csv"
    return Response(
        content=csv_body,
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.get("/api/report", response_model=None)
def get_evaluation_report(
    download: bool = Query(default=False),
) -> Response | dict:
    """Return structured evaluation metrics or a downloadable Markdown report."""
    mesh = get_blade_mesh()
    training = get_training_result()
    inverse = get_inverse_result()
    benchmark = get_benchmark_result()
    payload = build_evaluation_payload(training, mesh, inverse, benchmark)
    if download:
        return Response(
            content=payload["markdown"],
            media_type="text/markdown",
            headers={
                "Content-Disposition": 'attachment; filename="AeroTwin_Evaluation_Report.md"'
            },
        )
    return payload
