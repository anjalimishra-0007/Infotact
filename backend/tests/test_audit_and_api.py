"""Integration tests for Mid-Review Physics Audit and FastAPI endpoints."""

from fastapi.testclient import TestClient

from backend.api.server import app
from backend.pinn.trainer import train_turbine_pinn


def test_pinn_training_passes_physics_audit():
    result = train_turbine_pinn(epochs=160, n_interior=900, n_boundary=250, n_initial=200)
    assert result.audit.passed
    assert result.audit.relative_l2_error_pct < 8.0
    assert result.loss_history[-1]["total"] < result.loss_history[0]["total"]


def test_fastapi_endpoints_return_mesh_field_and_audit():
    client = TestClient(app)

    health_resp = client.get("/api/health")
    assert health_resp.status_code == 200
    assert health_resp.json()["status"] == "ok"

    mesh_resp = client.get("/api/mesh")
    assert mesh_resp.status_code == 200
    mesh_data = mesh_resp.json()
    assert mesh_data["vertexCount"] > 500
    assert len(mesh_data["vertices"]) == mesh_data["vertexCount"] * 3

    field_resp = client.get("/api/field?t=0.5")
    assert field_resp.status_code == 200
    field_data = field_resp.json()
    assert len(field_data["temperatures"]) == mesh_data["vertexCount"]
    assert len(field_data["stresses"]) == mesh_data["vertexCount"]
    assert len(field_data["errors"]) == mesh_data["vertexCount"]
    assert field_data["minTemp"] >= 500.0
    assert field_data["maxTemp"] <= 1500.0
    assert field_data["maxStress"] >= field_data["minStress"] >= 0.0

    audit_resp = client.get("/api/audit")
    assert audit_resp.status_code == 200
    assert audit_resp.json()["audit"]["passed"] is True

    inverse_resp = client.get("/api/inverse")
    assert inverse_resp.status_code == 200
    inv_data = inverse_resp.json()
    assert inv_data["converged"] is True
    assert inv_data["discovered_alpha"] > 0.0

    bench_resp = client.get("/api/benchmark")
    assert bench_resp.status_code == 200
    bench_data = bench_resp.json()
    assert len(bench_data["benchmarks"]) == 4
    assert bench_data["benchmarks"][-1]["n_points"] == 1_000_000

    bench_run_resp = client.post("/api/benchmark/run")
    assert bench_run_resp.status_code == 200
    assert bench_run_resp.json()["accelerator_name"] in {"CPU", "MPS", "CUDA"}

    stress_resp = client.get("/api/thermal-stress?t=0.5")
    assert stress_resp.status_code == 200
    stress_data = stress_resp.json()
    assert stress_data["peak_stress_mpa"] > 0.0
    assert len(stress_data["spanwise_profile"]) == 8

    csv_resp = client.get("/api/export-csv?t=0.5")
    assert csv_resp.status_code == 200
    assert "text/csv" in csv_resp.headers["content-type"]
    assert "vertex_id,x,y,z,time,temperature_k,thermal_stress_mpa" in csv_resp.text

    report_resp = client.get("/api/report")
    assert report_resp.status_code == 200
    assert len(report_resp.json()["temporal_slices"]) == 5

    report_dl_resp = client.get("/api/report?download=true")
    assert report_dl_resp.status_code == 200
    assert "AeroTwin — Model Evaluation & Physics Audit Report" in report_dl_resp.text
