# AeroTwin — Model Evaluation & Physics Audit Report

## 1. Forward PINN & Physics Audit (Weeks 1–2)
- **Architecture:** 4-layer `Tanh` MLP (`TurbinePINN`), width `64`
- **Training Points:** `1600` interior collocation, `400` boundary, `300` initial, `28` sparse sensors
- **Final Total Loss:** `0.108462` (PDE: `0.011623`)
- **Physics Audit (1200 unseen interior points):** `PASSED`
  - Normalized PDE Residual RMSE: `0.10831`
  - Unseen Temperature RMSE: `35.95 K`
  - Relative L2 Error: `3.932%`

## 2. 10-Second Transient Accuracy Across Blade Surface
| Normalized t | Time (s) | Min Temp (K) | Max Temp (K) | Surface RMSE (K) |
|---:|---:|---:|---:|---:|
| 0.00 | 0.0s | 747.2 | 1084.0 | 57.40 |
| 0.25 | 2.5s | 685.0 | 1071.9 | 51.18 |
| 0.50 | 5.0s | 653.0 | 1073.9 | 36.49 |
| 0.75 | 7.5s | 650.6 | 1086.4 | 18.63 |
| 1.00 | 10.0s | 662.0 | 1078.4 | 40.44 |

## 3. Inverse Thermal Diffusivity Discovery (Week 3)
- **Mock Thermocouple Probes:** `160` probes (`±0.5 K` noise)
- **Initial Guess (`α₀`):** `0.03`
- **Discovered (`α_hat`):** `0.07008` (True: `0.08`)
- **Relative Parameter Error:** `12.39%` (`converged=True`)

## 4. Thermo-Mechanical Stress Diagnostics (`Inconel 718`, `t=0.5`)
- **Peak Thermal Stress:** `551.1 MPa` (Mean: `351.4 MPa`)
- **Yield Safety Factor:** `2.0x`
- **Peak Spatial Gradient `|∇T|`:** `775.7 K/unit`
- **Hotspot Coordinates (x, y, z):** `[-0.161, -0.0627, 0.8182]`

## 5. Hardware Acceleration vs. 3D CFD (`MPS`)
| Points | PINN Accel (ms) | PINN CPU (ms) | Est. 3D CFD (ms) | Speedup |
|---:|---:|---:|---:|---:|
| 10,000 | 22.98 | 3.96 | 15.35 | 3.9x |
| 100,000 | 243.43 | 38.23 | 153.50 | 4.0x |
| 500,000 | 90.57 | 160.24 | 767.50 | 8.5x |
| 1,000,000 | 168.82 | 324.53 | 1535.00 | 9.1x |
