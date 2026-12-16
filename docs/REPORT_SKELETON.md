# Technical Report Skeleton (6–8 Pages, Rubric-Mapped)

Use this structure for the final lab report. Export a session package from `app.py` (`Export Report Package`) to obtain the 4 publication-grade 300-DPI PNG figures referenced below.

---

## Page 1: Title, Executive Summary & System Architecture
- **Course & Track:** Mechatronics Engineering — Control Systems Lab, Chapter 11 (Track B: Thermal Chamber Digital Twin).
- **Team Roster (11 Students):** Subsystem ownership matrix.
- **System Block Diagram:** Show PC (`RealTimeControlLoop` at $T_s = 0.1\text{ s}$, `DigitalTwinEngine`, `Dash` UI) $\leftrightarrow$ Serial Contract (`<temp_c>,<is_fresh>\n` / `<heater_pwm>,<fan_pwm>\n` at `115200` baud) $\leftrightarrow$ MCU (`thermal_chamber.ino` / `MockThermalChamber`).
- **Mock-First Single-Switch Design:** Explain `use_real_hardware` flag in `config.json`.

## Pages 2–3: Physical Modeling & System Identification (Rubric: 20%)
1. **First-Principles 2-State Energy Balance:**
   - Heater core ($T_h$, $C_h = 6.0\text{ J/K}$) and Chamber air ($T_a$, $C_a = 25.0\text{ J/K}$), conductance $G_{ha} = 1.8\text{ W/K}$, $G_{a0} = 1.0\text{ W/K}$, $\kappa_h = 0.30\text{ W/PWM}$, $\theta = 2.0\text{ s}$.
   - **Fan Linearization:** Expand $G_{\text{amb}}(u_f) = G_{a0} + \kappa_f u_f$ around $(T_{a,\text{nom}} = 50\,^\circ\text{C}, u_{f,\text{nom}} = 0)$, deriving $b_f = \kappa_f (T_{a,\text{nom}} - T_{\text{amb}})/C_a$.
2. **Augmented State-Space Form:**
   - Deviation vector $\tilde{x} = [T_h - T_{\text{amb}},\; T_a - T_{\text{amb}},\; d]^T$ with random-walk disturbance $\dot{d} = 0$, $C = [0, 1, 0]$.
   - **Dead-Time Strategy:** Justify external 20-step `deque` Input Delay Buffer vs state augmentation (avoids 23×23 observability ill-conditioning).
3. **Discretization & Observability:**
   - Exact ZOH (`cont2discrete`) at $T_s = 0.1\text{ s}$; report $\text{rank}(\mathcal{O}) = 3$ and $\kappa(\mathcal{O}) = 4.030 \times 10^4$.
4. **System Identification (`sys_id.py`):**
   - Two-stage FOPDT ($K = 0.30\,^\circ\text{C/PWM}, \tau = 33.0\text{ s}, \theta = 3.3\text{ s}$) $\rightarrow$ parameter-split 2-state fit (`ch_fraction = 0.20`).
   - **Validation Table:** Held-out `PWM=102` step metrics (`NRMSE = 0.0033`, $R^2 = 0.99988$, `RMSE = 0.0940 °C`).

## Page 4: Real-Time Synchronization & Embedded Firmware (Rubric: 20%)
1. **Multi-Rate 10-bit DS18B20 Synchronization:**
   - 10-bit conversion (`~187.5 ms`, `0.25 °C` resolution) vs `100 ms` control loop.
   - Non-blocking `setWaitForConversion(false)` state machine in `thermal_chamber.ino` and `is_fresh` gating (prediction+correction when `is_fresh == 1`; prediction-only when `is_fresh == 0`).
2. **Deterministic Timing & Wire Protocol:**
   - Absolute-deadline scheduling (`perf_counter`) with Windows `timeBeginPeriod(1)` guard: report `p99_jitter_ms < 0.02 ms` and `overrun_count = 0` over 20 s.
   - Stale RX flushing (zero queue lag), watchdog (`1000 ms`), and `socket://` cross-platform verification via `fake_mcu.py`.

## Pages 5–6: State Observer & Control Laws (Rubric: 25%)
1. **Luenberger Observer & Soft Sensors:**
   - Pole placement `[-0.85, -1.2, -1.6]` rad/s (3.8–11× faster than closed-loop `[-0.14, -0.22]` rad/s); multi-rate Schur stability `max|eig(Ad @ (Ad - L@Cd))| < 1.0`.
   - **Insert Figure:** `fig3_soft_sensors.png` ($\hat{T}_h$ vs $T_h^{\text{true}}$ and $\hat{d}$ step convergence).
2. **Controllers & Predictive Overshoot Prevention:**
   - IMC PID (`Kp=16.667, Ki=0.6313, Kd=27.5`) with derivative-on-measurement LPF and back-calculation anti-windup.
   - 18 s FOPDT rollout dynamically adjusting $r_{\text{adj}}$: report `25 → 55 °C` overshoot reduction (`Plain PID: 2.243 °C` vs `Predictive PID: 0.727 °C`, **68% reduction**).
   - State-Feedback: $u_h = -K_{\text{sf}}\hat{x}_{[T_h, T_a]} + N_{\text{bar}}(r - T_{\text{amb}}) + k_d \hat{d}$ with exact discrete $k_d = -(1/\kappa_h + K_1/G_{ha})$, achieving `< 0.5 °C` SSE under ±15–20% plant mismatch.
   - Bumpless transfer equations & fan hysteresis.
   - **Insert Figures:** `fig1_temperature_prediction.png` and `fig4_control_effort.png`.

## Pages 7–8: Fault Detection, Resilience & Conclusion (Rubric: 20% + 15%)
1. **Fault Isolation Decision Table:**
   - Residual calibration ($3.5\sigma$), `HEAT LEAK DETECTED` (`< 1.5 s` latency), `FAIL-SAFE VIRTUAL MODE` (unplug/freeze `< 1.5 s`, innovation gating, derated ceiling, 30 s watchdog, bumpless recovery), `OVERHEAT` (`fan=255`, $T_{\max} = 85\,^\circ\text{C}$ hardware/software cutoff), `LINK LOST`.
   - **Insert Figure:** `fig2_residual_and_faults.png`.
2. **Summary Table of Quantitative Acceptance Criteria:** All 5 criteria verified via `pytest` (`31 passed`).
3. **Hardware Safety Note:** Series thermal fuse + flyback diode + MOSFET rail isolation.
