# Architecture Plan — Closed-Loop Thermal Chamber Digital Twin (Track B)

**Date:** 04/12/2026 | **Hard Deadline:** 20/12/2026 | **Status:** Phase 1 (Architecture & Contracts Frozen Pending Approval)

---

## 1. Grading Rubric Alignment
| Rubric Criterion | Weight | Architectural Mapping |
|---|---:|---|
| Modeling & SysID | 20% | First-principles 2-state + disturbance ODEs, fan linearization, exact ZOH (`Ts=0.1 s`), input delay buffer (no delay-state blowup), automated `sys_id.py` (FOPDT -> 2-state fit + held-out NRMSE/$R^2$ + Markdown derivation). |
| Real-time Sync | 20% | Dedicated `100 ms` absolute-deadline control thread (`perf_counter` + Windows sleep/spin tail), stale-RX flushing, `is_fresh` multi-rate observer gating, packet jitter/sync health telemetry, cross-platform `fake_mcu.py` (`socket://`), non-blocking DS18B20 firmware. |
| Observer & Controller | 25% | Augmented Luenberger observer with `place_poles` & live pole slider, soft sensors ($\hat{T}_h, \hat{d}$), IMC PID with back-calculation anti-windup, FOPDT 18 s Predictive Overshoot Prevention, State-Feedback with exact $N_{\text{bar}}$ and $k_d$, bumpless transfer. |
| Fault Detection & Resilience | 20% | Calibrated $3.5\sigma$ residual monitor with debounce, full fault isolation decision table (`HEAT LEAK DETECTED`, `FAIL-SAFE VIRTUAL MODE`, `OVERHEAT`, `LINK LOST`), virtual mode derating & max-duration watchdog, hardware $T_{\max}$ cutoff. |
| Report & Oral Defense | 15% | Theory-rich docstrings on every matrix/equation, 300-DPI PNG + CSV `report_exporter.py`, `docs/REPORT_SKELETON.md`, `docs/DEFENSE_QA.md` (25+ Q&A for 11 students), 2-min live demo script. |

---

## 2. Folder Structure
```text
heat b task/
├── .agents/skills/
│   ├── thermal-dt-conventions/SKILL.md
│   ├── control-math-verification/SKILL.md
│   └── serial-contract/SKILL.md
├── config.json                     # Single source of truth for all constants/gains/ports
├── contracts.py                    # Frozen dataclasses, enums, config loader/validator, protocols
├── mock_plant.py                   # MockThermalChamber (nominal + mismatch + fault injection)
├── twin_engine.py                  # DigitalTwinEngine (ZOH, Luenberger, FOPDT predictor, PID/SF, fault logic)
├── sys_id.py                       # Step-response system identification (--mock / --port / --from-csv)
├── hardware_io.py                  # SerialPlantIO (PySerial / socket://) + RealTimeControlLoop
├── fake_mcu.py                     # Cross-platform TCP serial emulator (socket://127.0.0.1:<port>)
├── report_exporter.py              # Session CSV + 300-DPI Matplotlib PNG package generator
├── app.py                          # Plotly Dash Industry-4.0 dashboard (debug=False, use_reloader=False)
├── firmware/
│   └── thermal_chamber.ino         # Arduino Uno/Mega & ESP32 non-blocking DS18B20 + watchdog firmware
├── tests/
│   ├── test_twin_engine.py         # Observer, observability, ZOH, PID vs Pred PID, State-Feedback, SysID
│   ├── test_fault_resilience.py    # Mismatch plant, Door Open, Disconnect, Freeze, Overheat, 10-min zero false alarm
│   ├── test_hardware_io.py         # Serial contract, fake_mcu socket://, reconnect, p99 jitter < 5 ms
│   └── test_export_and_app.py      # Report exporter (CSV + 300-DPI PNGs) & Dash smoke tests
├── docs/
│   ├── REPORT_SKELETON.md          # 6-8 page rubric-mapped lab report guide
│   ├── DEFENSE_QA.md               # 25+ oral defense questions & answers
│   └── DEMO_SCRIPT.md              # 2-minute live demonstration script
├── requirements.txt                # Pinned Python dependencies
├── ARCHITECTURE_PLAN.md            # This document (frozen contracts)
├── PROGRESS.md                     # Phase/gate tracker
└── README.md                       # Setup, Mock vs Real guide, Windows/Linux serial ports
```

---

## 3. Mathematical Formulation

### 3.1 Physical Energy Balance & Fan Linearization
Let $T_h$ (°C) be the unmeasured internal heater core temperature, $T_a$ (°C) be the measured chamber air temperature, and $T_{\text{amb}}$ (°C) be ambient temperature:
$$C_h \frac{dT_h}{dt} = -G_{ha}(T_h - T_a) + \kappa_h u_h(t - \theta)$$
$$C_a \frac{dT_a}{dt} = G_{ha}(T_h - T_a) - \left(G_{a0} + \kappa_f u_f(t - \theta)\right)(T_a - T_{\text{amb}}) + d(t)$$
$$\frac{dd}{dt} = 0$$

**Fan Linearization:** Around nominal operating point $(T_{a,\text{nom}}, u_{f,\text{nom}}) = (50.0\,^\circ\text{C}, 0\text{ PWM})$, define $G_{a,\text{nom}} = G_{a0} + \kappa_f u_{f,\text{nom}}$ and linearized fan gain:
$$b_f = -\left.\frac{\partial \dot{T}_a}{\partial u_f}\right|_{(T_{a,\text{nom}}, u_{f,\text{nom}})} = \frac{\kappa_f (T_{a,\text{nom}} - T_{\text{amb}})}{C_a} > 0$$

### 3.2 Augmented State-Space Model (Deviation Coordinates)
Define $\tilde{x} = [T_h - T_{\text{amb}},\; T_a - T_{\text{amb}},\; d]^T$ and $u = [u_h,\; u_f]^T$:
$$A = \begin{bmatrix} -\frac{G_{ha}}{C_h} & \frac{G_{ha}}{C_h} & 0 \\ \frac{G_{ha}}{C_a} & -\frac{G_{ha} + G_{a,\text{nom}}}{C_a} & \frac{1}{C_a} \\ 0 & 0 & 0 \end{bmatrix}, \quad B = \begin{bmatrix} \frac{\kappa_h}{C_h} & 0 \\ 0 & -b_f \\ 0 & 0 \end{bmatrix}, \quad C = \begin{bmatrix} 0 & 1 & 0 \end{bmatrix}, \quad D = \begin{bmatrix} 0 & 0 \end{bmatrix}$$
Public state always reports absolute engineering units: $x = [T_h,\; T_a,\; d]^T = \tilde{x} + [T_{\text{amb}}, T_{\text{amb}}, 0]^T$.

### 3.3 Justified Default Physical Parameters (Benchtop 12V Thermal Chamber)
- $C_h = 6.0\text{ J/K}$ (low-mass resistive/halogen heater element)
- $C_a = 25.0\text{ J/K}$ (insulated ~10 L chamber air + inner liner thermal mass)
- $G_{ha} = 1.8\text{ W/K}$ (heater-to-air convective coupling, $\tau_h \approx 3.3\text{ s}$)
- $G_{a0} = 1.0\text{ W/K}$ (passive wall heat loss, dominant time constant $\tau_1 \approx 31.7\text{ s}$)
- $\kappa_h = 0.30\text{ W/PWM}$ (0–255 PWM yields 0–76.5 W, $\Delta T_{\max} = 76.5\,^\circ\text{C}$)
- $\kappa_f = 0.010\text{ W/(K}\cdot\text{PWM)}$ (fan adds up to $2.55\text{ W/K}$ conductance at 255 PWM; mismatch mode uses nonlinear $u_f^{1.15}$)
- $T_{\text{amb}} = 25.0\,^\circ\text{C}$, $\theta = 2.0\text{ s}$ (transport dead time), $T_s = 0.1\text{ s}$
- Equivalent FOPDT parameters: $K = 0.30\,^\circ\text{C/PWM}$, $\tau = 33.0\text{ s}$, $\theta_{\text{fopdt}} = 3.3\text{ s}$ (Skogestad half-rule on $(\tau_1=31.7\text{ s}, \tau_2=2.63\text{ s}, \theta=2.0\text{ s})$).

### 3.4 Exact ZOH, Observability, Dead-Time Buffer & Multi-Rate Observer
1. **ZOH Discretization:** `(Ad, Bd, Cd, Dd, _) = scipy.signal.cont2discrete((A, B, C, D), Ts, method="zoh")`.
2. **Observability Check:** $\mathcal{O} = [C_d;\; C_d A_d;\; C_d A_d^2]$ must satisfy `rank(O) == 3` (verified `cond(O) ≈ 4.03e4`); startup fails loudly if `rank < 3`.
3. **Input Delay Buffer (Strict Rule):** Maintain `collections.deque(maxlen=round(theta / Ts))` storing past `[u_h, u_f]` commands (initialized to `[0.0, 0.0]`). Observer uses $u_{\text{delayed}}[k] = u[k - N_d]$; **zero** delay states are augmented into $A_d$.
4. **Luenberger Observer & Multi-Rate Gating:**
   - Default continuous-equivalent poles `[-0.8, -1.1, -1.5]` rad/s (3.6–10× faster than closed-loop modes `[-0.14, -0.22]` rad/s), mapped via $z_i = \exp(p_i T_s)$, placed via `scipy.signal.place_poles(Ad.T, Cd.T, z_poles)`. Assert `max(abs(eig(Ad - L @ Cd))) < 1.0`.
   - Prediction: $\tilde{x}_{\text{pred}} = A_d \hat{\tilde{x}}[k] + B_d u_{\text{delayed}}[k]$.
   - Correction (ONLY if `is_fresh == 1` AND `fault_status != FAIL_SAFE_VIRTUAL_MODE`):
     $\hat{\tilde{x}}[k+1] = \tilde{x}_{\text{pred}} + L\big((y[k] - T_{\text{amb}}) - C_d \tilde{x}_{\text{pred}}\big)$ (or standard current-innovation form $\hat{\tilde{x}}[k+1] = A_d \hat{\tilde{x}}[k] + B_d u_{\text{delayed}}[k] + L((y[k] - T_{\text{amb}}) - C_d \hat{\tilde{x}}[k])$ — we use standard Luenberger form and check `Ad - L @ Cd` eigenvalues directly).

### 3.5 Controllers, Predictive Overshoot Prevention & Bumpless Transfer
1. **IMC PID:**
   - $\tau_c = 1.0\,\theta_{\text{fopdt}} = 3.3\text{ s}$, $K_p = \frac{\tau}{K(\tau_c + \theta_{\text{fopdt}})} = 16.67$, $T_i = \min(\tau, 4(\tau_c + \theta_{\text{fopdt}})) = 26.4\text{ s}$, $K_i = K_p/T_i = 0.631$, $T_d = 0.5\theta_{\text{fopdt}} = 1.65\text{ s}$, $K_d = K_p T_d = 27.5$.
   - Derivative-on-measurement with 1st-order LPF ($\tau_{\text{lpf}} = 0.5\text{ s}$); back-calculation anti-windup $I \leftarrow I + (K_i e + K_b (u_{\text{sat}} - u_{\text{raw}})) T_s$ with $K_b = 1/T_i$; clamp `[0, u_max_effective]`.
2. **FOPDT 18 s Predictive Overshoot Prevention:**
   - FOPDT state evolves in parallel with `fopdt_delay_buffer` (`round(theta_fopdt / Ts)`).
   - Every tick, roll forward `horizon_steps = round(18.0 / Ts) = 180` steps from $y_{\text{ctrl}}$ using remaining buffered future inputs followed by current $u_h$.
   - If $\max(\hat{y}_{\text{pred}}) > r + \text{margin}$: $r_{\text{des}} = r - \alpha(\max(\hat{y}_{\text{pred}}) - r)$ (with hysteresis); else $r_{\text{des}} = r$; rate-limited to `r_adj` (`2.0 °C/s` max slew). Status badge sets `OVERSHOOT PREDICTED` while `r_adj < r - 0.05`.
3. **State-Feedback + Exact Disturbance Cancellation:**
   - On $(A_{d2}, B_{d2})$ for $[T_h, T_a]$, place closed-loop poles `[-0.14, -0.22]` rad/s to obtain $K_{\text{sf}} \in \mathbb{R}^{1\times 2}$.
   - Reference gain $N_{\text{bar}} = \big(C_{d2}(I - (A_{d2} - B_{d2}K_{\text{sf}}))^{-1} B_{d2}\big)^{-1}$.
   - Exact discrete disturbance cancellation $k_d = \Delta u_{ss} + K_{\text{sf}} \Delta x_{ss}$ from $\begin{bmatrix} A_{d2}-I & B_{d2} \\ C_{d2} & 0 \end{bmatrix}\begin{bmatrix}\Delta x_{ss}\\ \Delta u_{ss}\end{bmatrix} = \begin{bmatrix} -A_{d,[:2,2]} \\ 0\end{bmatrix}$ (equals $-(1/\kappa_h + K_{\text{sf},1}/G_{ha})$ analytically), giving zero steady-state error under model mismatch and heat leaks.
4. **Bumpless Transfer:**
   - Switching `SF -> PID`: initialize $I_{\text{term}} = \text{clip}(u_{\text{prev}} - P - D, 0, u_{\max})$ and align `y_prev = y_ctrl`.
   - Switching `PID -> SF`: initialize decaying offset $\Delta u_{\text{bump}} = u_{\text{prev}} - u_{\text{sf,raw}}$ (`tau_bump = 2.0 s`).
   - Switching `Normal <-> Fail-Safe Virtual Mode`: sync `y_prev`, absorb any residual step into $\Delta u_{\text{bump}}$ / $I_{\text{term}}$, and rate-limit the virtual-mode heater ceiling. Single-step actuator jump stays `< bumpless_max_step_pwm` (`15 PWM`).
5. **Cooling Fan Logic:** Hysteresis around $r + \text{fan\_on\_margin\_c}$ (`+2.0 °C` on, `+0.5 °C` off) at `fan_auto_pwm` (`160`), or `255` immediately during `OVERHEAT` or `LINK LOST`.

---

## 4. Fault Isolation Decision Table
| Condition / Signature | Debounce | Fault Status | Feedback Source | Observer Correction | Actuator Action |
|---|---|---|---|---|---|
| Nominal operation | — | `NORMAL` (or `OVERSHOOT PREDICTED`) | $y(t)$ | Enabled on `is_fresh==1` | Normal PID / SF + auto fan |
| $y \le -900$, $y \notin [T_{\min}^{\text{phys}}, T_{\max}^{\text{phys}}]$, $|\Delta y / \Delta t| > \text{rate}_{\max}$, OR fresh-window variance $< \epsilon_{\text{freeze}}$ while $\|\Delta \hat{y}\| > \delta_{\text{freeze}}$ or $\|r_{\text{res}}\| > \tau_{\text{res}}$ | 2–10 fresh samples (`< 1.5 s`) | `FAIL-SAFE VIRTUAL MODE` | $\hat{y}(t)$ | **GATED OFF** (pure prediction) | Derate max heater (`128 PWM`); start `30 s` virtual safety timer -> safe shutdown (`0, 255`) on expiry; bumpless recovery after `8` valid fresh samples |
| `y` valid & fresh, `d_hat < heat_leak_d_threshold_w` (`-4.0 W`) (or `|y - y_fopdt| > tau_res`), AND `|y - y_hat| < heat_leak_max_residual_c` (`2.5 °C`, proving sensor is healthy while thermal disturbance occurred) | `3` fresh samples (`0.6 s`, total `< 1.5 s`) | `HEAT LEAK DETECTED` | $y(t)$ | Enabled on `is_fresh==1` | Controller boosts heater via $\hat{d}$ feedforward / PID integral |
| $y_{\text{ctrl}} \ge T_{\text{warn}}$ (`70 °C`), $y_{\text{ctrl}} \ge T_{\max}$ (`85 °C`), or ($\hat{d} > d_{\text{heat\_thresh}}$ (`18.0 W`) AND $y_{\text{ctrl}} > r + 3.5\,^\circ\text{C}$) | `3` samples (immediate at $T_{\max}$) | `OVERHEAT` | $y(t)$ (or $\hat{y}$ if sensor bad) | Normal | `fan = 255`; hard heater cutoff (`0`) if $T \ge T_{\max}$ |
| No valid RX packet for `> link_loss_timeout_ms` (`1000 ms`) | Timeout | `LINK LOST` | $\hat{y}(t)$ (prediction) | GATED OFF | Attempt safe PWM `(0, 255)`; UI alive with warning; background reconnect |

---

## 5. Serial Wire Contract (`115200` baud, 8N1, `\n`-terminated)
- **MCU -> PC (100 ms):** `<temp_c>,<is_fresh>\n` (e.g., `36.45,1\n`, `36.45,0\n`, `-999.0,0\n`).
- **PC -> MCU (100 ms):** `<heater_pwm>,<fan_pwm>\n` (integers `0..255`, e.g., `180,0\n`).
- Stale RX lines flushed every tick (keep newest valid line only). MCU forces `heater_pwm = 0` if PC command timeout (`> 1000 ms`) or $T \ge T_{\max}$.

---

## 6. Frozen Interface Contracts

### 6.1 `config.json` Schema (Complete)
```json
{
  "use_real_hardware": false,
  "timing": {
    "ts_s": 0.1,
    "spin_tail_s": 0.002,
    "ui_refresh_ms": 250,
    "history_maxlen": 3600,
    "plot_max_points": 600
  },
  "plant": {
    "c_h_j_per_k": 6.0,
    "c_a_j_per_k": 25.0,
    "g_ha_w_per_k": 1.8,
    "g_a0_w_per_k": 1.0,
    "kappa_h_w_per_pwm": 0.3,
    "kappa_f_w_per_k_pwm": 0.01,
    "t_amb_c": 25.0,
    "t_a_nom_c": 50.0,
    "u_f_nom_pwm": 0.0,
    "theta_s": 2.0
  },
  "fopdt": {
    "k_c_per_pwm": 0.3,
    "tau_s": 33.0,
    "theta_s": 3.3,
    "horizon_s": 18.0
  },
  "mock": {
    "mismatch_enabled": false,
    "mismatch_c_h_scale": 1.10,
    "mismatch_c_a_scale": 1.18,
    "mismatch_g_ha_scale": 0.90,
    "mismatch_g_a0_scale": 0.85,
    "mismatch_kappa_h_scale": 1.15,
    "mismatch_fan_exponent": 1.15,
    "mismatch_ambient_drift_c": 1.5,
    "sensor_noise_std_c": 0.06,
    "sensor_quantization_c": 0.25,
    "sensor_conversion_s": 0.2,
    "seed": 42
  },
  "observer": {
    "poles_rad_s": [-0.85, -1.2, -1.6],
    "pole_speed_min": 0.5,
    "pole_speed_max": 2.0
  },
  "controller": {
    "default_mode": "PREDICTIVE_PID",
    "default_setpoint_c": 55.0,
    "setpoint_min_c": 20.0,
    "setpoint_max_c": 80.0,
    "heater_pwm_min": 0,
    "heater_pwm_max": 255,
    "fan_pwm_min": 0,
    "fan_pwm_max": 255,
    "pid": {
      "kp": 16.667,
      "ki": 0.6313,
      "kd": 27.5,
      "d_filter_tau_s": 0.5,
      "anti_windup_kb": 0.0379
    },
    "predictive": {
      "enabled": true,
      "margin_c": 0.5,
      "alpha": 0.8,
      "hysteresis_c": 0.25,
      "setpoint_rate_limit_c_per_s": 2.0
    },
    "state_feedback": {
      "closed_loop_poles_rad_s": [-0.14, -0.22],
      "bumpless_tau_s": 2.0,
      "bumpless_max_step_pwm": 15.0
    },
    "fan": {
      "on_margin_c": 2.0,
      "off_margin_c": 0.5,
      "auto_pwm": 160
    }
  },
  "faults": {
    "residual_threshold_c": 0.85,
    "residual_sigma_multiplier": 3.5,
    "residual_debounce_samples": 5,
    "disconnect_sentinel_c": -900.0,
    "min_valid_temp_c": -10.0,
    "max_valid_temp_c": 150.0,
    "max_phys_rate_c_per_s": 12.0,
    "freeze_window_samples": 5,
    "freeze_std_eps_c": 0.01,
    "freeze_model_delta_c": 0.35,
    "heat_leak_d_threshold_w": -5.6,
    "heat_leak_debounce_samples": 2,
    "heat_leak_ema_alpha": 0.55,
    "heat_leak_max_residual_c": 2.5,
    "overheat_d_threshold_w": 18.0,
    "overheat_setpoint_margin_c": 3.5,
    "t_warn_c": 70.0,
    "t_max_c": 85.0,
    "virtual_mode_max_heater_pwm": 128,
    "virtual_mode_max_duration_s": 30.0,
    "recovery_valid_samples": 8
  },
  "serial": {
    "port": "socket://127.0.0.1:5555",
    "baudrate": 115200,
    "read_timeout_s": 0.02,
    "link_loss_timeout_ms": 1000,
    "mcu_watchdog_timeout_ms": 1000,
    "reconnect_interval_s": 1.0,
    "safe_heater_pwm": 0,
    "safe_fan_pwm": 255
  },
  "sys_id": {
    "step_pwm": 153,
    "heat_duration_s": 120.0,
    "cool_duration_s": 60.0,
    "cool_fan_pwm": 200,
    "validation_pwm": 102,
    "validation_duration_s": 90.0,
    "parameter_split_ch_fraction": 0.20
  },
  "dashboard": {
    "host": "127.0.0.1",
    "port": 8050,
    "export_dir": "exports"
  }
}
```

### 6.2 Frozen Python Signatures (`contracts.py` & Module APIs)
- **Enums / Literals:**
  - `ControllerMode`: `"PLAIN_PID"`, `"PREDICTIVE_PID"`, `"STATE_FEEDBACK"`
  - `FaultStatus`: `"NORMAL"`, `"OVERSHOOT PREDICTED"`, `"HEAT LEAK DETECTED"`, `"FAIL-SAFE VIRTUAL MODE"`, `"OVERHEAT"`, `"LINK LOST"`
  - `MockFaultType`: `"NONE"`, `"DOOR_OPEN"`, `"UNPLUG_SENSOR"`, `"FREEZE_SENSOR"`, `"HEAT_SPIKE"`
- **Dataclasses (`contracts.py`):**
  - `SensorPacket(temp_c: float, is_fresh: int, rx_timestamp_s: float, raw_line: str = "")`
  - `ActuatorCommand(heater_pwm: int, fan_pwm: int)`
  - `SyncHealthStats(rx_jitter_ms: float, missed_packets: int, late_packets: int, malformed_packets: int, sync_health_pct: float, connected: bool)`
  - `LoopTimingStats(last_latency_ms: float, p99_jitter_ms: float, overrun_count: int, tick_count: int)`
  - `TelemetryRecord` (immutable `frozen=True` dataclass):
    `timestamp_s`, `y_meas_c`, `is_fresh`, `y_hat_c`, `t_h_hat_c`, `d_hat_w`, `setpoint_c`, `setpoint_adj_c`, `residual_c`, `residual_threshold_c`, `heater_pwm`, `fan_pwm`, `controller_mode`, `fault_status`, `virtual_mode_active`, `predictive_horizon_t_s: tuple[float, ...]`, `predictive_horizon_y_c: tuple[float, ...]`, `loop_latency_ms`, `p99_jitter_ms`, `overrun_count`, `sync_health_pct`, `rx_jitter_ms`, `missed_packets`, `late_packets`, `malformed_packets`, `t_h_true_c: float | None = None`
- **`load_config(path: str | Path = "config.json") -> dict[str, Any]`** (validates every required section/type/range; raises `ValueError` on violation).
- **`ChamberPlantProtocol` (Protocol):**
  - `read_sensor() -> SensorPacket`
  - `write_actuators(cmd: ActuatorCommand) -> None`
  - `get_sync_health() -> SyncHealthStats`
  - `close() -> None`
- **`MockThermalChamber` (`mock_plant.py`):**
  - `__init__(self, config: dict[str, Any], mismatch: bool | None = None, seed: int | None = None)`
  - `step(self, cmd: ActuatorCommand, dt_s: float | None = None) -> SensorPacket` (deterministic step for tests & control loop)
  - `read_sensor() -> SensorPacket`, `write_actuators(cmd: ActuatorCommand) -> None`, `get_sync_health() -> SyncHealthStats`, `close() -> None`
  - `inject_fault(self, fault: MockFaultType, magnitude: float | None = None) -> None`
  - `clear_faults(self) -> None`
  - `get_true_state(self) -> tuple[float, float, float]` (`(T_h, T_a, d)`)
- **`DigitalTwinEngine` (`twin_engine.py`):**
  - `__init__(self, config: dict[str, Any])`
  - `step(self, packet: SensorPacket, setpoint_c: float, dt_s: float | None = None) -> tuple[ActuatorCommand, TelemetryRecord]`
  - `set_controller_mode(self, mode: ControllerMode) -> None`
  - `set_pid_gains(self, kp: float, ki: float, kd: float) -> None`
  - `set_observer_speed(self, speed_multiplier: float) -> None` (recomputes `L` via `place_poles` and asserts both `max|eig(Ad - L@Cd)| < 1.0` and multi-rate `max|eig(Ad @ (Ad - L@Cd))| < 1.0` across `[pole_speed_min, pole_speed_max]`)
  - `get_diagnostics(self) -> dict[str, Any]` (`rank`, `cond`, `Ad`, `Bd`, `Cd`, `L`, `K_sf`, `N_bar`, `k_d`, `obs_eigs`, `cl_eigs`)
  - `reset(self, initial_temp_c: float | None = None) -> None`
- **`sys_id.py`:**
  - `fit_fopdt(time_s, u_heater, y_temp, t_amb) -> dict[str, float]`
  - `fit_two_state_from_fopdt(time_s, u_heater, u_fan, y_temp, t_amb, fopdt_params, split_fraction) -> dict[str, float]`
  - `compute_metrics(y_true, y_pred) -> dict[str, float]` (`nrmse`, `r2`, `rmse`)
  - `run_sys_id(mode: Literal["mock", "serial", "csv"], config_path: str, port: str | None = None, csv_path: str | None = None, write_config: bool = True) -> dict[str, Any]`
- **`hardware_io.py`:**
  - `SerialPlantIO(config: dict[str, Any], port_override: str | None = None)` implementing `ChamberPlantProtocol`
  - `RealTimeControlLoop(plant: ChamberPlantProtocol, engine: DigitalTwinEngine, config: dict[str, Any])`
    - `start() -> None`, `stop() -> None`, `set_setpoint(sp: float) -> None`, `set_controller_mode(mode: ControllerMode) -> None`, `set_pid_gains(...) -> None`, `set_observer_speed(...) -> None`, `get_snapshot(max_points: int | None = None) -> list[TelemetryRecord]`, `get_latest() -> TelemetryRecord | None`, `get_timing_stats() -> LoopTimingStats`
- **`fake_mcu.py`:**
  - `FakeMCUServer(config: dict[str, Any], host: str = "127.0.0.1", port: int = 5555)` with `start()`, `stop()`, `inject_fault(fault)`, `clear_faults()`, `simulate_disconnect(duration_s: float)`
- **`report_exporter.py`:**
  - `export_report_package(records: list[TelemetryRecord], output_root: str | Path = "exports") -> Path` (creates timestamped dir with `session_telemetry.csv` and 4× 300-DPI `.png` figures).

---

## 7. Risk Matrix & Mitigations
| Risk | Impact | Mitigation |
|---|---|---|
| Serial RX queue buildup adds artificial dead time | Oscillatory PID / corrupted observer | Drain all waiting RX bytes every `100 ms` tick; retain only newest valid packet. |
| Windows `time.sleep` coarse ~15.6 ms timer causes jitter/overruns | Fails `< 5 ms` p99 jitter criterion | Absolute deadline `next_tick += Ts`, sleep until `next_tick - 2 ms`, then `perf_counter()` spin-wait tail. |
| Dash callbacks block or run math in UI thread | Stalled control loop, race conditions | Strict separation: background thread owns plant+observer+controller; UI reads immutable snapshots under `threading.Lock`; `debug=False, use_reloader=False`. |
| Dead-time state augmentation blows up `cond(O)` | `place_poles` fails or amplifies noise | Input Delay Buffer `deque(maxlen=20)` outside `A`; `O` remains 3×3 (`rank=3`, `cond≈4e4`). |
| Held multi-rate readings misclassified as sensor freeze | False `FAIL-SAFE VIRTUAL MODE` | Gate residual & freeze detection on `is_fresh == 1`; freeze requires both low fresh variance AND predicted change / residual mismatch. |
| Corrupted `-999.0` sensor poisons observer state $\hat{x}$ | Wild $\hat{T}_h, \hat{d}$ divergence | Immediate innovation gating (`L` update disabled) + Virtual Mode derated ceiling + 30 s watchdog shutdown. |
| Thermal runaway on PC crash or link loss | Hardware fire / damage | MCU local watchdog (`1000 ms` timeout -> `heater=0`), local $T_{\max}$ cutoff, recommended physical series thermal fuse. |

---

## 8. Swarm Ownership & 17-Day Schedule (04/12/2026 – 20/12/2026)

### Agent Ownership (Phase 2 Onward)
- **Lead Agent:** `contracts.py`, `config.json`, integration, `pytest` gate, `README.md`, `docs/*`, fixing reviewer findings.
- **Agent A (Control Math):** `twin_engine.py`, `sys_id.py`, `tests/test_twin_engine.py`.
- **Agent B (Mock Plant & Faults):** `mock_plant.py`, `tests/test_fault_resilience.py`.
- **Agent C (Embedded & Real-Time I/O):** `hardware_io.py`, `fake_mcu.py`, `firmware/thermal_chamber.ino`, `tests/test_hardware_io.py`.
- **Agent D (Dashboard & Export):** `app.py`, `report_exporter.py`, `tests/test_export_and_app.py`.
- **Reviewer Agent (Phase 5, Read-Only):** Audits entire repo against rubric, safety rules, and acceptance criteria.

### Schedule (Aligned to P0 → P1 → P2)
- **Dec 04–05 (Phase 1):** Research, math verification, project skills, frozen contracts (`ARCHITECTURE_PLAN.md`).
- **Dec 06–08 (Phase 2 — P0/P1 Math):** `contracts.py`, `config.json`, `mock_plant.py`, `twin_engine.py`, `sys_id.py`, Criteria 1–3 tests green.
- **Dec 09–11 (Phase 3 — P1 Hardware/IO):** `hardware_io.py`, `fake_mcu.py`, `firmware/thermal_chamber.ino`, Criterion 4 real-time + `socket://` tests green.
- **Dec 12–14 (Phase 4 — P0/P2 UI & Export):** `app.py`, `report_exporter.py`, live dashboard + 300-DPI PNG/CSV verification.
- **Dec 15–17 (Phase 5 — Integration & Review):** Full `pytest`, Reviewer audit + fixes, hardware-in-the-loop calibration if bench arrives, `docs/REPORT_SKELETON.md`, `docs/DEFENSE_QA.md`.
- **Dec 18–20 (Buffer & Oral Defense Rehearsal):** 11-student defense dry run, 2-min live demo rehearsal, final freeze before **20/12/2026**.
