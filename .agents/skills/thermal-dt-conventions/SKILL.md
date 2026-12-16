---
name: thermal-dt-conventions
description: Project-wide units, state vector ordering, naming conventions, config.json schema rules, theory-focused docstrings, and zero-magic-numbers discipline for the Thermal Chamber Digital Twin.
---

# Thermal Chamber Digital Twin — Conventions & Standards

## 1. Physical Units & Coordinate Conventions
- **Temperature:** degrees Celsius (`°C`), e.g., `T_h`, `T_a`, `T_amb`, `setpoint_c`.
- **Time:** seconds (`s`), e.g., `Ts = 0.1`, `theta_s = 2.0`, `horizon_s = 18.0`. Milliseconds (`ms`) only where explicitly suffixed (`_ms`, e.g., `watchdog_timeout_ms`, `ui_refresh_ms`).
- **Actuator Commands:** integer PWM `[0, 255]` (`u_heater`, `u_fan`). Internal controller math may compute float values before clamping and rounding to `int` at the I/O boundary.
- **Thermal Conductance:** `W/K` (`G_ha`, `G_a0`), **Thermal Capacitance:** `J/K` (`C_h`, `C_a`), **Heater Gain:** `W/PWM` (`kappa_h`), **Fan Conductance Gain:** `W/(K*PWM)` (`kappa_f`), **Disturbance Power:** Watts `W` (`d`, `d_hat`).

## 2. Canonical State & Input Ordering
- **Augmented State Vector (always in this order):**
  `x = [T_h, T_a, d]^T`
  - `x[0] = T_h`: unmeasured internal heater core temperature (`°C`)
  - `x[1] = T_a`: measured chamber air temperature (`°C`)
  - `x[2] = d`: lumped external heat-loss / unmodeled power disturbance (`W`, random-walk model `d_dot = 0`)
- **Deviation Coordinates (internal LTI math):**
  `x_tilde = [T_h - T_amb, T_a - T_amb, d]^T`, so `x = x_tilde + [T_amb, T_amb, 0]^T`.
- **Input Vector (always in this order):**
  `u = [u_heater, u_fan]^T`, both in `[0, 255]`.
- **Output:**
  `y = T_a` (`C = [[0.0, 1.0, 0.0]]`).

## 3. Zero Magic Numbers & Config Validation
- **Never** hardcode gains, physical constants, thresholds, sample times, ports, or timeouts inside source modules.
- All tunable constants must reside in `config.json` and pass schema/range validation in `config_loader.py` (or `load_config()` in `twin_engine.py` / frozen contract) on startup, failing loudly with descriptive `ValueError` messages on missing keys or out-of-range values.

## 4. Theory-Focused Docstrings & Typing
- Python 3.10+ with full type annotations (`numpy.typing.NDArray[np.float64]`, dataclasses, `Literal` enums).
- Every control-math class, matrix builder, observer update, and controller step **must** include a concise docstring explaining the physical meaning, continuous/discrete equation, and parameter units (suitable for an 11-student oral defense).
- Dead-time rule: transport delay `theta_s` is modeled **strictly** via an Input Delay Buffer (`collections.deque(maxlen=round(theta_s / Ts))`), never by augmenting delay states into `A`.
