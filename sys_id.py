"""Automated Step-Response System Identification & Controller Synthesis for the
Thermal Chamber Digital Twin.

Supports three data acquisition modes:
    - ``--mock``: Runs heating + cooling + held-out validation steps on ``MockThermalChamber``.
    - ``--port``: Runs real-time step-response protocol over serial/socket via ``SerialPlantIO``.
    - ``--from-csv``: Identifies models offline from an existing step-response CSV file.

Identification pipeline:
    1. Fit FOPDT model ``(K, tau, theta_fopdt)`` on the heating step response via
       nonlinear least squares with coarse delay grid initialization.
    2. Derive initial 2-state thermal parameters via the documented
       ``parameter_split_ch_fraction`` rule (``C_h = f * C_total``,
       ``C_a = (1 - f) * C_total``) and Skogestad half-rule inversion, then
       refine ``(C_total, G_ha, kappa_h, kappa_f, theta)`` against the full
       bilinear heating + cooling trajectory (anchoring ``G_a0 = 1.0 W/K`` to
       resolve thermal power-capacitance scale invariance).
    3. Validate on a held-out 40% PWM step and compute ``NRMSE``, ``R^2``, and ``RMSE``.
    4. Synthesize IMC PID gains, Luenberger observer ``L``, State-Feedback
       ``(K_sf, N_bar, k_d)``, and ``3.5 * sigma`` residual threshold.
    5. Optionally persist identified parameters to ``config.json`` and emit a
       Markdown mathematical derivation summary.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray
from scipy import optimize

from contracts import ActuatorCommand, load_config, validate_config
from twin_engine import (
    build_continuous_matrices,
    check_observability,
    design_luenberger_gain,
    design_state_feedback,
    discretize_zoh,
)


def _fractional_delay(
    t_arr: NDArray[np.float64],
    u_arr: NDArray[np.float64],
    theta_s: float,
) -> NDArray[np.float64]:
    """Apply continuous-time transport delay ``theta_s`` with fractional ZOH interpolation.

    Produces a piecewise-linear, continuous function of ``theta_s`` even for step
    inputs starting at ``t[0]``, preventing zero-gradient plateaus in ``least_squares``.
    """
    if theta_s <= 0.0 or len(t_arr) < 2:
        return u_arr.copy()
    dt = float(np.median(np.diff(t_arr)))
    if dt <= 0.0:
        return u_arr.copy()
    shift = theta_s / dt
    n_int = int(math.floor(shift))
    frac = shift - n_int
    n = len(u_arr)
    if n_int >= n:
        return np.zeros(n, dtype=np.float64)
    u_a = np.zeros(n, dtype=np.float64)
    u_b = np.zeros(n, dtype=np.float64)
    u_a[n_int:] = u_arr[: n - n_int]
    if n_int + 1 < n:
        u_b[n_int + 1 :] = u_arr[: n - n_int - 1]
    return (1.0 - frac) * u_a + frac * u_b


def simulate_fopdt(
    time_s: NDArray[np.float64] | list[float],
    u_heater: NDArray[np.float64] | list[float],
    t_amb: float,
    k_c_per_pwm: float,
    tau_s: float,
    theta_s: float,
) -> NDArray[np.float64]:
    """Simulate a discrete ZOH First-Order Plus Dead-Time (FOPDT) temperature trajectory.

    Continuous ODE:
        tau * d(T_a - T_amb)/dt = -(T_a - T_amb) + K * u_heater(t - theta)

    Args:
        time_s: Monotonic timestamp vector (s).
        u_heater: Heater PWM command vector `[0, 255]`.
        t_amb: Ambient baseline temperature (°C).
        k_c_per_pwm: Steady-state process gain (°C / PWM).
        tau_s: Dominant thermal time constant (s).
        theta_s: Apparent transport dead time (s).

    Returns:
        Simulated chamber air temperature array (°C).
    """
    t_arr = np.asarray(time_s, dtype=np.float64)
    u_arr = np.asarray(u_heater, dtype=np.float64)
    u_del = _fractional_delay(t_arr, u_arr, theta_s)

    y_dev = np.zeros_like(t_arr)
    for idx in range(len(t_arr) - 1):
        dt = float(t_arr[idx + 1] - t_arr[idx])
        if dt <= 0.0:
            y_dev[idx + 1] = y_dev[idx]
            continue
        decay = math.exp(-dt / tau_s)
        y_dev[idx + 1] = decay * y_dev[idx] + k_c_per_pwm * (1.0 - decay) * float(u_del[idx])
    return t_amb + y_dev


def simulate_two_state(
    time_s: NDArray[np.float64],
    u_heater: NDArray[np.float64],
    u_fan: NDArray[np.float64],
    t_amb: float,
    params: dict[str, float],
) -> NDArray[np.float64]:
    """Simulate the bilinear 2-state thermal energy-balance ODE using 4th-order Runge-Kutta.

    ODEs:
        C_h * dT_h/dt = -G_ha * (T_h - T_a) + kappa_h * u_h(t - theta)
        C_a * dT_a/dt =  G_ha * (T_h - T_a) - (G_a0 + kappa_f * u_f(t - theta)) * (T_a - T_amb)

    Args:
        time_s: Monotonic timestamp vector (s).
        u_heater: Heater PWM vector.
        u_fan: Fan PWM vector.
        t_amb: Ambient baseline temperature (°C).
        params: Dictionary with ``c_h_j_per_k``, ``c_a_j_per_k``, ``g_ha_w_per_k``,
            ``g_a0_w_per_k``, ``kappa_h_w_per_pwm``, ``kappa_f_w_per_k_pwm``, ``theta_s``.

    Returns:
        Simulated chamber air temperature ``T_a`` vector (°C).
    """
    t_arr = np.asarray(time_s, dtype=np.float64)
    u_h_arr = np.asarray(u_heater, dtype=np.float64)
    u_f_arr = np.asarray(u_fan, dtype=np.float64)

    c_h = float(params["c_h_j_per_k"])
    c_a = float(params["c_a_j_per_k"])
    g_ha = float(params["g_ha_w_per_k"])
    g_a0 = float(params["g_a0_w_per_k"])
    kappa_h = float(params["kappa_h_w_per_pwm"])
    kappa_f = float(params["kappa_f_w_per_k_pwm"])
    theta = float(params["theta_s"])

    u_h_del = _fractional_delay(t_arr, u_h_arr, theta)
    u_f_del = _fractional_delay(t_arr, u_f_arr, theta)

    t_h = t_amb
    t_a = t_amb
    y_out = np.empty_like(t_arr)
    y_out[0] = t_a

    def rhs(th: float, ta: float, uh: float, uf: float) -> tuple[float, float]:
        dth = (-g_ha * (th - ta) + kappa_h * uh) / c_h
        dta = (g_ha * (th - ta) - (g_a0 + kappa_f * uf) * (ta - t_amb)) / c_a
        return dth, dta

    for idx in range(len(t_arr) - 1):
        dt = float(t_arr[idx + 1] - t_arr[idx])
        if dt <= 0.0:
            y_out[idx + 1] = t_a
            continue
        uh = float(u_h_del[idx])
        uf = float(u_f_del[idx])

        k1_h, k1_a = rhs(t_h, t_a, uh, uf)
        k2_h, k2_a = rhs(t_h + 0.5 * dt * k1_h, t_a + 0.5 * dt * k1_a, uh, uf)
        k3_h, k3_a = rhs(t_h + 0.5 * dt * k2_h, t_a + 0.5 * dt * k2_a, uh, uf)
        k4_h, k4_a = rhs(t_h + dt * k3_h, t_a + dt * k3_a, uh, uf)

        t_h += (dt / 6.0) * (k1_h + 2.0 * k2_h + 2.0 * k3_h + k4_h)
        t_a += (dt / 6.0) * (k1_a + 2.0 * k2_a + 2.0 * k3_a + k4_a)
        y_out[idx + 1] = t_a

    return y_out


def compute_metrics(
    y_true: NDArray[np.float64] | list[float],
    y_pred: NDArray[np.float64] | list[float],
) -> dict[str, float]:
    """Compute regression validation metrics ``nrmse``, ``r2``, and ``rmse``.

    Definitions:
        RMSE  = sqrt(mean((y_true - y_pred)^2))
        NRMSE = RMSE / (max(y_true) - min(y_true))
        R^2   = 1 - sum((y_true - y_pred)^2) / sum((y_true - mean(y_true))^2)

    Args:
        y_true: Ground-truth / measured temperature series (°C).
        y_pred: Model-predicted temperature series (°C).

    Returns:
        Dictionary ``{"nrmse": ..., "r2": ..., "rmse": ...}``.
    """
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if yt.shape != yp.shape or yt.size == 0:
        raise ValueError("y_true and y_pred must be non-empty arrays with identical shapes")

    err = yt - yp
    rmse = float(np.sqrt(np.mean(err ** 2)))
    span = float(np.max(yt) - np.min(yt))
    nrmse = (rmse / span) if span > 1e-12 else 0.0

    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    r2 = (1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else 1.0
    return {"nrmse": nrmse, "r2": r2, "rmse": rmse}


def fit_fopdt(
    time_s: NDArray[np.float64] | list[float],
    u_heater: NDArray[np.float64] | list[float],
    y_temp: NDArray[np.float64] | list[float],
    t_amb: float,
) -> dict[str, float]:
    """Fit FOPDT model parameters ``(k_c_per_pwm, tau_s, theta_s)`` to step-response data.

    Performs a coarse grid search over candidate delays ``theta_s`` to avoid local
    minima from piecewise-delayed inputs, followed by bounded Levenberg-Marquardt /
    Trust-Region Reflective nonlinear least squares.

    Args:
        time_s: Time vector (s).
        u_heater: Heater PWM input trajectory.
        y_temp: Measured chamber temperature (°C).
        t_amb: Ambient baseline temperature (°C).

    Returns:
        Dictionary ``{"k_c_per_pwm": float, "tau_s": float, "theta_s": float}``.
    """
    t_arr = np.asarray(time_s, dtype=np.float64)
    u_arr = np.asarray(u_heater, dtype=np.float64)
    y_arr = np.asarray(y_temp, dtype=np.float64)

    u_nonzero = u_arr[u_arr > 0.0]
    u_mean = float(np.mean(u_nonzero)) if u_nonzero.size > 0 else 100.0
    dy_total = max(1.0, float(np.max(y_arr) - t_amb))
    k_init = float(np.clip(dy_total / max(1.0, u_mean), 0.02, 2.0))
    tau_init = float(np.clip(0.35 * (t_arr[-1] - t_arr[0]), 2.0, 200.0))

    best_loss = float("inf")
    best_x0 = np.array([k_init, tau_init, 2.0], dtype=np.float64)
    for theta_cand in np.linspace(0.0, 12.0, 25):
        y_hat = simulate_fopdt(t_arr, u_arr, t_amb, k_init, tau_init, float(theta_cand))
        loss = float(np.mean((y_arr - y_hat) ** 2))
        if loss < best_loss:
            best_loss = loss
            best_x0 = np.array([k_init, tau_init, float(theta_cand)], dtype=np.float64)

    def residuals(vec: NDArray[np.float64]) -> NDArray[np.float64]:
        k_val, tau_val, theta_val = float(vec[0]), float(vec[1]), float(vec[2])
        y_hat = simulate_fopdt(t_arr, u_arr, t_amb, k_val, tau_val, theta_val)
        return y_hat - y_arr

    res = optimize.least_squares(
        residuals,
        x0=best_x0,
        bounds=([0.005, 0.5, 0.0], [5.0, 500.0, 30.0]),
        diff_step=np.array([1e-4, 1e-2, 0.05], dtype=np.float64),
    )
    return {
        "k_c_per_pwm": float(res.x[0]),
        "tau_s": float(res.x[1]),
        "theta_s": float(res.x[2]),
    }


def fit_two_state_from_fopdt(
    time_s: NDArray[np.float64] | list[float],
    u_heater: NDArray[np.float64] | list[float],
    u_fan: NDArray[np.float64] | list[float],
    y_temp: NDArray[np.float64] | list[float],
    t_amb: float,
    fopdt_params: dict[str, float],
    split_fraction: float,
) -> dict[str, float]:
    """Identify the 2-state thermal model initialized from FOPDT parameters.

    Uses the ``parameter_split_ch_fraction`` rule to partition total thermal
    capacitance ``C_total = C_h + C_a``:
        C_h = split_fraction * C_total
        C_a = (1 - split_fraction) * C_total

    Because scaling ``(C_h, C_a, G_ha, G_a0, kappa_h, kappa_f)`` uniformly leaves
    the ``(u_h, u_f) -> T_a`` transfer function invariant, ``G_a0`` is anchored at
    ``1.0 W/K`` so ``kappa_h = K_fopdt * G_a0`` and ``C_total ≈ tau_fopdt * G_a0``.
    Skogestad's half-rule initializes ``G_ha`` and ``theta_s``, and bounded
    nonlinear least squares refines all identifiable parameters against the full
    heating + cooling trajectory.

    Args:
        time_s: Time vector (s).
        u_heater: Heater PWM input trajectory.
        u_fan: Cooling fan PWM input trajectory.
        y_temp: Measured chamber temperature (°C).
        t_amb: Ambient baseline temperature (°C).
        fopdt_params: Output from ``fit_fopdt`` (``k_c_per_pwm``, ``tau_s``, ``theta_s``).
        split_fraction: Fraction ``C_h / (C_h + C_a)`` from ``config["sys_id"]["parameter_split_ch_fraction"]``.

    Returns:
        Dictionary containing ``c_h_j_per_k``, ``c_a_j_per_k``, ``g_ha_w_per_k``,
        ``g_a0_w_per_k``, ``kappa_h_w_per_pwm``, ``kappa_f_w_per_k_pwm``, ``theta_s``.
    """
    if not (0.01 < split_fraction < 0.99):
        raise ValueError(f"split_fraction must be in (0.01, 0.99), got {split_fraction}")

    t_arr = np.asarray(time_s, dtype=np.float64)
    u_h_arr = np.asarray(u_heater, dtype=np.float64)
    u_f_arr = np.asarray(u_fan, dtype=np.float64)
    y_arr = np.asarray(y_temp, dtype=np.float64)

    k_fopdt = float(fopdt_params["k_c_per_pwm"])
    tau_fopdt = float(fopdt_params["tau_s"])
    theta_fopdt = float(fopdt_params["theta_s"])

    g_a0_anchor = 1.0
    c_total_init = max(2.0, tau_fopdt * g_a0_anchor)
    c_h_init = split_fraction * c_total_init
    tau_2_init = max(0.5, min(0.15 * tau_fopdt, 0.5 * theta_fopdt + 1.0))
    g_ha_init = float(np.clip(c_h_init / tau_2_init, 0.1, 20.0))
    kappa_h_init = float(np.clip(k_fopdt * g_a0_anchor, 0.01, 5.0))
    theta_init = float(np.clip(theta_fopdt - 0.5 * (c_h_init / g_ha_init), 0.0, 20.0))

    fan_active = bool(np.max(u_f_arr) > 1e-6)
    kappa_f_default = 0.0

    if fan_active:
        x0 = np.array([c_total_init, g_ha_init, kappa_h_init, kappa_f_default, theta_init], dtype=np.float64)
        lower = np.array([1.0, 0.05, 0.005, 1e-4, 0.0], dtype=np.float64)
        upper = np.array([500.0, 50.0, 5.0, 0.5, 25.0], dtype=np.float64)
        diff_step = np.array([1e-2, 1e-3, 1e-4, 1e-5, 0.05], dtype=np.float64)
    else:
        x0 = np.array([c_total_init, g_ha_init, kappa_h_init, theta_init], dtype=np.float64)
        lower = np.array([1.0, 0.05, 0.005, 0.0], dtype=np.float64)
        upper = np.array([500.0, 50.0, 5.0, 25.0], dtype=np.float64)
        diff_step = np.array([1e-2, 1e-3, 1e-4, 0.05], dtype=np.float64)

    def unpack(vec: NDArray[np.float64]) -> dict[str, float]:
        c_tot = float(vec[0])
        g_ha_v = float(vec[1])
        kh_v = float(vec[2])
        if fan_active:
            kf_v = float(vec[3])
            th_v = float(vec[4])
        else:
            kf_v = kappa_f_default
            th_v = float(vec[3])
        return {
            "c_h_j_per_k": split_fraction * c_tot,
            "c_a_j_per_k": (1.0 - split_fraction) * c_tot,
            "g_ha_w_per_k": g_ha_v,
            "g_a0_w_per_k": g_a0_anchor,
            "kappa_h_w_per_pwm": kh_v,
            "kappa_f_w_per_k_pwm": kf_v,
            "theta_s": th_v,
        }

    def residuals(vec: NDArray[np.float64]) -> NDArray[np.float64]:
        p_dict = unpack(vec)
        y_hat = simulate_two_state(t_arr, u_h_arr, u_f_arr, t_amb, p_dict)
        return y_hat - y_arr

    res = optimize.least_squares(
        residuals,
        x0=np.clip(x0, lower + 1e-6, upper - 1e-6),
        bounds=(lower, upper),
        diff_step=diff_step,
    )
    return unpack(res.x)


def compute_imc_pid_gains(fopdt_params: dict[str, float]) -> dict[str, float]:
    """Compute Skogestad IMC PID tuning gains from identified FOPDT parameters.

    Formulas:
        tau_c = 1.0 * theta_fopdt
        Kp    = tau / (K * (tau_c + theta_fopdt))
        Ti    = min(tau, 4.0 * (tau_c + theta_fopdt))
        Ki    = Kp / Ti
        Td    = 0.5 * theta_fopdt
        Kd    = Kp * Td
        Kb    = 1.0 / Ti  (back-calculation anti-windup)
    """
    k_val = float(fopdt_params["k_c_per_pwm"])
    tau = float(fopdt_params["tau_s"])
    theta = max(0.1, float(fopdt_params["theta_s"]))
    tau_c = 1.0 * theta
    kp = tau / (k_val * (tau_c + theta))
    ti = min(tau, 4.0 * (tau_c + theta))
    ki = kp / ti
    td = 0.5 * theta
    kd = kp * td
    kb = 1.0 / ti
    return {"kp": kp, "ki": ki, "kd": kd, "anti_windup_kb": kb}


def _collect_train_from_mock(
    plant: Any,
    ts_s: float,
    step_pwm: int,
    heat_duration_s: float,
    cool_duration_s: float,
    cool_fan_pwm: int,
) -> dict[str, NDArray[np.float64]]:
    """Execute heating + cooling identification trace on a mock plant."""
    heat_steps = max(10, int(round(heat_duration_s / ts_s)))
    cool_steps = max(10, int(round(cool_duration_s / ts_s)))

    t_train: list[float] = []
    uh_train: list[float] = []
    uf_train: list[float] = []
    y_train: list[float] = []

    for k in range(heat_steps + cool_steps):
        if k < heat_steps:
            cmd = ActuatorCommand(heater_pwm=step_pwm, fan_pwm=0)
        else:
            cmd = ActuatorCommand(heater_pwm=0, fan_pwm=cool_fan_pwm)
        pkt = plant.step(cmd, dt_s=ts_s)
        t_train.append(k * ts_s)
        uh_train.append(float(cmd.heater_pwm))
        uf_train.append(float(cmd.fan_pwm))
        y_train.append(float(pkt.temp_c))

    plant.close()
    return {
        "time_s": np.array(t_train, dtype=np.float64),
        "u_heater": np.array(uh_train, dtype=np.float64),
        "u_fan": np.array(uf_train, dtype=np.float64),
        "y_temp": np.array(y_train, dtype=np.float64),
    }


def _write_step_csv(
    path: Path,
    train: dict[str, NDArray[np.float64]],
    val: dict[str, NDArray[np.float64]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["phase", "time_s", "u_heater", "u_fan", "y_temp"])
        for i in range(len(train["time_s"])):
            writer.writerow(
                [
                    "train",
                    f"{train['time_s'][i]:.4f}",
                    f"{train['u_heater'][i]:.2f}",
                    f"{train['u_fan'][i]:.2f}",
                    f"{train['y_temp'][i]:.4f}",
                ]
            )
        for i in range(len(val["time_s"])):
            writer.writerow(
                [
                    "validation",
                    f"{val['time_s'][i]:.4f}",
                    f"{val['u_heater'][i]:.2f}",
                    f"{val['u_fan'][i]:.2f}",
                    f"{val['y_temp'][i]:.4f}",
                ]
            )


def _read_step_csv(
    csv_path: Path,
) -> tuple[dict[str, NDArray[np.float64]], dict[str, NDArray[np.float64]]]:
    t_tr: list[float] = []
    uh_tr: list[float] = []
    uf_tr: list[float] = []
    y_tr: list[float] = []
    t_va: list[float] = []
    uh_va: list[float] = []
    uf_va: list[float] = []
    y_va: list[float] = []

    with csv_path.open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            phase = row.get("phase", "train").strip().lower()
            t_v = float(row["time_s"])
            uh_v = float(row["u_heater"])
            uf_v = float(row.get("u_fan", 0.0))
            y_v = float(row["y_temp"])
            if phase == "validation":
                t_va.append(t_v)
                uh_va.append(uh_v)
                uf_va.append(uf_v)
                y_va.append(y_v)
            else:
                t_tr.append(t_v)
                uh_tr.append(uh_v)
                uf_tr.append(uf_v)
                y_tr.append(y_v)

    if not t_tr:
        raise ValueError(f"No training rows found in CSV: {csv_path}")

    train = {
        "time_s": np.array(t_tr, dtype=np.float64),
        "u_heater": np.array(uh_tr, dtype=np.float64),
        "u_fan": np.array(uf_tr, dtype=np.float64),
        "y_temp": np.array(y_tr, dtype=np.float64),
    }
    if t_va:
        val = {
            "time_s": np.array(t_va, dtype=np.float64),
            "u_heater": np.array(uh_va, dtype=np.float64),
            "u_fan": np.array(uf_va, dtype=np.float64),
            "y_temp": np.array(y_va, dtype=np.float64),
        }
    else:
        val = train
    return train, val


def _format_derivation_markdown(
    fopdt_params: dict[str, float],
    two_state_params: dict[str, float],
    val_metrics: dict[str, float],
    imc_pid: dict[str, float],
    rank: int,
    cond: float,
    l_gain: NDArray[np.float64],
    k_sf: NDArray[np.float64],
    n_bar: float,
    k_d: float,
    residual_threshold_c: float,
    sigma_c: float,
) -> str:
    """Build a Markdown mathematical derivation summary for oral defense & reports."""
    return (
        "# System Identification & Control Synthesis Summary\n\n"
        "## 1. FOPDT Step-Response Fit\n"
        f"- $K = {fopdt_params['k_c_per_pwm']:.4f}\\,^\\circ\\text{{C}}/\\text{{PWM}}$\n"
        f"- $\\tau = {fopdt_params['tau_s']:.3f}\\,\\text{{s}}$\n"
        f"- $\\theta_{{\\text{{fopdt}}}} = {fopdt_params['theta_s']:.3f}\\,\\text{{s}}$\n\n"
        "## 2. Two-State Thermal Energy-Balance Identification\n"
        f"- $C_h = {two_state_params['c_h_j_per_k']:.4f}\\,\\text{{J/K}}$, "
        f"$C_a = {two_state_params['c_a_j_per_k']:.4f}\\,\\text{{J/K}}$\n"
        f"- $G_{{ha}} = {two_state_params['g_ha_w_per_k']:.4f}\\,\\text{{W/K}}$, "
        f"$G_{{a0}} = {two_state_params['g_a0_w_per_k']:.4f}\\,\\text{{W/K}}$\n"
        f"- $\\kappa_h = {two_state_params['kappa_h_w_per_pwm']:.4f}\\,\\text{{W/PWM}}$, "
        f"$\\kappa_f = {two_state_params['kappa_f_w_per_k_pwm']:.5f}\\,\\text{{W/(K\\cdot PWM)}}$\n"
        f"- $\\theta = {two_state_params['theta_s']:.3f}\\,\\text{{s}}$\n\n"
        "## 3. Held-Out Validation (40% PWM Step)\n"
        f"- NRMSE: `{val_metrics['nrmse']:.4f}`\n"
        f"- $R^2$: `{val_metrics['r2']:.5f}`\n"
        f"- RMSE: `{val_metrics['rmse']:.4f} °C`\n\n"
        "## 4. Synthesized Gains & Observer\n"
        f"- IMC PID: $K_p = {imc_pid['kp']:.4f}$, $K_i = {imc_pid['ki']:.4f}$, "
        f"$K_d = {imc_pid['kd']:.4f}$, $K_b = {imc_pid['anti_windup_kb']:.5f}$\n"
        f"- Observability: $\\text{{rank}}(\\mathcal{{O}}) = {rank}$, $\\text{{cond}}(\\mathcal{{O}}) = {cond:.3e}$\n"
        f"- Luenberger gain $L = [{l_gain[0,0]:.4f}, {l_gain[1,0]:.4f}, {l_gain[2,0]:.4f}]^T$\n"
        f"- State Feedback: $K_{{\\text{{sf}}}} = [{k_sf[0,0]:.4f}, {k_sf[0,1]:.4f}]$, "
        f"$N_{{\\text{{bar}}}} = {n_bar:.4f}$, $k_d = {k_d:.4f}$\n"
        f"- Residual calibration: $\\sigma = {sigma_c:.4f}\\,^\\circ\\text{{C}}$, "
        f"$\\tau_{{\\text{{res}}}} = 3.5\\sigma = {residual_threshold_c:.4f}\\,^\\circ\\text{{C}}$\n"
    )


def run_sys_id(
    mode: Literal["mock", "serial", "csv"],
    config_path: str,
    port: str | None = None,
    csv_path: str | None = None,
    write_config: bool = True,
) -> dict[str, Any]:
    """Execute end-to-end step-response identification, validation, and synthesis.

    Args:
        mode: Acquisition mode: ``"mock"``, ``"serial"``, or ``"csv"``.
        config_path: Path to ``config.json``.
        port: Optional serial port override (used when ``mode == "serial"``).
        csv_path: CSV path for reading (``mode == "csv"``) or logging output.
        write_config: If True, persists identified parameters back to ``config_path``.

    Returns:
        Dictionary containing fitted FOPDT & 2-state parameters, validation metrics,
        IMC PID gains, observer/controller matrices, residual threshold, and Markdown summary.
    """
    cfg_file = Path(config_path)
    config = load_config(cfg_file)
    ts_s = float(config["timing"]["ts_s"])
    t_amb = float(config["plant"]["t_amb_c"])
    sys_cfg = config["sys_id"]
    step_pwm = int(sys_cfg["step_pwm"])
    heat_dur = float(sys_cfg["heat_duration_s"])
    cool_dur = float(sys_cfg["cool_duration_s"])
    fan_enabled = bool(config["controller"]["fan"].get("enabled", True))
    cool_fan = int(sys_cfg["cool_fan_pwm"]) if fan_enabled else 0
    val_pwm = int(sys_cfg["validation_pwm"])
    val_dur = float(sys_cfg["validation_duration_s"])
    split_fraction = float(sys_cfg["parameter_split_ch_fraction"])
    export_dir = Path(config["dashboard"]["export_dir"])

    if mode == "mock":
        from mock_plant import MockThermalChamber  # lazy runtime import

        plant_train = MockThermalChamber(config)
        train = _collect_train_from_mock(
            plant_train, ts_s, step_pwm, heat_dur, cool_dur, cool_fan
        )
        plant_val = MockThermalChamber(config)
        val_steps = max(10, int(round(val_dur / ts_s)))
        t_va: list[float] = []
        uh_va: list[float] = []
        uf_va: list[float] = []
        y_va: list[float] = []
        for k in range(val_steps):
            cmd = ActuatorCommand(heater_pwm=val_pwm, fan_pwm=0)
            pkt = plant_val.step(cmd, dt_s=ts_s)
            t_va.append(k * ts_s)
            uh_va.append(float(val_pwm))
            uf_va.append(0.0)
            y_va.append(float(pkt.temp_c))
        plant_val.close()
        val = {
            "time_s": np.array(t_va, dtype=np.float64),
            "u_heater": np.array(uh_va, dtype=np.float64),
            "u_fan": np.array(uf_va, dtype=np.float64),
            "y_temp": np.array(y_va, dtype=np.float64),
        }
        out_csv = Path(csv_path) if csv_path else export_dir / "sys_id_step_data.csv"
        _write_step_csv(out_csv, train, val)

    elif mode == "serial":
        import time as _time
        from hardware_io import SerialPlantIO  # lazy runtime import

        plant_io = SerialPlantIO(config, port_override=port)
        try:
            sentinel = float(config["faults"]["disconnect_sentinel_c"])
            min_valid_t = float(config["faults"]["min_valid_temp_c"])
            max_valid_t = float(config["faults"]["max_valid_temp_c"])
            wait_deadline = _time.perf_counter() + max(
                2.0, 5.0 * float(config["serial"]["link_loss_timeout_ms"]) / 1000.0
            )
            pkt0 = plant_io.read_sensor()
            while _time.perf_counter() < wait_deadline:
                pkt0 = plant_io.read_sensor()
                if (
                    plant_io.get_sync_health().connected
                    and pkt0.temp_c > sentinel
                    and min_valid_t <= pkt0.temp_c <= max_valid_t
                ):
                    break
                _time.sleep(ts_s)
            if not plant_io.get_sync_health().connected:
                raise RuntimeError(
                    f"Serial SysID timed out waiting for MCU connection on '{port or config['serial']['port']}'"
                )
            if pkt0.temp_c <= sentinel or not (min_valid_t <= pkt0.temp_c <= max_valid_t):
                raise RuntimeError(
                    f"Serial SysID aborted: MCU on '{port or config['serial']['port']}' reported invalid/disconnected "
                    f"sensor reading ({pkt0.temp_c:.2f} C). Check MAX6675 wiring (SCK/CS/SO/+5V/GND) and Type-K thermocouple."
                )
            heat_steps = max(10, int(round(heat_dur / ts_s)))
            cool_steps = max(10, int(round(cool_dur / ts_s)))
            val_steps = max(10, int(round(val_dur / ts_s)))
            t_tr: list[float] = []
            uh_tr: list[float] = []
            uf_tr: list[float] = []
            y_tr: list[float] = []
            t0 = _time.perf_counter()
            for k in range(heat_steps + cool_steps):
                deadline = t0 + (k + 1) * ts_s
                cmd = (
                    ActuatorCommand(heater_pwm=step_pwm, fan_pwm=0)
                    if k < heat_steps
                    else ActuatorCommand(heater_pwm=0, fan_pwm=cool_fan)
                )
                plant_io.write_actuators(cmd)
                pkt = plant_io.read_sensor()
                t_tr.append(k * ts_s)
                uh_tr.append(float(cmd.heater_pwm))
                uf_tr.append(float(cmd.fan_pwm))
                y_tr.append(float(pkt.temp_c))
                rem = deadline - _time.perf_counter()
                if rem > 0.0:
                    _time.sleep(rem)
            train = {
                "time_s": np.array(t_tr, dtype=np.float64),
                "u_heater": np.array(uh_tr, dtype=np.float64),
                "u_fan": np.array(uf_tr, dtype=np.float64),
                "y_temp": np.array(y_tr, dtype=np.float64),
            }
            t_va_s: list[float] = []
            uh_va_s: list[float] = []
            uf_va_s: list[float] = []
            y_va_s: list[float] = []
            t1 = _time.perf_counter()
            for k in range(val_steps):
                deadline = t1 + (k + 1) * ts_s
                cmd = ActuatorCommand(heater_pwm=val_pwm, fan_pwm=0)
                plant_io.write_actuators(cmd)
                pkt = plant_io.read_sensor()
                t_va_s.append(k * ts_s)
                uh_va_s.append(float(val_pwm))
                uf_va_s.append(0.0)
                y_va_s.append(float(pkt.temp_c))
                rem = deadline - _time.perf_counter()
                if rem > 0.0:
                    _time.sleep(rem)
            val = {
                "time_s": np.array(t_va_s, dtype=np.float64),
                "u_heater": np.array(uh_va_s, dtype=np.float64),
                "u_fan": np.array(uf_va_s, dtype=np.float64),
                "y_temp": np.array(y_va_s, dtype=np.float64),
            }
        finally:
            plant_io.close()
        out_csv = Path(csv_path) if csv_path else export_dir / "sys_id_step_data.csv"
        _write_step_csv(out_csv, train, val)

    elif mode == "csv":
        if not csv_path:
            raise ValueError("csv_path is required when mode == 'csv'")
        train, val = _read_step_csv(Path(csv_path))
    else:
        raise ValueError(f"Unsupported sys_id mode: {mode}")

    # Validate acquired temperature trajectories before fitting or mutating config.json
    sentinel = float(config["faults"]["disconnect_sentinel_c"])
    min_valid_t = float(config["faults"]["min_valid_temp_c"])
    max_valid_t = float(config["faults"]["max_valid_temp_c"])
    for phase_name, dataset in (("train", train), ("validation", val)):
        y_vals = dataset["y_temp"]
        valid_mask = (
            np.isfinite(y_vals)
            & (y_vals > sentinel)
            & (y_vals >= min_valid_t)
            & (y_vals <= max_valid_t)
        )
        valid_frac = float(np.mean(valid_mask)) if y_vals.size > 0 else 0.0
        if valid_frac < 0.9:
            raise RuntimeError(
                f"SysID aborted: {phase_name} data contains too many invalid/disconnected sensor samples "
                f"(valid={valid_frac * 100:.1f}%). config.json was NOT modified."
            )

    # Isolate heating step segment for FOPDT fitting
    heat_mask = train["u_heater"] > 0.0
    if np.any(heat_mask):
        last_heat_idx = int(np.max(np.where(heat_mask)[0])) + 1
    else:
        last_heat_idx = len(train["time_s"])

    fopdt_params = fit_fopdt(
        train["time_s"][:last_heat_idx],
        train["u_heater"][:last_heat_idx],
        train["y_temp"][:last_heat_idx],
        t_amb,
    )
    two_state_params = fit_two_state_from_fopdt(
        train["time_s"],
        train["u_heater"],
        train["u_fan"],
        train["y_temp"],
        t_amb,
        fopdt_params,
        split_fraction,
    )

    # Held-out validation metrics
    y_val_pred = simulate_two_state(
        val["time_s"],
        val["u_heater"],
        val["u_fan"],
        t_amb,
        two_state_params,
    )
    val_metrics = compute_metrics(val["y_temp"], y_val_pred)
    print(
        f"[SysID] Held-out validation (PWM={val_pwm}): "
        f"NRMSE={val_metrics['nrmse']:.4f}, R^2={val_metrics['r2']:.5f}, RMSE={val_metrics['rmse']:.4f} C"
    )

    # Synthesize IMC PID, L, K_sf, N_bar, k_d, and 3.5*sigma residual threshold
    imc_pid = compute_imc_pid_gains(fopdt_params)
    updated_plant = dict(config["plant"])
    updated_plant.update(two_state_params)

    a_mat, b_mat, c_mat, d_mat = build_continuous_matrices(updated_plant)
    ad, bd, cd, _ = discretize_zoh(a_mat, b_mat, c_mat, d_mat, ts_s)
    rank, cond, _ = check_observability(ad, cd)
    obs_poles = np.array(config["observer"]["poles_rad_s"], dtype=np.float64)
    l_gain, _, _ = design_luenberger_gain(ad, cd, obs_poles, ts_s)
    cl_poles = np.array(config["controller"]["state_feedback"]["closed_loop_poles_rad_s"], dtype=np.float64)
    k_sf, n_bar, k_d, _ = design_state_feedback(ad, bd, cd, cl_poles, ts_s)

    sigma_mult = float(config["faults"]["residual_sigma_multiplier"])
    sigma_c = float(np.std(val["y_temp"] - y_val_pred))
    min_quant = float(config["mock"]["sensor_quantization_c"])
    residual_threshold_c = max(min_quant, sigma_mult * sigma_c)

    derivation_md = _format_derivation_markdown(
        fopdt_params,
        two_state_params,
        val_metrics,
        imc_pid,
        rank,
        cond,
        l_gain,
        k_sf,
        n_bar,
        k_d,
        residual_threshold_c,
        sigma_c,
    )

    if write_config:
        new_cfg = json.loads(json.dumps(config))
        new_cfg["plant"].update(two_state_params)
        new_cfg["fopdt"]["k_c_per_pwm"] = fopdt_params["k_c_per_pwm"]
        new_cfg["fopdt"]["tau_s"] = fopdt_params["tau_s"]
        new_cfg["fopdt"]["theta_s"] = fopdt_params["theta_s"]
        new_cfg["controller"]["pid"]["kp"] = imc_pid["kp"]
        new_cfg["controller"]["pid"]["ki"] = imc_pid["ki"]
        new_cfg["controller"]["pid"]["kd"] = imc_pid["kd"]
        new_cfg["controller"]["pid"]["anti_windup_kb"] = imc_pid["anti_windup_kb"]
        new_cfg["faults"]["residual_threshold_c"] = residual_threshold_c
        if mode == "serial":
            from datetime import datetime, timezone

            new_cfg["sys_id"]["hardware_calibrated"] = True
            new_cfg["sys_id"]["calibrated_port"] = str(port or config["serial"]["port"])
            new_cfg["sys_id"]["calibrated_at"] = datetime.now(timezone.utc).isoformat()
        validate_config(new_cfg)
        cfg_file.write_text(json.dumps(new_cfg, indent=2) + "\n", encoding="utf-8")

        summary_path = export_dir / "sys_id_derivation.md"
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(derivation_md, encoding="utf-8")

    return {
        "fopdt": fopdt_params,
        "two_state": two_state_params,
        "validation_metrics": val_metrics,
        "imc_pid": imc_pid,
        "rank": rank,
        "cond": cond,
        "L": l_gain,
        "K_sf": k_sf,
        "N_bar": n_bar,
        "k_d": k_d,
        "residual_threshold_c": residual_threshold_c,
        "derivation_markdown": derivation_md,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Thermal Chamber Step-Response System Identification")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--mock", action="store_true", help="Run SysID against MockThermalChamber")
    group.add_argument("--port", type=str, help="Run SysID over serial/socket port")
    group.add_argument("--from-csv", type=str, help="Run offline SysID from CSV file")
    parser.add_argument("--config", type=str, default="config.json", help="Path to config.json")
    parser.add_argument("--csv-out", type=str, default=None, help="Optional CSV output path")
    parser.add_argument(
        "--no-write-config",
        action="store_true",
        help="Do not overwrite config.json or write summary markdown",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    if args.mock:
        run_sys_id("mock", args.config, csv_path=args.csv_out, write_config=not args.no_write_config)
    elif args.port:
        run_sys_id(
            "serial",
            args.config,
            port=args.port,
            csv_path=args.csv_out,
            write_config=not args.no_write_config,
        )
    else:
        run_sys_id(
            "csv",
            args.config,
            csv_path=args.from_csv,
            write_config=not args.no_write_config,
        )
