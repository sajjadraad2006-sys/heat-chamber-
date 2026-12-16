"""Control math, state-space discretization, Luenberger observer, FOPDT predictor,
controllers, bumpless transfer, and fault isolation for the Thermal Chamber Digital Twin.

Canonical state vector (public absolute engineering units):
    x = [T_h, T_a, d]^T
    - T_h: unmeasured internal heater core temperature (°C)
    - T_a: measured chamber air temperature (°C)
    - d:   lumped external disturbance / unmodeled heat-loss power (W)

Internal LTI state-space deviation coordinates:
    x_tilde = [T_h - T_amb, T_a - T_amb, d]^T
    u       = [u_heater, u_fan]^T in [0, 255]^2
    y_tilde = T_a - T_amb

Transport dead time `theta_s` is modeled strictly via an Input Delay Buffer
(`collections.deque`) outside the state matrix `A` so that the 3x3 observability
matrix remains well-conditioned with `rank == 3`.
"""

from __future__ import annotations

import collections
import math
import time
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy import signal

from contracts import (
    VALID_CONTROLLER_MODES,
    ActuatorCommand,
    ControllerMode,
    FaultStatus,
    SensorPacket,
    TelemetryRecord,
    validate_config,
)


def build_continuous_matrices(
    plant_cfg: dict[str, Any],
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """Construct the continuous-time augmented state-space matrices `(A, B, C, D)`.

    Physical energy-balance ODEs (deviation from ambient ``T_amb``):
        C_h * dT_h/dt = -G_ha * (T_h - T_a) + kappa_h * u_h(t - theta)
        C_a * dT_a/dt =  G_ha * (T_h - T_a) - (G_a0 + kappa_f * u_f(t - theta)) * (T_a - T_amb) + d(t)
        dd/dt         =  0  (random-walk disturbance state)

    Fan linearization around operating point ``(T_a_nom, u_f_nom)``:
        G_a_nom = G_a0 + kappa_f * u_f_nom   [W/K]
        b_f     = kappa_f * (T_a_nom - T_amb) / C_a   [°C / (s * PWM)]

    Args:
        plant_cfg: Validated ``config["plant"]`` dictionary.

    Returns:
        Tuple ``(A, B, C, D)`` with shapes ``(3, 3)``, ``(3, 2)``, ``(1, 3)``, ``(1, 2)``.
    """
    c_h = float(plant_cfg["c_h_j_per_k"])
    c_a = float(plant_cfg["c_a_j_per_k"])
    g_ha = float(plant_cfg["g_ha_w_per_k"])
    g_a0 = float(plant_cfg["g_a0_w_per_k"])
    kappa_h = float(plant_cfg["kappa_h_w_per_pwm"])
    kappa_f = float(plant_cfg["kappa_f_w_per_k_pwm"])
    t_amb = float(plant_cfg["t_amb_c"])
    t_a_nom = float(plant_cfg["t_a_nom_c"])
    u_f_nom = float(plant_cfg["u_f_nom_pwm"])

    g_a_nom = g_a0 + kappa_f * u_f_nom
    b_f = kappa_f * (t_a_nom - t_amb) / c_a

    a_mat = np.array(
        [
            [-g_ha / c_h, g_ha / c_h, 0.0],
            [g_ha / c_a, -(g_ha + g_a_nom) / c_a, 1.0 / c_a],
            [0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    b_mat = np.array(
        [
            [kappa_h / c_h, 0.0],
            [0.0, -b_f],
            [0.0, 0.0],
        ],
        dtype=np.float64,
    )
    c_mat = np.array([[0.0, 1.0, 0.0]], dtype=np.float64)
    d_mat = np.array([[0.0, 0.0]], dtype=np.float64)
    return a_mat, b_mat, c_mat, d_mat


def discretize_zoh(
    a_mat: NDArray[np.float64],
    b_mat: NDArray[np.float64],
    c_mat: NDArray[np.float64],
    d_mat: NDArray[np.float64],
    ts_s: float,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """Compute exact Zero-Order-Hold (ZOH) discretization at sample time ``ts_s``.

    Uses matrix exponential equivalence via ``scipy.signal.cont2discrete(..., method="zoh")``:
        x_tilde[k+1] = Ad * x_tilde[k] + Bd * u_delayed[k]
        y_tilde[k]   = Cd * x_tilde[k] + Dd * u_delayed[k]

    Args:
        a_mat: Continuous state matrix ``A`` (3x3).
        b_mat: Continuous input matrix ``B`` (3x2).
        c_mat: Continuous output matrix ``C`` (1x3).
        d_mat: Continuous feedthrough matrix ``D`` (1x2).
        ts_s: Sampling period in seconds (``> 0``).

    Returns:
        Tuple ``(Ad, Bd, Cd, Dd)`` of float64 arrays.
    """
    ad, bd, cd, dd, _ = signal.cont2discrete((a_mat, b_mat, c_mat, d_mat), ts_s, method="zoh")
    return (
        np.asarray(ad, dtype=np.float64),
        np.asarray(bd, dtype=np.float64),
        np.asarray(cd, dtype=np.float64),
        np.asarray(dd, dtype=np.float64),
    )


def check_observability(
    ad: NDArray[np.float64],
    cd: NDArray[np.float64],
) -> tuple[int, float, NDArray[np.float64]]:
    """Evaluate Kalman observability of the 3-state discrete pair ``(Ad, Cd)``.

    Constructs ``O = [Cd; Cd @ Ad; Cd @ Ad^2]`` (3x3) and verifies full rank ``3``.

    Args:
        ad: Discrete state matrix ``Ad`` (3x3).
        cd: Discrete output matrix ``Cd`` (1x3).

    Returns:
        Tuple ``(rank, cond, O)``.

    Raises:
        RuntimeError: If ``rank != 3`` (unobservable plant/sensor configuration).
    """
    obsv = np.vstack([cd, cd @ ad, cd @ ad @ ad])
    rank = int(np.linalg.matrix_rank(obsv))
    cond = float(np.linalg.cond(obsv))
    if rank != 3:
        raise RuntimeError(
            f"Augmented discrete system is not fully observable: rank={rank} != 3 (cond={cond:.3e})"
        )
    return rank, cond, obsv


def design_luenberger_gain(
    ad: NDArray[np.float64],
    cd: NDArray[np.float64],
    poles_rad_s: NDArray[np.float64],
    ts_s: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Design the discrete Luenberger observer gain ``L`` via dual pole placement.

    Continuous-equivalent poles ``p_i`` (rad/s) are mapped to the Z-plane via
    ``z_i = exp(p_i * Ts)``. Gain ``L`` is obtained from ``place_poles(Ad.T, Cd.T, z_i)``
    such that ``eig(Ad - L @ Cd) == z_i``. Both single-rate ``(Ad - L @ Cd)`` and
    multi-rate ``Ad @ (Ad - L @ Cd)`` error transitions are verified Schur-stable.

    Args:
        ad: Discrete 3x3 state matrix.
        cd: Discrete 1x3 output matrix.
        poles_rad_s: Desired continuous-time observer poles (3 negative values, rad/s).
        ts_s: Sampling time ``Ts`` (s).

    Returns:
        Tuple ``(L, obs_eigs, obs_eigs_multirate)`` where ``L`` has shape ``(3, 1)``.

    Raises:
        RuntimeError: If either single-rate or multi-rate observer eigenvalues are unstable.
    """
    z_poles = np.exp(poles_rad_s * ts_s)
    placed = signal.place_poles(ad.T, cd.T, z_poles)
    l_gain = np.asarray(placed.gain_matrix.T, dtype=np.float64)

    a_err = ad - l_gain @ cd
    obs_eigs = np.linalg.eigvals(a_err)
    obs_eigs_multirate = np.linalg.eigvals(ad @ a_err)

    max_single = float(np.max(np.abs(obs_eigs)))
    max_multi = float(np.max(np.abs(obs_eigs_multirate)))
    if max_single >= 1.0 or max_multi >= 1.0:
        raise RuntimeError(
            f"Observer gain L failed Schur stability check: "
            f"max|eig(Ad-LCd)|={max_single:.6f}, max|eig(Ad(Ad-LCd))|={max_multi:.6f}"
        )
    return l_gain, obs_eigs, obs_eigs_multirate


def design_state_feedback(
    ad: NDArray[np.float64],
    bd: NDArray[np.float64],
    cd: NDArray[np.float64],
    cl_poles_rad_s: NDArray[np.float64],
    ts_s: float,
) -> tuple[NDArray[np.float64], float, float, NDArray[np.float64]]:
    """Design discrete state-feedback gain ``K_sf``, reference gain ``N_bar``, and
    exact discrete disturbance cancellation gain ``k_d``.

    Control law (deviation coordinates):
        u_h = -K_sf @ x_hat_dev[:2] + N_bar * (r - T_amb) + k_d * d_hat

    1. ``K_sf`` places ``eig(Ad2 - Bd2 @ K_sf) = exp(cl_poles_rad_s * Ts)`` on the
       2-state heater/air subsystem ``(Ad[:2, :2], Bd[:2, 0:1])``.
    2. ``N_bar = 1 / (Cd2 @ (I - (Ad2 - Bd2 @ K_sf))^{-1} @ Bd2)`` yields unit DC gain
       from ``(r - T_amb)`` to ``(T_a - T_amb)``.
    3. Exact discrete disturbance steady-state shift ``(dx_ss, du_ss)`` solves:
           [[Ad2 - I, Bd2], [Cd2, 0]] * [dx_ss; du_ss] = [-Ad[:2, 2]; 0]
       yielding ``k_d = du_ss + K_sf @ dx_ss`` for zero steady-state output error
       under arbitrary constant disturbance ``d``.

    Args:
        ad: Discrete 3x3 state matrix.
        bd: Discrete 3x2 input matrix.
        cd: Discrete 1x3 output matrix.
        cl_poles_rad_s: Desired continuous closed-loop poles (2 negative values, rad/s).
        ts_s: Sampling time ``Ts`` (s).

    Returns:
        Tuple ``(K_sf, N_bar, k_d, cl_eigs)``.

    Raises:
        RuntimeError: If closed-loop poles are outside the unit circle.
    """
    ad2 = ad[:2, :2]
    bd2 = bd[:2, 0:1]
    cd2 = cd[:, :2]

    z_cl = np.exp(cl_poles_rad_s * ts_s)
    placed = signal.place_poles(ad2, bd2, z_cl)
    k_sf = np.asarray(placed.gain_matrix, dtype=np.float64)

    a_cl = ad2 - bd2 @ k_sf
    cl_eigs = np.linalg.eigvals(a_cl)
    if float(np.max(np.abs(cl_eigs))) >= 1.0:
        raise RuntimeError(
            f"State-feedback closed-loop poles unstable: max|eig|={np.max(np.abs(cl_eigs)):.6f}"
        )

    dc_gain = float((cd2 @ np.linalg.inv(np.eye(2, dtype=np.float64) - a_cl) @ bd2)[0, 0])
    n_bar = 1.0 / dc_gain

    aug_mat = np.block(
        [
            [ad2 - np.eye(2, dtype=np.float64), bd2],
            [cd2, np.zeros((1, 1), dtype=np.float64)],
        ]
    )
    rhs = np.concatenate([-ad[:2, 2], np.array([0.0], dtype=np.float64)])
    sol = np.linalg.solve(aug_mat, rhs)
    dx_ss = sol[:2]
    du_ss = float(sol[2])
    k_d = float(du_ss + (k_sf @ dx_ss)[0])
    return k_sf, n_bar, k_d, cl_eigs


class DigitalTwinEngine:
    """Real-time control and fault-isolation engine for the Thermal Chamber Digital Twin.

    Combines:
    - Exact ZOH 3-state augmented Luenberger observer with input delay buffer and
      multi-rate ``is_fresh`` innovation gating.
    - Parallel FOPDT model and 18 s forward horizon rollout for Predictive Overshoot Prevention.
    - IMC PID (derivative-on-measurement with 1st-order LPF + back-calculation anti-windup)
      and Discrete State-Feedback with exact ``N_bar`` and ``k_d`` cancellation.
    - Bumpless transfer across ``PLAIN_PID <-> PREDICTIVE_PID <-> STATE_FEEDBACK`` and
      ``Normal <-> FAIL-SAFE VIRTUAL MODE``.
    - Full Fault Isolation Decision Table (``OVERHEAT``, ``FAIL-SAFE VIRTUAL MODE``,
      ``HEAT LEAK DETECTED``, ``OVERSHOOT PREDICTED``, ``NORMAL``).
    """

    def __init__(self, config: dict[str, Any]) -> None:
        """Initialize matrices, observer, controllers, delay buffers, and fault monitors.

        Args:
            config: Configuration dictionary matching ``config.json`` schema.
        """
        self._config: dict[str, Any] = validate_config(config)
        timing = self._config["timing"]
        plant = self._config["plant"]
        fopdt = self._config["fopdt"]
        obs = self._config["observer"]
        ctrl = self._config["controller"]
        pid_cfg = ctrl["pid"]
        pred_cfg = ctrl["predictive"]
        sf_cfg = ctrl["state_feedback"]
        fan_cfg = ctrl["fan"]
        faults = self._config["faults"]
        serial_cfg = self._config["serial"]

        self._ts: float = float(timing["ts_s"])
        self._t_amb: float = float(plant["t_amb_c"])
        self._theta_s: float = float(plant["theta_s"])

        # Continuous -> Exact ZOH discrete matrices
        self._A, self._B, self._C, self._D = build_continuous_matrices(plant)
        self._Ad, self._Bd, self._Cd, self._Dd = discretize_zoh(
            self._A, self._B, self._C, self._D, self._ts
        )
        self._rank, self._cond, self._obsv = check_observability(self._Ad, self._Cd)

        # Luenberger observer poles & speed bounds
        self._base_obs_poles: NDArray[np.float64] = np.array(
            obs["poles_rad_s"], dtype=np.float64
        )
        self._pole_speed_min: float = float(obs["pole_speed_min"])
        self._pole_speed_max: float = float(obs["pole_speed_max"])
        self._pole_speed_multiplier: float = 1.0
        self._L, self._obs_eigs, self._obs_eigs_multirate = design_luenberger_gain(
            self._Ad, self._Cd, self._base_obs_poles, self._ts
        )

        # State-feedback design on 2-state subsystem
        self._cl_poles_rad_s: NDArray[np.float64] = np.array(
            sf_cfg["closed_loop_poles_rad_s"], dtype=np.float64
        )
        self._K_sf, self._N_bar, self._k_d, self._cl_eigs = design_state_feedback(
            self._Ad, self._Bd, self._Cd, self._cl_poles_rad_s, self._ts
        )
        self._bumpless_tau_s: float = float(sf_cfg["bumpless_tau_s"])
        self._bumpless_max_step_pwm: float = float(sf_cfg["bumpless_max_step_pwm"])

        # Input delay buffer (strictly external to A/Ad)
        self._delay_steps: int = int(round(self._theta_s / self._ts))
        self._delay_buf: collections.deque[tuple[float, float]] = collections.deque(
            [(0.0, 0.0)] * self._delay_steps,
            maxlen=max(1, self._delay_steps),
        )

        # FOPDT parallel model & predictive horizon
        self._fopdt_k: float = float(fopdt["k_c_per_pwm"])
        self._fopdt_tau: float = float(fopdt["tau_s"])
        self._fopdt_theta: float = float(fopdt["theta_s"])
        self._horizon_s: float = float(fopdt["horizon_s"])
        self._horizon_steps: int = max(1, int(round(self._horizon_s / self._ts)))
        self._a_fopdt: float = math.exp(-self._ts / self._fopdt_tau)
        self._b_fopdt: float = self._fopdt_k * (1.0 - self._a_fopdt)
        self._fopdt_delay_steps: int = int(round(self._fopdt_theta / self._ts))
        self._fopdt_delay_buf: collections.deque[float] = collections.deque(
            [0.0] * self._fopdt_delay_steps,
            maxlen=max(1, self._fopdt_delay_steps),
        )

        # Controller limits & parameters
        self._controller_mode: ControllerMode = ctrl["default_mode"]
        self._setpoint_min_c: float = float(ctrl["setpoint_min_c"])
        self._setpoint_max_c: float = float(ctrl["setpoint_max_c"])
        self._heater_pwm_min: int = int(ctrl["heater_pwm_min"])
        self._heater_pwm_max: int = int(ctrl["heater_pwm_max"])
        self._fan_pwm_min: int = int(ctrl["fan_pwm_min"])
        self._fan_pwm_max: int = int(ctrl["fan_pwm_max"])

        self._kp: float = float(pid_cfg["kp"])
        self._ki: float = float(pid_cfg["ki"])
        self._kd: float = float(pid_cfg["kd"])
        self._d_filter_tau_s: float = float(pid_cfg["d_filter_tau_s"])
        self._kb: float = float(pid_cfg["anti_windup_kb"])

        self._predictive_enabled: bool = bool(pred_cfg["enabled"])
        self._pred_margin_c: float = float(pred_cfg["margin_c"])
        self._pred_alpha: float = float(pred_cfg["alpha"])
        self._pred_hyst_c: float = float(pred_cfg["hysteresis_c"])
        self._pred_slew_c_per_s: float = float(pred_cfg["setpoint_rate_limit_c_per_s"])

        self._fan_enabled: bool = bool(fan_cfg.get("enabled", True))
        self._fan_on_margin_c: float = float(fan_cfg["on_margin_c"])
        self._fan_off_margin_c: float = float(fan_cfg["off_margin_c"])
        self._fan_auto_pwm: int = int(fan_cfg["auto_pwm"])

        # Fault isolation & safety parameters
        self._residual_threshold_c: float = float(faults["residual_threshold_c"])
        self._disconnect_sentinel_c: float = float(faults["disconnect_sentinel_c"])
        self._disconnect_debounce_samples: int = int(faults["disconnect_debounce_samples"])
        self._min_valid_temp_c: float = float(faults["min_valid_temp_c"])
        self._max_valid_temp_c: float = float(faults["max_valid_temp_c"])
        self._max_phys_rate_c_per_s: float = float(faults["max_phys_rate_c_per_s"])
        self._freeze_window_samples: int = int(faults["freeze_window_samples"])
        self._freeze_std_eps_c: float = float(faults["freeze_std_eps_c"])
        self._freeze_model_delta_c: float = float(faults["freeze_model_delta_c"])
        self._heat_leak_d_threshold_w: float = float(faults["heat_leak_d_threshold_w"])
        self._heat_leak_debounce_samples: int = int(faults["heat_leak_debounce_samples"])
        self._heat_leak_ema_alpha: float = float(faults["heat_leak_ema_alpha"])
        self._heat_leak_max_residual_c: float = float(faults["heat_leak_max_residual_c"])
        self._overheat_d_threshold_w: float = float(faults["overheat_d_threshold_w"])
        self._overheat_setpoint_margin_c: float = float(faults["overheat_setpoint_margin_c"])
        self._overheat_debounce_samples: int = int(faults["overheat_debounce_samples"])
        self._t_warn_c: float = float(faults["t_warn_c"])
        self._t_max_c: float = float(faults["t_max_c"])
        self._virtual_mode_max_heater_pwm: int = int(faults["virtual_mode_max_heater_pwm"])
        self._virtual_mode_max_duration_s: float = float(faults["virtual_mode_max_duration_s"])
        self._recovery_valid_samples: int = int(faults["recovery_valid_samples"])

        self._safe_heater_pwm: int = int(serial_cfg["safe_heater_pwm"])
        self._safe_fan_pwm: int = int(serial_cfg["safe_fan_pwm"])

        # Mutable runtime states (initialized via reset)
        self._x_hat_dev: NDArray[np.float64] = np.zeros(3, dtype=np.float64)
        self._y_fopdt_dev: float = 0.0
        self._pid_integral: float = 0.0
        self._pid_d_filt: float = 0.0
        self._pid_y_prev: float = self._t_amb
        self._u_bump: float = 0.0
        self._pending_bumpless_mode_from: ControllerMode | None = None
        self._pending_bumpless_align: bool = False
        self._r_adj: float | None = None
        self._pred_active: bool = False
        self._fan_on: bool = False
        self._last_heater_pwm: int = 0
        self._last_heater_pwm_float: float = 0.0
        self._last_fan_pwm: int = 0
        self._last_y_ctrl_was_meas: bool = True
        self._effective_heater_max: float = float(self._heater_pwm_max)
        self._tick_count: int = 0
        self._sim_time_s: float = 0.0

        # Fault state trackers
        self._last_valid_y_c: float | None = None
        self._time_since_last_valid_s: float = 0.0
        self._bad_packet_count: int = 0
        self._freeze_window: collections.deque[tuple[float, float, float]] = collections.deque(
            maxlen=self._freeze_window_samples
        )
        self._virtual_mode_active: bool = False
        self._virtual_mode_elapsed_s: float = 0.0
        self._virtual_watchdog_expired: bool = False
        self._virtual_reason: str = ""
        self._frozen_value_c: float = 0.0
        self._recovery_valid_count: int = 0
        self._recovery_window: collections.deque[float] = collections.deque(
            maxlen=self._freeze_window_samples
        )
        self._heat_leak_count: int = 0
        self._heat_leak_d_ema: float = 0.0
        self._overheat_count: int = 0

        self.reset()

    def reset(self, initial_temp_c: float | None = None) -> None:
        """Reset observer states, delay buffers, controllers, and fault latches.

        Args:
            initial_temp_c: Optional initial chamber/heater temperature (°C).
                Defaults to ``T_amb`` from configuration.
        """
        init_abs = self._t_amb if initial_temp_c is None else float(initial_temp_c)
        init_dev = init_abs - self._t_amb

        self._x_hat_dev = np.array([init_dev, init_dev, 0.0], dtype=np.float64)
        self._y_fopdt_dev = init_dev

        self._delay_buf.clear()
        for _ in range(self._delay_steps):
            self._delay_buf.append((0.0, 0.0))

        self._fopdt_delay_buf.clear()
        for _ in range(self._fopdt_delay_steps):
            self._fopdt_delay_buf.append(0.0)

        self._pid_integral = 0.0
        self._pid_d_filt = 0.0
        self._pid_y_prev = init_abs
        self._u_bump = 0.0
        self._pending_bumpless_mode_from = None
        self._pending_bumpless_align = False
        self._r_adj = None
        self._pred_active = False
        self._fan_on = False
        self._last_heater_pwm = 0
        self._last_heater_pwm_float = 0.0
        self._last_fan_pwm = 0
        self._last_y_ctrl_was_meas = True
        self._effective_heater_max = float(self._heater_pwm_max)
        self._tick_count = 0
        self._sim_time_s = 0.0

        self._last_valid_y_c = None
        self._time_since_last_valid_s = 0.0
        self._bad_packet_count = 0
        self._freeze_window.clear()
        self._virtual_mode_active = False
        self._virtual_mode_elapsed_s = 0.0
        self._virtual_watchdog_expired = False
        self._virtual_reason = ""
        self._frozen_value_c = 0.0
        self._recovery_valid_count = 0
        self._recovery_window.clear()
        self._heat_leak_count = 0
        self._heat_leak_d_ema = 0.0
        self._overheat_count = 0

    def set_controller_mode(self, mode: ControllerMode) -> None:
        """Switch active control law with bumpless transfer alignment on the next step.

        Args:
            mode: One of ``"PLAIN_PID"``, ``"PREDICTIVE_PID"``, or ``"STATE_FEEDBACK"``.

        Raises:
            ValueError: If ``mode`` is not a valid controller mode.
        """
        if mode not in VALID_CONTROLLER_MODES:
            raise ValueError(f"Invalid controller mode '{mode}'; expected {VALID_CONTROLLER_MODES}")
        if mode == self._controller_mode:
            return
        prev_mode = self._controller_mode
        self._controller_mode = mode
        if self._tick_count > 0:
            self._pending_bumpless_mode_from = prev_mode
            self._pending_bumpless_align = True

    def set_pid_gains(self, kp: float, ki: float, kd: float) -> None:
        """Update PID gains at runtime with non-negativity validation.

        Back-calculation anti-windup gain is updated consistently as ``kb = ki / kp``
        (i.e. ``1 / Ti``) whenever ``kp > 0``.

        Args:
            kp: Proportional gain (PWM / °C).
            ki: Integral gain (PWM / (°C * s)).
            kd: Derivative gain (PWM * s / °C).

        Raises:
            ValueError: If any gain is negative or non-finite.
        """
        for name, val in (("kp", kp), ("ki", ki), ("kd", kd)):
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(f"PID gain '{name}' must be finite and >= 0, got {val}")
        self._kp = float(kp)
        self._ki = float(ki)
        self._kd = float(kd)
        self._kb = (self._ki / self._kp) if self._kp > 0.0 else 0.0

    def set_observer_speed(self, speed_multiplier: float) -> None:
        """Scale Luenberger observer continuous poles by ``speed_multiplier`` and recompute ``L``.

        Validates ``speed_multiplier`` within ``[pole_speed_min, pole_speed_max]``,
        recomputes ``L = place_poles(Ad.T, Cd.T, exp(base_poles * speed * Ts)).gain_matrix.T``,
        and asserts Schur stability for both single-rate ``(Ad - L @ Cd)`` and
        multi-rate ``Ad @ (Ad - L @ Cd)`` transitions.

        Args:
            speed_multiplier: Pole speed scaling factor.

        Raises:
            ValueError: If ``speed_multiplier`` is outside ``[pole_speed_min, pole_speed_max]``.
            RuntimeError: If resulting observer eigenvalues violate Schur stability.
        """
        if not math.isfinite(speed_multiplier) or not (
            self._pole_speed_min <= speed_multiplier <= self._pole_speed_max
        ):
            raise ValueError(
                f"Observer speed_multiplier={speed_multiplier} out of range "
                f"[{self._pole_speed_min}, {self._pole_speed_max}]"
            )
        scaled_poles = self._base_obs_poles * float(speed_multiplier)
        l_gain, obs_eigs, obs_eigs_multi = design_luenberger_gain(
            self._Ad, self._Cd, scaled_poles, self._ts
        )
        self._L = l_gain
        self._obs_eigs = obs_eigs
        self._obs_eigs_multirate = obs_eigs_multi
        self._pole_speed_multiplier = float(speed_multiplier)

    def get_diagnostics(self) -> dict[str, Any]:
        """Return linear-algebraic, physical, FOPDT, PID, and pole diagnostics.

        Returns:
            Dictionary containing ``rank``, ``cond``, ``A``, ``B``, ``C``,
            ``Ad``, ``Bd``, ``Cd``, ``L``, ``K_sf``, ``N_bar``, ``k_d``,
            ``obs_eigs``, ``obs_eigs_multirate``, ``cl_eigs``,
            ``obs_max_eig``, ``obs_max_eig_multirate``, ``cl_max_eig``,
            ``pole_speed_multiplier``, ``ts_s``, ``physical``, ``fopdt``, and ``pid``.
        """
        plant_cfg = self._config["plant"]
        c_a = float(plant_cfg["c_a_j_per_k"])
        kappa_f = float(plant_cfg["kappa_f_w_per_k_pwm"])
        t_amb = float(plant_cfg["t_amb_c"])
        t_a_nom = float(plant_cfg["t_a_nom_c"])
        b_f = kappa_f * (t_a_nom - t_amb) / c_a

        return {
            "rank": self._rank,
            "cond": self._cond,
            "A": self._A.copy(),
            "B": self._B.copy(),
            "C": self._C.copy(),
            "Ad": self._Ad.copy(),
            "Bd": self._Bd.copy(),
            "Cd": self._Cd.copy(),
            "L": self._L.copy(),
            "K_sf": self._K_sf.copy(),
            "N_bar": self._N_bar,
            "k_d": self._k_d,
            "obs_eigs": self._obs_eigs.copy(),
            "obs_eigs_multirate": self._obs_eigs_multirate.copy(),
            "cl_eigs": self._cl_eigs.copy(),
            "obs_max_eig": float(np.max(np.abs(self._obs_eigs))),
            "obs_max_eig_multirate": float(np.max(np.abs(self._obs_eigs_multirate))),
            "cl_max_eig": float(np.max(np.abs(self._cl_eigs))),
            "pole_speed_multiplier": self._pole_speed_multiplier,
            "ts_s": self._ts,
            "fan_enabled": self._fan_enabled,
            "physical": {
                "c_h_j_per_k": float(plant_cfg["c_h_j_per_k"]),
                "c_a_j_per_k": c_a,
                "g_ha_w_per_k": float(plant_cfg["g_ha_w_per_k"]),
                "g_a0_w_per_k": float(plant_cfg["g_a0_w_per_k"]),
                "kappa_h_w_per_pwm": float(plant_cfg["kappa_h_w_per_pwm"]),
                "kappa_f_w_per_k_pwm": kappa_f,
                "b_f_c_per_s_pwm": b_f,
                "theta_s": self._theta_s,
                "t_amb_c": t_amb,
            },
            "fopdt": {
                "k_c_per_pwm": float(self._fopdt_k),
                "tau_s": float(self._fopdt_tau),
                "theta_s": float(self._fopdt_theta),
                "horizon_s": float(self._horizon_s),
            },
            "pid": {
                "kp": float(self._kp),
                "ki": float(self._ki),
                "kd": float(self._kd),
            },
        }

    def _rollout_fopdt_horizon(
        self,
        y_start_c: float,
        base_time_s: float,
        dt: float,
    ) -> tuple[tuple[float, ...], tuple[float, ...], float]:
        """Roll forward the FOPDT parallel predictor over ``horizon_s``.

        Starts from current control feedback ``y_start_c`` (in deviation coordinates),
        replays all remaining heater commands queued in ``_fopdt_delay_buf`` followed
        by the current held heater command ``_last_heater_pwm_float``.

        Returns:
            Tuple ``(horizon_t_s, horizon_y_c, y_max_pred_c)``.
        """
        y_roll_dev = y_start_c - self._t_amb
        buf_list = list(self._fopdt_delay_buf) if self._fopdt_delay_steps > 0 else []
        n_buf = len(buf_list)
        u_hold = self._last_heater_pwm_float

        t_vals: list[float] = []
        y_vals: list[float] = []
        y_max = y_start_c

        for j in range(self._horizon_steps):
            u_j = buf_list[j] if j < n_buf else u_hold
            y_roll_dev = self._a_fopdt * y_roll_dev + self._b_fopdt * u_j
            y_abs = self._t_amb + y_roll_dev
            t_vals.append(round(base_time_s + (j + 1) * dt, 4))
            y_vals.append(y_abs)
            if y_abs > y_max:
                y_max = y_abs

        return tuple(t_vals), tuple(y_vals), y_max

    def _compute_predictive_setpoint(
        self,
        setpoint_c: float,
        y_max_pred_c: float,
        dt: float,
    ) -> float:
        """Compute rate-limited predictive adjusted setpoint ``r_adj`` with hysteresis."""
        if self._r_adj is None:
            self._r_adj = setpoint_c

        if self._controller_mode == "PREDICTIVE_PID" and self._predictive_enabled:
            if not self._pred_active and y_max_pred_c > setpoint_c + self._pred_margin_c:
                self._pred_active = True
            elif self._pred_active and y_max_pred_c < setpoint_c + self._pred_margin_c - self._pred_hyst_c:
                self._pred_active = False

            if self._pred_active:
                excess = max(0.0, y_max_pred_c - setpoint_c)
                r_des = max(self._setpoint_min_c, setpoint_c - self._pred_alpha * excess)
            else:
                r_des = setpoint_c
        else:
            self._pred_active = False
            r_des = setpoint_c

        max_delta = self._pred_slew_c_per_s * dt
        delta = max(-max_delta, min(max_delta, r_des - self._r_adj))
        self._r_adj = self._r_adj + delta
        return self._r_adj

    def _enter_virtual_mode(self, reason: str) -> None:
        """Transition into FAIL-SAFE VIRTUAL MODE with bumpless alignment."""
        if not self._virtual_mode_active:
            self._virtual_mode_active = True
            self._virtual_mode_elapsed_s = 0.0
            self._virtual_watchdog_expired = False
            self._virtual_reason = reason
            self._recovery_valid_count = 0
            self._recovery_window.clear()
            self._pending_bumpless_align = True

    def _exit_virtual_mode(self) -> None:
        """Recover bumplessly from FAIL-SAFE VIRTUAL MODE back to normal sensor feedback."""
        self._virtual_mode_active = False
        self._virtual_mode_elapsed_s = 0.0
        self._virtual_watchdog_expired = False
        self._virtual_reason = ""
        self._bad_packet_count = 0
        self._freeze_window.clear()
        self._recovery_valid_count = 0
        self._recovery_window.clear()
        self._pending_bumpless_align = True

    def _update_fault_state(
        self,
        packet: SensorPacket,
        y_hat_c: float,
        y_fopdt_c: float,
        dt: float,
    ) -> tuple[bool, bool, bool]:
        """Evaluate sensor validity, freeze detection, and virtual-mode transitions.

        Returns:
            Tuple ``(packet_phys_valid, entered_virtual, exited_virtual)``.
        """
        y_meas = float(packet.temp_c)
        is_fresh = int(packet.is_fresh)

        is_sentinel = (not math.isfinite(y_meas)) or (y_meas <= self._disconnect_sentinel_c)
        is_oob = (
            (not math.isfinite(y_meas))
            or (y_meas < self._min_valid_temp_c)
            or (y_meas > self._max_valid_temp_c)
        )
        is_rate_bad = False
        if (
            self._last_valid_y_c is not None
            and not is_sentinel
            and not is_oob
        ):
            dt_rate = max(dt, self._time_since_last_valid_s + dt)
            if abs(y_meas - self._last_valid_y_c) / dt_rate > self._max_phys_rate_c_per_s:
                is_rate_bad = True

        packet_phys_valid = not (is_sentinel or is_oob or is_rate_bad)
        entered_virtual = False
        exited_virtual = False

        if not self._virtual_mode_active:
            if not packet_phys_valid:
                self._bad_packet_count += 1
                self._time_since_last_valid_s += dt
                if self._bad_packet_count >= self._disconnect_debounce_samples:
                    self._enter_virtual_mode("INVALID_OR_DISCONNECT")
                    entered_virtual = True
            else:
                self._bad_packet_count = 0
                if is_fresh == 1:
                    self._last_valid_y_c = y_meas
                    self._time_since_last_valid_s = 0.0
                    self._freeze_window.append((y_meas, y_hat_c, y_fopdt_c))
                    if len(self._freeze_window) == self._freeze_window_samples:
                        y_vals = [item[0] for item in self._freeze_window]
                        yhat_vals = [item[1] for item in self._freeze_window]
                        yfopdt_vals = [item[2] for item in self._freeze_window]
                        y_std = float(np.std(y_vals))
                        yhat_delta = abs(yhat_vals[-1] - yhat_vals[0])
                        yfopdt_delta = abs(yfopdt_vals[-1] - yfopdt_vals[0])
                        res_abs = abs(y_vals[-1] - yhat_vals[-1])
                        if y_std < self._freeze_std_eps_c and (
                            res_abs > self._residual_threshold_c
                            or yfopdt_delta > self._freeze_model_delta_c
                        ):
                            self._frozen_value_c = y_meas
                            self._enter_virtual_mode("FREEZE")
                            entered_virtual = True
                else:
                    self._time_since_last_valid_s += dt
        else:
            self._virtual_mode_elapsed_s += dt
            self._time_since_last_valid_s += dt
            if self._virtual_mode_elapsed_s >= self._virtual_mode_max_duration_s:
                self._virtual_watchdog_expired = True

            if packet_phys_valid and is_fresh == 1:
                if self._virtual_reason == "FREEZE":
                    self._recovery_window.append(y_meas)
                    unfrozen = abs(y_meas - self._frozen_value_c) > self._freeze_std_eps_c or (
                        len(self._recovery_window) >= 2
                        and float(np.std(list(self._recovery_window))) >= self._freeze_std_eps_c
                    )
                    if unfrozen:
                        self._recovery_valid_count += 1
                    else:
                        self._recovery_valid_count = 0
                else:
                    self._recovery_valid_count += 1

                if self._recovery_valid_count >= self._recovery_valid_samples:
                    self._exit_virtual_mode()
                    self._last_valid_y_c = y_meas
                    self._time_since_last_valid_s = 0.0
                    exited_virtual = True
            elif not packet_phys_valid:
                self._recovery_valid_count = 0
                self._recovery_window.clear()

        return packet_phys_valid, entered_virtual, exited_virtual

    def _align_bumpless(
        self,
        y_ctrl_c: float,
        setpoint_c: float,
        setpoint_adj_c: float,
        d_hat_w: float,
    ) -> None:
        """Align controller internal states so the current step begins at ``_last_heater_pwm_float``."""
        u_prev = self._last_heater_pwm_float
        self._pid_y_prev = y_ctrl_c
        self._pid_d_filt = 0.0

        if self._controller_mode in ("PLAIN_PID", "PREDICTIVE_PID"):
            p_term = self._kp * (setpoint_adj_c - y_ctrl_c)
            i_target = u_prev - p_term
            i_clamped = float(
                np.clip(i_target, float(self._heater_pwm_min), self._effective_heater_max)
            )
            self._pid_integral = i_clamped
            self._u_bump = u_prev - (p_term + i_clamped)
        else:
            u_sf_raw = float(
                (-self._K_sf @ self._x_hat_dev[:2])[0]
                + self._N_bar * (setpoint_c - self._t_amb)
                + self._k_d * d_hat_w
            )
            self._u_bump = u_prev - u_sf_raw

        self._pending_bumpless_mode_from = None
        self._pending_bumpless_align = False

    def _compute_heater_command(
        self,
        y_ctrl_c: float,
        setpoint_c: float,
        setpoint_adj_c: float,
        d_hat_w: float,
        dt: float,
    ) -> int:
        """Evaluate active control law (PID or State-Feedback) with anti-windup and bumpless offset."""
        if self._pending_bumpless_align:
            self._align_bumpless(y_ctrl_c, setpoint_c, setpoint_adj_c, d_hat_w)

        u_min = float(self._heater_pwm_min)
        u_max = self._effective_heater_max

        if self._controller_mode in ("PLAIN_PID", "PREDICTIVE_PID"):
            err = setpoint_adj_c - y_ctrl_c
            dy = (y_ctrl_c - self._pid_y_prev) / dt
            alpha_d = dt / (self._d_filter_tau_s + dt)
            self._pid_d_filt = (1.0 - alpha_d) * self._pid_d_filt + alpha_d * dy

            p_term = self._kp * err
            d_term = -self._kd * self._pid_d_filt
            u_raw = p_term + self._pid_integral + d_term + self._u_bump
            u_sat = float(np.clip(u_raw, u_min, u_max))

            # Back-calculation anti-windup
            self._pid_integral += (self._ki * err + self._kb * (u_sat - u_raw)) * dt
            self._pid_y_prev = y_ctrl_c
        else:
            u_sf_raw = float(
                (-self._K_sf @ self._x_hat_dev[:2])[0]
                + self._N_bar * (setpoint_c - self._t_amb)
                + self._k_d * d_hat_w
            )
            u_sat = float(np.clip(u_sf_raw + self._u_bump, u_min, u_max))
            self._pid_y_prev = y_ctrl_c

        self._u_bump *= math.exp(-dt / self._bumpless_tau_s)
        self._last_heater_pwm_float = u_sat
        return int(round(u_sat))

    def _compute_fan_command(self, y_ctrl_c: float, setpoint_c: float, overheat: bool) -> int:
        """Compute cooling fan PWM with hysteresis around ``setpoint_c`` and overheat override."""
        if not self._fan_enabled:
            self._fan_on = False
            return 0
        if overheat:
            self._fan_on = True
            return self._fan_pwm_max
        if not self._fan_on and y_ctrl_c >= setpoint_c + self._fan_on_margin_c:
            self._fan_on = True
        elif self._fan_on and y_ctrl_c <= setpoint_c + self._fan_off_margin_c:
            self._fan_on = False
        return self._fan_auto_pwm if self._fan_on else self._fan_pwm_min

    def step(
        self,
        packet: SensorPacket,
        setpoint_c: float,
        dt_s: float | None = None,
        *,
        link_connected: bool = True,
    ) -> tuple[ActuatorCommand, TelemetryRecord]:
        """Execute one closed-loop control, prediction, observer, and fault-isolation tick.

        Order of operations:
        1. Extract prior state estimate ``x_hat = [T_h_hat, T_a_hat, d_hat]`` and residual.
        2. Run sensor validity, freeze detection, and Virtual Mode state machine.
        3. Select feedback ``y_ctrl`` (``y_meas`` if valid normal, ``y_hat`` in Virtual Mode).
        4. Update Heat Leak and Overheat fault monitors.
        5. Roll forward the 18 s FOPDT predictive horizon and compute ``setpoint_adj_c``.
        6. Ramp effective heater ceiling bumplessly and compute heater & fan PWM commands.
        7. Update Input Delay Buffer, FOPDT Delay Buffer, and parallel FOPDT state.
        8. Advance Luenberger observer to ``k+1`` via ZOH prediction and gated innovation.

        Args:
            packet: Latest sensor measurement packet.
            setpoint_c: Desired chamber air temperature setpoint (°C).
            dt_s: Optional step duration (defaults to ``config["timing"]["ts_s"]``).

        Returns:
            Tuple ``(ActuatorCommand, TelemetryRecord)``.
        """
        t_start = time.perf_counter()
        dt = self._ts if dt_s is None else float(dt_s)
        if not math.isfinite(dt) or dt <= 0.0:
            raise ValueError(f"Step duration dt_s must be > 0, got {dt}")

        sp_clamped = float(np.clip(float(setpoint_c), self._setpoint_min_c, self._setpoint_max_c))

        # 1. Prior state estimates at tick k
        y_hat_c = self._t_amb + float((self._Cd @ self._x_hat_dev)[0])
        t_h_hat_c = self._t_amb + float(self._x_hat_dev[0])
        d_hat_w = float(self._x_hat_dev[2])
        y_meas_c = float(packet.temp_c)
        is_fresh = int(packet.is_fresh)
        residual_c = y_meas_c - y_hat_c

        # 2. Sensor fault & virtual-mode evaluation (BEFORE innovation update)
        y_fopdt_c = self._t_amb + self._y_fopdt_dev
        packet_phys_valid, _, _ = self._update_fault_state(packet, y_hat_c, y_fopdt_c, dt)

        # 3. Feedback temperature selection (bumplessly align if source switches)
        use_virtual_y = self._virtual_mode_active or not packet_phys_valid
        y_ctrl_c = y_hat_c if use_virtual_y else y_meas_c
        y_ctrl_is_meas = not use_virtual_y
        if self._tick_count > 0 and y_ctrl_is_meas != self._last_y_ctrl_was_meas:
            self._pending_bumpless_align = True
        self._last_y_ctrl_was_meas = y_ctrl_is_meas

        # 4. Compute post-innovation disturbance preview for low-latency heat-leak isolation
        #    while preserving exact Luenberger step ordering for controller & telemetry.
        d_hat_leak_eval = d_hat_w
        if is_fresh == 1 and (not self._virtual_mode_active) and packet_phys_valid:
            y_dev_now = y_meas_c - self._t_amb
            innov_now = y_dev_now - float((self._Cd @ self._x_hat_dev)[0])
            if self._delay_steps > 0:
                u_del_preview = np.array(self._delay_buf[0], dtype=np.float64)
            else:
                u_del_preview = np.array(
                    [self._last_heater_pwm_float, float(self._last_fan_pwm)], dtype=np.float64
                )
            d_hat_leak_eval = float(
                (self._Ad @ self._x_hat_dev + self._Bd @ u_del_preview)[2]
                + self._L[2, 0] * innov_now
            )
            self._heat_leak_d_ema = (
                self._heat_leak_ema_alpha * d_hat_leak_eval
                + (1.0 - self._heat_leak_ema_alpha) * self._heat_leak_d_ema
            )

        if not self._virtual_mode_active and packet_phys_valid:
            if is_fresh == 1:
                leak_cond = (
                    self._heat_leak_d_ema < self._heat_leak_d_threshold_w
                ) and (abs(y_meas_c - y_hat_c) < self._heat_leak_max_residual_c)
                self._heat_leak_count = (self._heat_leak_count + 1) if leak_cond else 0
        else:
            self._heat_leak_count = 0
            self._heat_leak_d_ema = 0.0
        heat_leak_active = self._heat_leak_count >= self._heat_leak_debounce_samples

        hard_overheat = (
            (y_ctrl_c >= self._t_max_c)
            or (y_hat_c >= self._t_max_c)
            or (packet_phys_valid and y_meas_c >= self._t_max_c)
        )
        warn_or_spike = (y_ctrl_c >= self._t_warn_c) or (
            (d_hat_w > self._overheat_d_threshold_w)
            and (y_ctrl_c > sp_clamped + self._overheat_setpoint_margin_c)
        )
        self._overheat_count = (self._overheat_count + 1) if warn_or_spike else 0
        overheat_active = hard_overheat or (self._overheat_count >= self._overheat_debounce_samples)

        # 5. FOPDT 18 s rollout & Predictive Overshoot Prevention
        horizon_t_s, horizon_y_c, y_max_pred_c = self._rollout_fopdt_horizon(
            y_ctrl_c, float(packet.rx_timestamp_s), dt
        )
        setpoint_adj_c = self._compute_predictive_setpoint(sp_clamped, y_max_pred_c, dt)
        overshoot_predicted = (
            self._controller_mode == "PREDICTIVE_PID"
            and self._predictive_enabled
            and setpoint_adj_c < sp_clamped - 0.05
        )

        # Priority-ordered fault status
        fault_status: FaultStatus
        if not link_connected:
            fault_status = "LINK LOST"
        elif overheat_active:
            fault_status = "OVERHEAT"
        elif self._virtual_mode_active:
            fault_status = "FAIL-SAFE VIRTUAL MODE"
        elif heat_leak_active:
            fault_status = "HEAT LEAK DETECTED"
        elif overshoot_predicted:
            fault_status = "OVERSHOOT PREDICTED"
        else:
            fault_status = "NORMAL"

        # 6. Bumpless effective heater ceiling & actuator commands
        target_max = (
            float(self._virtual_mode_max_heater_pwm)
            if self._virtual_mode_active
            else float(self._heater_pwm_max)
        )
        ramp_step = 0.8 * self._bumpless_max_step_pwm
        max_delta = max(-ramp_step, min(ramp_step, target_max - self._effective_heater_max))
        self._effective_heater_max += max_delta

        fanless_overheat_cutoff = overheat_active and (not self._fan_enabled)
        if (not link_connected) or self._virtual_watchdog_expired or hard_overheat or fanless_overheat_cutoff:
            heater_pwm = self._safe_heater_pwm
            fan_pwm = 0 if not self._fan_enabled else self._safe_fan_pwm
            self._last_heater_pwm_float = float(heater_pwm)
            self._pid_y_prev = y_ctrl_c
            self._u_bump = 0.0
            self._pending_bumpless_align = True
            self._fan_on = self._fan_enabled and (fan_pwm > 0)
        else:
            heater_pwm = self._compute_heater_command(
                y_ctrl_c, sp_clamped, setpoint_adj_c, d_hat_w, dt
            )
            fan_pwm = self._compute_fan_command(y_ctrl_c, sp_clamped, overheat_active)

        # 7. Input delay buffer & FOPDT parallel update
        if self._delay_steps > 0:
            u_delayed = np.array(self._delay_buf[0], dtype=np.float64)
            self._delay_buf.append((float(heater_pwm), float(fan_pwm)))
        else:
            u_delayed = np.array([float(heater_pwm), float(fan_pwm)], dtype=np.float64)

        if self._fopdt_delay_steps > 0:
            u_h_fopdt_delayed = self._fopdt_delay_buf[0]
            self._fopdt_delay_buf.append(float(heater_pwm))
        else:
            u_h_fopdt_delayed = float(heater_pwm)
        self._y_fopdt_dev = self._a_fopdt * self._y_fopdt_dev + self._b_fopdt * u_h_fopdt_delayed

        # 8. Multi-rate Luenberger observer update (prediction + gated innovation)
        x_next_dev = self._Ad @ self._x_hat_dev + self._Bd @ u_delayed
        if link_connected and is_fresh == 1 and (not self._virtual_mode_active) and packet_phys_valid:
            y_dev = y_meas_c - self._t_amb
            innov = y_dev - float((self._Cd @ self._x_hat_dev)[0])
            x_next_dev = x_next_dev + self._L[:, 0] * innov
        self._x_hat_dev = x_next_dev

        self._last_heater_pwm = heater_pwm
        self._last_fan_pwm = fan_pwm
        self._tick_count += 1
        self._sim_time_s += dt

        latency_ms = (time.perf_counter() - t_start) * 1000.0
        cmd = ActuatorCommand(heater_pwm=heater_pwm, fan_pwm=fan_pwm)
        telemetry = TelemetryRecord(
            timestamp_s=float(packet.rx_timestamp_s),
            y_meas_c=y_meas_c,
            is_fresh=is_fresh,
            y_hat_c=y_hat_c,
            t_h_hat_c=t_h_hat_c,
            d_hat_w=d_hat_w,
            setpoint_c=sp_clamped,
            setpoint_adj_c=setpoint_adj_c,
            residual_c=residual_c,
            residual_threshold_c=self._residual_threshold_c,
            heater_pwm=heater_pwm,
            fan_pwm=fan_pwm,
            controller_mode=self._controller_mode,
            fault_status=fault_status,
            virtual_mode_active=self._virtual_mode_active,
            predictive_horizon_t_s=horizon_t_s,
            predictive_horizon_y_c=horizon_y_c,
            loop_latency_ms=latency_ms,
            p99_jitter_ms=0.0,
            overrun_count=0,
            sync_health_pct=100.0,
            rx_jitter_ms=0.0,
            missed_packets=0,
            late_packets=0,
            malformed_packets=0,
            t_h_true_c=None,
        )
        return cmd, telemetry
