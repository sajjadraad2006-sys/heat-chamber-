"""Frozen interface contracts, schema validation, and shared data types.

This module defines the canonical data structures, enumerations, protocols,
and configuration loader/validator shared across all Thermal Chamber Digital
Twin subsystems (control engine, mock plant, hardware I/O, dashboard, and
report exporter).

Canonical state vector convention:
    x = [T_h, T_a, d]^T
    - T_h: unmeasured internal heater core temperature (°C)
    - T_a: measured chamber air temperature (°C)
    - d:   lumped external disturbance / heat-loss power (W)
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

ControllerMode = Literal["PLAIN_PID", "PREDICTIVE_PID", "STATE_FEEDBACK"]
FaultStatus = Literal[
    "NORMAL",
    "OVERSHOOT PREDICTED",
    "HEAT LEAK DETECTED",
    "FAIL-SAFE VIRTUAL MODE",
    "OVERHEAT",
    "LINK LOST",
]
MockFaultType = Literal[
    "NONE",
    "DOOR_OPEN",
    "UNPLUG_SENSOR",
    "FREEZE_SENSOR",
    "HEAT_SPIKE",
]

VALID_CONTROLLER_MODES: tuple[str, ...] = (
    "PLAIN_PID",
    "PREDICTIVE_PID",
    "STATE_FEEDBACK",
)
VALID_FAULT_STATUSES: tuple[str, ...] = (
    "NORMAL",
    "OVERSHOOT PREDICTED",
    "HEAT LEAK DETECTED",
    "FAIL-SAFE VIRTUAL MODE",
    "OVERHEAT",
    "LINK LOST",
)
VALID_MOCK_FAULTS: tuple[str, ...] = (
    "NONE",
    "DOOR_OPEN",
    "UNPLUG_SENSOR",
    "FREEZE_SENSOR",
    "HEAT_SPIKE",
)


@dataclass(frozen=True)
class SensorPacket:
    """Single sensor sample received from the plant (real MCU or mock).

    Attributes:
        temp_c: Measured chamber air temperature (°C), or disconnect sentinel.
        is_fresh: 1 if newly completed sensor conversion, 0 if held/invalid.
        rx_timestamp_s: Monotonic reception timestamp (s).
        raw_line: Original ASCII line for diagnostics (optional).
    """

    temp_c: float
    is_fresh: int
    rx_timestamp_s: float
    raw_line: str = ""


@dataclass(frozen=True)
class ActuatorCommand:
    """Clamped PWM actuator command sent to the thermal chamber.

    Attributes:
        heater_pwm: Lamps / heater MOSFET duty command in [0, 255].
        fan_pwm: Cooling fan duty command in [0, 255] (always 0 when ``fan.enabled`` is False).
    """

    heater_pwm: int
    fan_pwm: int = 0


@dataclass(frozen=True)
class SyncHealthStats:
    """Serial communication synchronization health metrics."""

    rx_jitter_ms: float
    missed_packets: int
    late_packets: int
    malformed_packets: int
    sync_health_pct: float
    connected: bool


@dataclass(frozen=True)
class LoopTimingStats:
    """Deterministic real-time control thread timing statistics."""

    last_latency_ms: float
    p99_jitter_ms: float
    overrun_count: int
    tick_count: int


@dataclass(frozen=True)
class TelemetryRecord:
    """Immutable snapshot of one 100 ms closed-loop digital twin tick."""

    timestamp_s: float
    y_meas_c: float
    is_fresh: int
    y_hat_c: float
    t_h_hat_c: float
    d_hat_w: float
    setpoint_c: float
    setpoint_adj_c: float
    residual_c: float
    residual_threshold_c: float
    heater_pwm: int
    fan_pwm: int
    controller_mode: ControllerMode
    fault_status: FaultStatus
    virtual_mode_active: bool
    predictive_horizon_t_s: tuple[float, ...]
    predictive_horizon_y_c: tuple[float, ...]
    loop_latency_ms: float
    p99_jitter_ms: float
    overrun_count: int
    sync_health_pct: float
    rx_jitter_ms: float
    missed_packets: int
    late_packets: int
    malformed_packets: int
    t_h_true_c: float | None = None


class ChamberPlantProtocol(Protocol):
    """Unified plant abstraction implemented by MockThermalChamber and SerialPlantIO."""

    def read_sensor(self) -> SensorPacket:
        """Return the latest sensor packet (flushing any stale buffered lines)."""
        ...

    def write_actuators(self, cmd: ActuatorCommand) -> None:
        """Send heater and fan PWM commands to the plant."""
        ...

    def get_sync_health(self) -> SyncHealthStats:
        """Return current link synchronization health metrics."""
        ...

    def close(self) -> None:
        """Release any hardware or socket resources."""
        ...


_REQUIRED_SECTIONS: tuple[str, ...] = (
    "use_real_hardware",
    "timing",
    "plant",
    "fopdt",
    "mock",
    "observer",
    "controller",
    "faults",
    "serial",
    "sys_id",
    "dashboard",
)


def _require_section(cfg: dict[str, Any], key: str) -> dict[str, Any]:
    if key not in cfg or not isinstance(cfg[key], dict):
        raise ValueError(f"config.json missing or invalid object section: '{key}'")
    return cfg[key]


def _require_number(
    section: dict[str, Any],
    sec_name: str,
    key: str,
    *,
    min_val: float | None = None,
    max_val: float | None = None,
    strictly_positive: bool = False,
) -> float:
    if key not in section:
        raise ValueError(f"config.json missing key '{sec_name}.{key}'")
    val = section[key]
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"config.json '{sec_name}.{key}' must be numeric, got {type(val).__name__}")
    fval = float(val)
    if strictly_positive and fval <= 0.0:
        raise ValueError(f"config.json '{sec_name}.{key}' must be > 0, got {fval}")
    if min_val is not None and fval < min_val:
        raise ValueError(f"config.json '{sec_name}.{key}' must be >= {min_val}, got {fval}")
    if max_val is not None and fval > max_val:
        raise ValueError(f"config.json '{sec_name}.{key}' must be <= {max_val}, got {fval}")
    return fval


def validate_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Validate configuration structure, types, and physical safety bounds.

    Args:
        cfg: Parsed JSON dictionary.

    Returns:
        The validated dictionary.

    Raises:
        ValueError: If any required section, key, or range constraint fails.
    """
    if not isinstance(cfg, dict):
        raise ValueError("config.json root must be a JSON object")
    for sec in _REQUIRED_SECTIONS:
        if sec not in cfg:
            raise ValueError(f"config.json missing required top-level key: '{sec}'")
    if not isinstance(cfg["use_real_hardware"], bool):
        raise ValueError("config.json 'use_real_hardware' must be a boolean")

    timing = _require_section(cfg, "timing")
    _require_number(timing, "timing", "ts_s", strictly_positive=True, max_val=2.0)
    _require_number(timing, "timing", "spin_tail_s", min_val=0.0, max_val=0.05)
    _require_number(timing, "timing", "ui_refresh_ms", min_val=50, max_val=5000)
    _require_number(timing, "timing", "history_maxlen", min_val=100)
    _require_number(timing, "timing", "plot_max_points", min_val=50)

    plant = _require_section(cfg, "plant")
    for k in (
        "c_h_j_per_k",
        "c_a_j_per_k",
        "g_ha_w_per_k",
        "g_a0_w_per_k",
        "kappa_h_w_per_pwm",
    ):
        _require_number(plant, "plant", k, strictly_positive=True)
    _require_number(plant, "plant", "kappa_f_w_per_k_pwm", min_val=0.0)
    _require_number(plant, "plant", "t_amb_c", min_val=-20.0, max_val=60.0)
    _require_number(plant, "plant", "t_a_nom_c", min_val=0.0, max_val=150.0)
    _require_number(plant, "plant", "u_f_nom_pwm", min_val=0.0, max_val=255.0)
    _require_number(plant, "plant", "theta_s", min_val=0.0, max_val=30.0)

    fopdt = _require_section(cfg, "fopdt")
    _require_number(fopdt, "fopdt", "k_c_per_pwm", strictly_positive=True)
    _require_number(fopdt, "fopdt", "tau_s", strictly_positive=True)
    _require_number(fopdt, "fopdt", "theta_s", min_val=0.0, max_val=30.0)
    _require_number(fopdt, "fopdt", "horizon_s", min_val=5.0, max_val=60.0)

    mock = _require_section(cfg, "mock")
    if not isinstance(mock.get("mismatch_enabled"), bool):
        raise ValueError("config.json 'mock.mismatch_enabled' must be boolean")
    for k in (
        "mismatch_c_h_scale",
        "mismatch_c_a_scale",
        "mismatch_g_ha_scale",
        "mismatch_g_a0_scale",
        "mismatch_kappa_h_scale",
        "mismatch_fan_exponent",
    ):
        _require_number(mock, "mock", k, strictly_positive=True)
    _require_number(mock, "mock", "mismatch_ambient_drift_c", min_val=-20.0, max_val=20.0)
    _require_number(mock, "mock", "sensor_noise_std_c", min_val=0.0, max_val=5.0)
    _require_number(mock, "mock", "sensor_quantization_c", min_val=0.0, max_val=2.0)
    _require_number(mock, "mock", "sensor_conversion_s", strictly_positive=True, max_val=2.0)
    _require_number(mock, "mock", "default_door_open_w", max_val=0.0)
    _require_number(mock, "mock", "default_heat_spike_w", strictly_positive=True)
    _require_number(mock, "mock", "seed", min_val=0)

    observer = _require_section(cfg, "observer")
    poles = observer.get("poles_rad_s")
    if not isinstance(poles, list) or len(poles) != 3 or any(
        isinstance(p, bool) or not isinstance(p, (int, float)) or p >= 0.0 for p in poles
    ):
        raise ValueError("config.json 'observer.poles_rad_s' must be a list of 3 negative numbers")
    s_min = _require_number(observer, "observer", "pole_speed_min", strictly_positive=True)
    s_max = _require_number(observer, "observer", "pole_speed_max", strictly_positive=True)
    if s_min > 1.0 or s_max < 1.0 or s_min > s_max:
        raise ValueError("config.json 'observer.pole_speed_min <= 1.0 <= pole_speed_max' violated")

    ctrl = _require_section(cfg, "controller")
    if ctrl.get("default_mode") not in VALID_CONTROLLER_MODES:
        raise ValueError(f"config.json 'controller.default_mode' must be in {VALID_CONTROLLER_MODES}")
    sp_min = _require_number(ctrl, "controller", "setpoint_min_c", min_val=-20.0, max_val=150.0)
    sp_max = _require_number(ctrl, "controller", "setpoint_max_c", min_val=-20.0, max_val=150.0)
    sp_def = _require_number(ctrl, "controller", "default_setpoint_c", min_val=sp_min, max_val=sp_max)
    if sp_min >= sp_max:
        raise ValueError("config.json 'controller.setpoint_min_c' must be < setpoint_max_c")
    _ = sp_def
    h_min = _require_number(ctrl, "controller", "heater_pwm_min", min_val=0, max_val=255)
    h_max = _require_number(ctrl, "controller", "heater_pwm_max", min_val=0, max_val=255)
    if h_min >= h_max:
        raise ValueError("config.json 'controller.heater_pwm_min' must be < heater_pwm_max")
    _require_number(ctrl, "controller", "fan_pwm_min", min_val=0, max_val=255)
    _require_number(ctrl, "controller", "fan_pwm_max", min_val=0, max_val=255)

    pid = _require_section(ctrl, "pid")
    for k in ("kp", "ki", "kd", "d_filter_tau_s", "anti_windup_kb"):
        _require_number(pid, "controller.pid", k, min_val=0.0)
    _require_number(pid, "controller.pid", "d_filter_tau_s", strictly_positive=True)

    pred = _require_section(ctrl, "predictive")
    if not isinstance(pred.get("enabled"), bool):
        raise ValueError("config.json 'controller.predictive.enabled' must be boolean")
    _require_number(pred, "controller.predictive", "margin_c", min_val=0.0)
    _require_number(pred, "controller.predictive", "alpha", min_val=0.0, max_val=5.0)
    _require_number(pred, "controller.predictive", "hysteresis_c", min_val=0.0)
    _require_number(pred, "controller.predictive", "setpoint_rate_limit_c_per_s", strictly_positive=True)

    sf = _require_section(ctrl, "state_feedback")
    cl_poles = sf.get("closed_loop_poles_rad_s")
    if not isinstance(cl_poles, list) or len(cl_poles) != 2 or any(
        isinstance(p, bool) or not isinstance(p, (int, float)) or p >= 0.0 for p in cl_poles
    ):
        raise ValueError("config.json 'controller.state_feedback.closed_loop_poles_rad_s' must have 2 negative numbers")
    _require_number(sf, "controller.state_feedback", "bumpless_tau_s", strictly_positive=True)
    _require_number(sf, "controller.state_feedback", "bumpless_max_step_pwm", strictly_positive=True)

    fan = _require_section(ctrl, "fan")
    fan.setdefault("enabled", True)
    if not isinstance(fan["enabled"], bool):
        raise ValueError("config.json 'controller.fan.enabled' must be boolean")
    _require_number(fan, "controller.fan", "on_margin_c", min_val=0.0)
    _require_number(fan, "controller.fan", "off_margin_c", min_val=0.0)
    _require_number(fan, "controller.fan", "auto_pwm", min_val=0, max_val=255)

    faults = _require_section(cfg, "faults")
    _require_number(faults, "faults", "residual_threshold_c", strictly_positive=True)
    _require_number(faults, "faults", "residual_sigma_multiplier", strictly_positive=True)
    _require_number(faults, "faults", "residual_debounce_samples", min_val=1)
    _require_number(faults, "faults", "disconnect_sentinel_c", max_val=-100.0)
    _require_number(faults, "faults", "disconnect_debounce_samples", min_val=1)
    t_min_v = _require_number(faults, "faults", "min_valid_temp_c")
    t_max_v = _require_number(faults, "faults", "max_valid_temp_c")
    if t_min_v >= t_max_v:
        raise ValueError("config.json 'faults.min_valid_temp_c' must be < max_valid_temp_c")
    _require_number(faults, "faults", "max_phys_rate_c_per_s", strictly_positive=True)
    _require_number(faults, "faults", "freeze_window_samples", min_val=2)
    _require_number(faults, "faults", "freeze_std_eps_c", strictly_positive=True)
    _require_number(faults, "faults", "freeze_model_delta_c", strictly_positive=True)
    _require_number(faults, "faults", "heat_leak_d_threshold_w", max_val=0.0)
    _require_number(faults, "faults", "heat_leak_debounce_samples", min_val=1)
    _require_number(faults, "faults", "heat_leak_ema_alpha", strictly_positive=True, max_val=1.0)
    _require_number(faults, "faults", "heat_leak_max_residual_c", strictly_positive=True)
    _require_number(faults, "faults", "overheat_d_threshold_w", strictly_positive=True)
    _require_number(faults, "faults", "overheat_setpoint_margin_c", min_val=0.0)
    _require_number(faults, "faults", "overheat_debounce_samples", min_val=1)
    t_warn = _require_number(faults, "faults", "t_warn_c", min_val=30.0)
    t_max = _require_number(faults, "faults", "t_max_c", min_val=40.0)
    if t_warn >= t_max:
        raise ValueError("config.json 'faults.t_warn_c' must be < t_max_c")
    _require_number(faults, "faults", "virtual_mode_max_heater_pwm", min_val=0, max_val=255)
    _require_number(faults, "faults", "virtual_mode_max_duration_s", strictly_positive=True)
    _require_number(faults, "faults", "recovery_valid_samples", min_val=1)

    serial_cfg = _require_section(cfg, "serial")
    if not isinstance(serial_cfg.get("port"), str) or not serial_cfg["port"].strip():
        raise ValueError("config.json 'serial.port' must be a non-empty string")
    _require_number(serial_cfg, "serial", "baudrate", min_val=9600)
    _require_number(serial_cfg, "serial", "read_timeout_s", strictly_positive=True, max_val=1.0)
    _require_number(serial_cfg, "serial", "link_loss_timeout_ms", min_val=100)
    _require_number(serial_cfg, "serial", "mcu_watchdog_timeout_ms", min_val=100)
    _require_number(serial_cfg, "serial", "reconnect_interval_s", strictly_positive=True)
    _require_number(serial_cfg, "serial", "safe_heater_pwm", min_val=0, max_val=255)
    _require_number(serial_cfg, "serial", "safe_fan_pwm", min_val=0, max_val=255)

    sys_id_cfg = _require_section(cfg, "sys_id")
    _require_number(sys_id_cfg, "sys_id", "step_pwm", min_val=1, max_val=255)
    _require_number(sys_id_cfg, "sys_id", "heat_duration_s", strictly_positive=True)
    _require_number(sys_id_cfg, "sys_id", "cool_duration_s", strictly_positive=True)
    _require_number(sys_id_cfg, "sys_id", "cool_fan_pwm", min_val=0, max_val=255)
    _require_number(sys_id_cfg, "sys_id", "validation_pwm", min_val=1, max_val=255)
    _require_number(sys_id_cfg, "sys_id", "validation_duration_s", strictly_positive=True)
    _require_number(sys_id_cfg, "sys_id", "parameter_split_ch_fraction", min_val=0.05, max_val=0.8)
    sys_id_cfg.setdefault("hardware_calibrated", False)
    if not isinstance(sys_id_cfg["hardware_calibrated"], bool):
        raise ValueError("config.json 'sys_id.hardware_calibrated' must be boolean")
    sys_id_cfg.setdefault("calibrated_port", None)
    if sys_id_cfg["calibrated_port"] is not None and not isinstance(sys_id_cfg["calibrated_port"], str):
        raise ValueError("config.json 'sys_id.calibrated_port' must be a string or null")
    sys_id_cfg.setdefault("calibrated_at", None)
    if sys_id_cfg["calibrated_at"] is not None and not isinstance(sys_id_cfg["calibrated_at"], str):
        raise ValueError("config.json 'sys_id.calibrated_at' must be a string or null")

    dash_cfg = _require_section(cfg, "dashboard")
    if not isinstance(dash_cfg.get("host"), str) or not dash_cfg["host"].strip():
        raise ValueError("config.json 'dashboard.host' must be a non-empty string")
    _require_number(dash_cfg, "dashboard", "port", min_val=1024, max_val=65535)
    if not isinstance(dash_cfg.get("export_dir"), str) or not dash_cfg["export_dir"].strip():
        raise ValueError("config.json 'dashboard.export_dir' must be a non-empty string")
    dash_cfg.setdefault("show_math_model", False)
    if not isinstance(dash_cfg["show_math_model"], bool):
        raise ValueError("config.json 'dashboard.show_math_model' must be boolean")

    return cfg


def load_config(path: str | Path = "config.json") -> dict[str, Any]:
    """Load and validate the JSON configuration file.

    Args:
        path: Path to `config.json`.

    Returns:
        Validated configuration dictionary.
    """
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    return validate_config(data)
