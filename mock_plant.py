"""Mock Thermal Chamber plant with 2-state physics, delay buffer, mismatch, and faults.

Implements `ChamberPlantProtocol` and the deterministic `step()` interface
for closed-loop Digital Twin simulation, system identification, and fault-resilience
verification.

Physical Governing Equations (continuous time, absolute °C):
    C_h * dT_h/dt = -G_ha * (T_h - T_a) + kappa_h * u_h(t - theta)
    C_a * dT_a/dt =  G_ha * (T_h - T_a)
                    - (G_a0 + kappa_f * u_f(t - theta)^p_fan) * (T_a - T_amb_actual)
                    + d_ext

State & Units:
    - T_h: Internal heater core temperature (°C)
    - T_a: Chamber air temperature (°C)
    - d_ext: External thermal disturbance power (W)
    - u_h, u_f: Heater and fan PWM duties in [0, 255]
"""

from __future__ import annotations

import threading
from collections import deque
from typing import Any

import numpy as np

from contracts import (
    VALID_MOCK_FAULTS,
    ActuatorCommand,
    MockFaultType,
    SensorPacket,
    SyncHealthStats,
    validate_config,
)

_RK4_SUBSTEPS: int = 10
_CONVERSION_EPS_S: float = 1e-9


class MockThermalChamber:
    """Simulated 2-state thermal chamber with dead-time, mismatch, and DS18B20 sensing.

    Integrates the two-capacitance energy balance ODEs over each control tick using
    10 fourth-order Runge-Kutta (RK4) substeps, applies transport dead time via a
    fixed-length FIFO input delay buffer, and emulates a multi-rate 10-bit DS18B20
    temperature sensor with conversion latency, quantization, Gaussian noise, and
    injectable hardware/thermal faults.
    """

    def __init__(
        self,
        config: dict[str, Any],
        mismatch: bool | None = None,
        seed: int | None = None,
    ) -> None:
        """Initialize the mock thermal chamber from validated configuration.

        Args:
            config: Validated configuration dictionary (matching `config.json`).
            mismatch: Override for `config["mock"]["mismatch_enabled"]`. When True,
                applies parameter scaling, nonlinear fan exponent, and ambient drift.
            seed: Optional RNG seed overriding `config["mock"]["seed"]`.
        """
        cfg = validate_config(config)
        timing_cfg = cfg["timing"]
        plant_cfg = cfg["plant"]
        mock_cfg = cfg["mock"]
        ctrl_cfg = cfg["controller"]
        faults_cfg = cfg["faults"]

        self._ts_s: float = float(timing_cfg["ts_s"])
        self._use_mismatch: bool = (
            bool(mock_cfg["mismatch_enabled"]) if mismatch is None else bool(mismatch)
        )

        c_h = float(plant_cfg["c_h_j_per_k"])
        c_a = float(plant_cfg["c_a_j_per_k"])
        g_ha = float(plant_cfg["g_ha_w_per_k"])
        g_a0 = float(plant_cfg["g_a0_w_per_k"])
        kappa_h = float(plant_cfg["kappa_h_w_per_pwm"])
        self._kappa_f: float = float(plant_cfg["kappa_f_w_per_k_pwm"])
        self._t_amb_nom_c: float = float(plant_cfg["t_amb_c"])

        if self._use_mismatch:
            self._c_h: float = c_h * float(mock_cfg["mismatch_c_h_scale"])
            self._c_a: float = c_a * float(mock_cfg["mismatch_c_a_scale"])
            self._g_ha: float = g_ha * float(mock_cfg["mismatch_g_ha_scale"])
            self._g_a0: float = g_a0 * float(mock_cfg["mismatch_g_a0_scale"])
            self._kappa_h: float = kappa_h * float(mock_cfg["mismatch_kappa_h_scale"])
            self._fan_exponent: float = float(mock_cfg["mismatch_fan_exponent"])
            self._t_amb_actual_c: float = self._t_amb_nom_c + float(
                mock_cfg["mismatch_ambient_drift_c"]
            )
        else:
            self._c_h = c_h
            self._c_a = c_a
            self._g_ha = g_ha
            self._g_a0 = g_a0
            self._kappa_h = kappa_h
            self._fan_exponent = 1.0
            self._t_amb_actual_c = self._t_amb_nom_c

        self._heater_pwm_min: float = float(ctrl_cfg["heater_pwm_min"])
        self._heater_pwm_max: float = float(ctrl_cfg["heater_pwm_max"])
        self._fan_enabled: bool = bool(ctrl_cfg["fan"].get("enabled", True))
        self._fan_pwm_min: float = float(ctrl_cfg["fan_pwm_min"])
        self._fan_pwm_max: float = float(ctrl_cfg["fan_pwm_max"])

        theta_s = float(plant_cfg["theta_s"])
        self._delay_steps: int = max(0, round(theta_s / self._ts_s))
        self._delay_buf: deque[tuple[float, float]] = deque(
            [(0.0, 0.0)] * self._delay_steps,
            maxlen=self._delay_steps,
        )

        self._sensor_noise_std_c: float = float(mock_cfg["sensor_noise_std_c"])
        self._sensor_quantization_c: float = float(mock_cfg["sensor_quantization_c"])
        self._sensor_conversion_s: float = float(mock_cfg["sensor_conversion_s"])
        effective_seed = int(mock_cfg["seed"]) if seed is None else int(seed)
        self._rng: np.random.Generator = np.random.default_rng(effective_seed)

        sentinel_thresh = float(faults_cfg["disconnect_sentinel_c"])
        self._disconnect_temp_c: float = sentinel_thresh
        self._default_door_open_w: float = float(mock_cfg["default_door_open_w"])
        self._default_heat_spike_w: float = float(mock_cfg["default_heat_spike_w"])
        self._lock = threading.Lock()

        self._t_h: float = self._t_amb_nom_c
        self._t_a: float = self._t_amb_nom_c
        self._d_ext: float = 0.0
        self._sim_time_s: float = 0.0
        self._conv_accum_s: float = 0.0

        self._active_fault: MockFaultType = "NONE"
        self._frozen_temp_c: float | None = None
        self._held_temp_c: float = self._quantize_temp(self._t_a)
        self._closed: bool = False

        self._last_packet: SensorPacket = SensorPacket(
            temp_c=self._held_temp_c,
            is_fresh=1,
            rx_timestamp_s=self._sim_time_s,
            raw_line=f"{self._held_temp_c:.2f},1",
        )

    def _quantize_temp(self, temp_c: float) -> float:
        """Quantize a temperature reading to the configured DS18B20 resolution."""
        if self._sensor_quantization_c > 0.0:
            return round(temp_c / self._sensor_quantization_c) * self._sensor_quantization_c
        return temp_c

    def _sample_sensor_temp(self) -> float:
        """Sample chamber air temperature with Gaussian noise and quantization."""
        noise = (
            float(self._rng.normal(0.0, self._sensor_noise_std_c))
            if self._sensor_noise_std_c > 0.0
            else 0.0
        )
        return self._quantize_temp(self._t_a + noise)

    def _integrate_rk4(self, u_h_del: float, u_f_del: float, dt_s: float) -> None:
        """Integrate the 2-state thermal ODEs over `dt_s` using 10 RK4 substeps.

        Equations:
            dT_h/dt = (-G_ha * (T_h - T_a) + kappa_h * u_h_del) / C_h
            G_amb   = G_a0 + kappa_f * (u_f_del ** fan_exponent)
            dT_a/dt = (G_ha * (T_h - T_a) - G_amb * (T_a - T_amb_actual) + d_ext) / C_a
        """
        g_amb = self._g_a0 + self._kappa_f * (max(0.0, u_f_del) ** self._fan_exponent)
        q_heater = self._kappa_h * u_h_del
        inv_ch = 1.0 / self._c_h
        inv_ca = 1.0 / self._c_a
        g_ha = self._g_ha
        t_amb = self._t_amb_actual_c
        d_ext = self._d_ext

        def derivatives(th: float, ta: float) -> tuple[float, float]:
            q_ha = g_ha * (th - ta)
            dth = (-q_ha + q_heater) * inv_ch
            dta = (q_ha - g_amb * (ta - t_amb) + d_ext) * inv_ca
            return dth, dta

        h = dt_s / float(_RK4_SUBSTEPS)
        th = self._t_h
        ta = self._t_a

        for _ in range(_RK4_SUBSTEPS):
            k1_h, k1_a = derivatives(th, ta)
            k2_h, k2_a = derivatives(th + 0.5 * h * k1_h, ta + 0.5 * h * k1_a)
            k3_h, k3_a = derivatives(th + 0.5 * h * k2_h, ta + 0.5 * h * k2_a)
            k4_h, k4_a = derivatives(th + h * k3_h, ta + h * k3_a)
            th += (h / 6.0) * (k1_h + 2.0 * k2_h + 2.0 * k3_h + k4_h)
            ta += (h / 6.0) * (k1_a + 2.0 * k2_a + 2.0 * k3_a + k4_a)

        self._t_h = th
        self._t_a = ta

    def step(self, cmd: ActuatorCommand, dt_s: float | None = None) -> SensorPacket:
        """Advance the simulated thermal chamber by one deterministic control tick."""
        with self._lock:
            return self._step_unlocked(cmd, dt_s)

    def _step_unlocked(self, cmd: ActuatorCommand, dt_s: float | None = None) -> SensorPacket:
        """Unlocked implementation of `step` (called under `self._lock`).

        Applies transport dead time using the FIFO delay buffer (read oldest
        command first, then append current clamped command), integrates `(T_h, T_a)`
        via 10 RK4 substeps, updates the multi-rate DS18B20 conversion accumulator,
        and generates the next `SensorPacket` according to any active fault mode.

        Args:
            cmd: Clamped or raw actuator command `(heater_pwm, fan_pwm)`.
            dt_s: Optional step duration override (s). Defaults to `config["timing"]["ts_s"]`.

        Returns:
            `SensorPacket` containing the measured temperature, freshness flag,
            simulation timestamp, and serial wire-format raw line.
        """
        dt = self._ts_s if dt_s is None else float(dt_s)
        if dt <= 0.0:
            raise ValueError(f"dt_s must be > 0, got {dt}")

        u_h = min(self._heater_pwm_max, max(self._heater_pwm_min, float(cmd.heater_pwm)))
        u_f = (
            min(self._fan_pwm_max, max(self._fan_pwm_min, float(cmd.fan_pwm)))
            if self._fan_enabled
            else 0.0
        )

        if self._delay_steps > 0:
            u_h_del, u_f_del = self._delay_buf[0]
            self._delay_buf.append((u_h, u_f))
        else:
            u_h_del, u_f_del = u_h, u_f

        self._integrate_rk4(u_h_del, u_f_del, dt)
        self._sim_time_s += dt
        self._conv_accum_s += dt

        conversion_ready = False
        if self._conv_accum_s + _CONVERSION_EPS_S >= self._sensor_conversion_s:
            conversion_ready = True
            while self._conv_accum_s + _CONVERSION_EPS_S >= self._sensor_conversion_s:
                self._conv_accum_s = max(0.0, self._conv_accum_s - self._sensor_conversion_s)

        if self._active_fault == "UNPLUG_SENSOR":
            temp_c = self._disconnect_temp_c
            is_fresh = 0
        elif self._active_fault == "FREEZE_SENSOR":
            assert self._frozen_temp_c is not None
            temp_c = self._frozen_temp_c
            is_fresh = 1 if conversion_ready else 0
        else:
            if conversion_ready:
                self._held_temp_c = self._sample_sensor_temp()
                is_fresh = 1
            else:
                is_fresh = 0
            temp_c = self._held_temp_c

        packet = SensorPacket(
            temp_c=float(temp_c),
            is_fresh=is_fresh,
            rx_timestamp_s=self._sim_time_s,
            raw_line=f"{temp_c:.2f},{is_fresh}",
        )
        self._last_packet = packet
        return packet

    def read_sensor(self) -> SensorPacket:
        """Return the latest sensor packet reflecting any active sensor fault."""
        with self._lock:
            if self._active_fault == "UNPLUG_SENSOR":
                return SensorPacket(
                    temp_c=self._disconnect_temp_c,
                    is_fresh=0,
                    rx_timestamp_s=self._sim_time_s,
                    raw_line=f"{self._disconnect_temp_c:.2f},0",
                )
            if self._active_fault == "FREEZE_SENSOR" and self._frozen_temp_c is not None:
                is_fresh = self._last_packet.is_fresh
                return SensorPacket(
                    temp_c=self._frozen_temp_c,
                    is_fresh=is_fresh,
                    rx_timestamp_s=self._sim_time_s,
                    raw_line=f"{self._frozen_temp_c:.2f},{is_fresh}",
                )
            return self._last_packet

    def write_actuators(self, cmd: ActuatorCommand) -> None:
        """Apply actuator command and advance mock chamber physics by one nominal tick."""
        self.step(cmd)

    def get_sync_health(self) -> SyncHealthStats:
        """Return nominal synchronization health for the in-process mock plant."""
        with self._lock:
            connected = not self._closed
        return SyncHealthStats(
            rx_jitter_ms=0.0,
            missed_packets=0,
            late_packets=0,
            malformed_packets=0,
            sync_health_pct=100.0 if connected else 0.0,
            connected=connected,
        )

    def close(self) -> None:
        """Mark the mock plant session closed."""
        with self._lock:
            self._closed = True

    def inject_fault(
        self,
        fault: MockFaultType,
        magnitude: float | None = None,
    ) -> None:
        """Inject a thermal or sensor fault into the mock chamber.

        Args:
            fault: One of `"NONE"`, `"DOOR_OPEN"`, `"UNPLUG_SENSOR"`,
                `"FREEZE_SENSOR"`, or `"HEAT_SPIKE"`.
            magnitude: Optional override for fault magnitude (W for thermal faults,
                °C for `"FREEZE_SENSOR"`).
        """
        if fault not in VALID_MOCK_FAULTS:
            raise ValueError(f"Unsupported mock fault '{fault}'; expected {VALID_MOCK_FAULTS}")

        if fault == "NONE":
            self.clear_faults()
            return

        with self._lock:
            self._active_fault = fault
            if fault == "DOOR_OPEN":
                self._d_ext = float(magnitude) if magnitude is not None else self._default_door_open_w
                self._frozen_temp_c = None
            elif fault == "HEAT_SPIKE":
                self._d_ext = float(magnitude) if magnitude is not None else self._default_heat_spike_w
                self._frozen_temp_c = None
            elif fault == "UNPLUG_SENSOR":
                self._d_ext = 0.0
                self._frozen_temp_c = None
            elif fault == "FREEZE_SENSOR":
                self._d_ext = 0.0
                self._frozen_temp_c = (
                    float(magnitude) if magnitude is not None else self._held_temp_c
                )

    def clear_faults(self) -> None:
        """Clear all active thermal disturbances and sensor faults."""
        with self._lock:
            self._active_fault = "NONE"
            self._d_ext = 0.0
            self._frozen_temp_c = None

    def get_true_state(self) -> tuple[float, float, float]:
        """Return ground-truth physical state `(T_h, T_a, d_ext)` in `(°C, °C, W)`."""
        with self._lock:
            return (float(self._t_h), float(self._t_a), float(self._d_ext))
