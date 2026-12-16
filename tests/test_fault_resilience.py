"""Fault-resilience, mock-plant, and Acceptance Criteria 1–3 pytest suite.

Covers:
    - MockThermalChamber standalone physics, ZOH equivalence, delay buffer,
      mismatch scaling/nonlinearity, 10-bit DS18B20 multi-rate sensing, and
      fault injection.
    - Criterion 1a: Nominal observer accuracy & step disturbance convergence.
    - Criterion 1b: Mismatch plant (±15–20% + nonlinear fan + ambient drift)
      observer accuracy, closed-loop SSE, and stability.
    - Criterion 2: Predictive PID vs Plain PID peak overshoot on 25 -> 55 °C step.
    - Criterion 3a: DOOR_OPEN -> HEAT LEAK DETECTED (< 1.5 s latency).
    - Criterion 3b: UNPLUG_SENSOR & FREEZE_SENSOR -> FAIL-SAFE VIRTUAL MODE
      (< 1.5 s latency), innovation gating, derated heater, 30 s watchdog,
      and bumpless recovery.
    - Criterion 3c: HEAT_SPIKE -> OVERHEAT (fan = 255, hard cutoff at t_max_c).
    - Criterion 3d: 10-minute (6000-tick) noisy nominal run with zero false alarms.
    - Criterion 3e: Bumpless transfer (PID <-> STATE_FEEDBACK and
      Normal <-> FAIL-SAFE VIRTUAL MODE).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy.signal import cont2discrete

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from contracts import (
    ActuatorCommand,
    ControllerMode,
    FaultStatus,
    SensorPacket,
    TelemetryRecord,
    load_config,
)
from mock_plant import MockThermalChamber

_FAULT_ALARM_STATUSES: frozenset[FaultStatus] = frozenset(
    {
        "HEAT LEAK DETECTED",
        "FAIL-SAFE VIRTUAL MODE",
        "OVERHEAT",
        "LINK LOST",
    }
)


@pytest.fixture
def cfg() -> dict[str, Any]:
    """Load validated project configuration from `config.json`."""
    return load_config("config.json")


def _get_engine_cls() -> type[Any]:
    """Import `DigitalTwinEngine` lazily so standalone mock tests run independently."""
    from twin_engine import DigitalTwinEngine

    return DigitalTwinEngine


def _run_closed_loop(
    plant: MockThermalChamber,
    engine: Any,
    n_steps: int,
    setpoint_c: float,
    dt_s: float,
) -> list[tuple[SensorPacket, ActuatorCommand, TelemetryRecord, tuple[float, float, float]]]:
    """Execute `n_steps` closed-loop ticks coupling `MockThermalChamber` and `DigitalTwinEngine`."""
    trace: list[
        tuple[SensorPacket, ActuatorCommand, TelemetryRecord, tuple[float, float, float]]
    ] = []
    packet = plant.read_sensor()
    for _ in range(n_steps):
        cmd, rec = engine.step(packet, setpoint_c=setpoint_c, dt_s=dt_s)
        packet = plant.step(cmd, dt_s=dt_s)
        true_state = plant.get_true_state()
        trace.append((packet, cmd, rec, true_state))
    return trace


# ---------------------------------------------------------------------------
# Standalone MockThermalChamber unit & physics tests
# ---------------------------------------------------------------------------


def test_mock_plant_protocol_and_determinism(cfg: dict[str, Any]) -> None:
    """Verify protocol methods, true state reporting, and fixed-seed determinism."""
    p1 = MockThermalChamber(cfg, mismatch=False, seed=cfg["mock"]["seed"])
    p2 = MockThermalChamber(cfg, mismatch=False, seed=cfg["mock"]["seed"])

    assert p1.get_sync_health().connected is True
    assert p1.get_sync_health().sync_health_pct == 100.0
    t_h0, t_a0, d0 = p1.get_true_state()
    assert t_h0 == pytest.approx(cfg["plant"]["t_amb_c"])
    assert t_a0 == pytest.approx(cfg["plant"]["t_amb_c"])
    assert d0 == 0.0

    cmd = ActuatorCommand(heater_pwm=140, fan_pwm=20)
    for _ in range(40):
        p1.write_actuators(cmd)
        pkt1 = p1.read_sensor()
        pkt2 = p2.step(cmd)
        assert pkt1 == pkt2

    p1.close()
    assert p1.get_sync_health().connected is False
    assert p1.get_sync_health().sync_health_pct == 0.0


def test_mock_plant_delay_buffer_and_rk4_zoh_accuracy(cfg: dict[str, Any]) -> None:
    """Verify exact 20-step dead time and RK4 agreement with exact ZOH matrices."""
    noiseless_cfg = load_config("config.json")
    noiseless_cfg["mock"]["sensor_noise_std_c"] = 0.0
    noiseless_cfg["mock"]["sensor_quantization_c"] = 0.0

    plant = MockThermalChamber(noiseless_cfg, mismatch=False)
    p = noiseless_cfg["plant"]
    ts = float(noiseless_cfg["timing"]["ts_s"])
    delay_steps = round(float(p["theta_s"]) / ts)

    c_h = float(p["c_h_j_per_k"])
    c_a = float(p["c_a_j_per_k"])
    g_ha = float(p["g_ha_w_per_k"])
    g_a0 = float(p["g_a0_w_per_k"])
    kappa_h = float(p["kappa_h_w_per_pwm"])
    t_amb = float(p["t_amb_c"])

    a_cont = np.array([[-g_ha / c_h, g_ha / c_h], [g_ha / c_a, -(g_ha + g_a0) / c_a]])
    b_cont = np.array([[kappa_h / c_h], [0.0]])
    ad, bd, _, _, _ = cont2discrete((a_cont, b_cont, np.eye(2), np.zeros((2, 1))), ts, method="zoh")

    cmd = ActuatorCommand(heater_pwm=150, fan_pwm=0)
    # First `delay_steps` ticks must experience zero delayed heater input.
    for _ in range(delay_steps):
        plant.step(cmd)
        th, ta, _ = plant.get_true_state()
        assert th == pytest.approx(t_amb, abs=1e-12)
        assert ta == pytest.approx(t_amb, abs=1e-12)

    # Next 50 ticks should match exact ZOH propagation of linear 2-state ODE.
    x_tilde = np.zeros((2, 1))
    for _ in range(50):
        plant.step(cmd)
        x_tilde = ad @ x_tilde + bd * 150.0
        th, ta, _ = plant.get_true_state()
        assert th == pytest.approx(t_amb + float(x_tilde[0, 0]), abs=1e-9)
        assert ta == pytest.approx(t_amb + float(x_tilde[1, 0]), abs=1e-9)


def test_mock_plant_mismatch_scaling_nonlinear_fan_and_ambient_drift(
    cfg: dict[str, Any],
) -> None:
    """Verify mismatch mode scales parameters, applies nonlinear fan law, and drifts ambient."""
    plant_nom = MockThermalChamber(cfg, mismatch=False)
    plant_mis = MockThermalChamber(cfg, mismatch=True)

    cmd = ActuatorCommand(heater_pwm=120, fan_pwm=100)
    for _ in range(600):
        plant_nom.step(cmd)
        plant_mis.step(cmd)

    th_nom, ta_nom, _ = plant_nom.get_true_state()
    th_mis, ta_mis, _ = plant_mis.get_true_state()
    assert abs(ta_mis - ta_nom) > 1.0
    assert abs(th_mis - th_nom) > 1.0

    # At steady state with zero heater/fan, mismatch chamber converges to T_amb + drift.
    plant_idle = MockThermalChamber(cfg, mismatch=True)
    idle_cmd = ActuatorCommand(heater_pwm=0, fan_pwm=0)
    for _ in range(2500):
        plant_idle.step(idle_cmd)
    _, ta_idle, _ = plant_idle.get_true_state()
    expected_amb = cfg["plant"]["t_amb_c"] + cfg["mock"]["mismatch_ambient_drift_c"]
    assert ta_idle == pytest.approx(expected_amb, abs=0.05)


def test_mock_plant_multirate_10bit_ds18b20_sensing(cfg: dict[str, Any]) -> None:
    """Verify MAX6675 multi-rate conversion cadence, 0.25 °C quantization, and held stale samples."""
    plant = MockThermalChamber(cfg, mismatch=False, seed=cfg["mock"]["seed"])
    q = float(cfg["mock"]["sensor_quantization_c"])
    ts = float(cfg["timing"]["ts_s"])
    conv_s = float(cfg["mock"]["sensor_conversion_s"])
    cmd = ActuatorCommand(heater_pwm=180, fan_pwm=0)

    fresh_flags: list[int] = []
    held_temp: float | None = None
    accum_s = 0.0
    for _ in range(60):
        pkt = plant.step(cmd)
        fresh_flags.append(pkt.is_fresh)
        # Every emitted reading lies on the 0.25 °C quantization grid.
        assert math.isclose(pkt.temp_c / q, round(pkt.temp_c / q), abs_tol=1e-9)
        accum_s += ts
        expected_fresh = accum_s + 1e-9 >= conv_s
        if expected_fresh:
            while accum_s + 1e-9 >= conv_s:
                accum_s = max(0.0, accum_s - conv_s)
            assert pkt.is_fresh == 1
            held_temp = pkt.temp_c
        else:
            assert pkt.is_fresh == 0
            if held_temp is not None:
                assert pkt.temp_c == held_temp

    assert sum(fresh_flags) == round((60 * ts) / conv_s)


def test_mock_plant_fault_injection_and_clear(cfg: dict[str, Any]) -> None:
    """Verify DOOR_OPEN, HEAT_SPIKE, UNPLUG_SENSOR, FREEZE_SENSOR, and clear_faults."""
    plant = MockThermalChamber(cfg, mismatch=False, seed=cfg["mock"]["seed"])
    cmd = ActuatorCommand(heater_pwm=150, fan_pwm=0)

    for _ in range(100):
        plant.step(cmd)

    # DOOR_OPEN
    plant.inject_fault("DOOR_OPEN")
    _, _, d_door = plant.get_true_state()
    assert d_door == pytest.approx(-10.0)

    # HEAT_SPIKE with custom magnitude
    plant.inject_fault("HEAT_SPIKE", magnitude=24.0)
    _, _, d_spike = plant.get_true_state()
    assert d_spike == pytest.approx(24.0)

    # UNPLUG_SENSOR
    plant.inject_fault("UNPLUG_SENSOR")
    _, ta_before, _ = plant.get_true_state()
    for _ in range(30):
        pkt = plant.step(cmd)
        assert pkt.temp_c <= cfg["faults"]["disconnect_sentinel_c"]
        assert pkt.is_fresh == 0
    _, ta_after, _ = plant.get_true_state()
    assert ta_after > ta_before

    # Clear faults restores normal sensor updates
    plant.clear_faults()
    _, _, d_cleared = plant.get_true_state()
    assert d_cleared == 0.0
    fresh_pkts = [plant.step(cmd) for _ in range(4)]
    assert any(p.is_fresh == 1 and p.temp_c > cfg["faults"]["min_valid_temp_c"] for p in fresh_pkts)

    # FREEZE_SENSOR latches last valid reading and emits is_fresh == 1 on conversion ticks
    plant.inject_fault("FREEZE_SENSOR")
    _, ta_freeze_start, _ = plant.get_true_state()
    frozen_vals = []
    fresh_vals = []
    for _ in range(40):
        pkt = plant.step(cmd)
        frozen_vals.append(pkt.temp_c)
        fresh_vals.append(pkt.is_fresh)
    _, ta_freeze_end, _ = plant.get_true_state()
    assert len(set(frozen_vals)) == 1
    expected_fresh = round((40 * float(cfg["timing"]["ts_s"])) / float(cfg["mock"]["sensor_conversion_s"]))
    assert sum(fresh_vals) == expected_fresh
    assert ta_freeze_end > ta_freeze_start + 1.0


# ---------------------------------------------------------------------------
# Acceptance Criteria 1–3 (MockThermalChamber + DigitalTwinEngine)
# ---------------------------------------------------------------------------


def test_criterion_1a_nominal_observer_and_disturbance_convergence(
    cfg: dict[str, Any],
) -> None:
    """Criterion 1a: RMSE(y_hat - y_true) < 0.25 °C, T_h err < 10%, d_hat tracks -10 W in <= 5 s."""
    Engine = _get_engine_cls()
    ts = float(cfg["timing"]["ts_s"])
    plant = MockThermalChamber(cfg, mismatch=False, seed=cfg["mock"]["seed"])
    engine = Engine(cfg)

    trace = _run_closed_loop(
        plant=plant,
        engine=engine,
        n_steps=600,
        setpoint_c=float(cfg["controller"]["default_setpoint_c"]),
        dt_s=ts,
    )

    after_10s = trace[100:]
    y_err = np.array([rec.y_hat_c - true[1] for _, _, rec, true in after_10s])
    rmse_y = float(np.sqrt(np.mean(y_err**2)))
    assert rmse_y < 0.25

    t_h_rel_errs = [
        abs(rec.t_h_hat_c - true[0]) / max(abs(true[0]), 1.0)
        for _, _, rec, true in after_10s
    ]
    assert max(t_h_rel_errs) < 0.10

    # Inject -10 W step disturbance and verify d_hat converges within 5 s.
    plant.inject_fault("DOOR_OPEN", magnitude=-10.0)
    dist_trace = _run_closed_loop(
        plant=plant,
        engine=engine,
        n_steps=80,
        setpoint_c=float(cfg["controller"]["default_setpoint_c"]),
        dt_s=ts,
    )
    d_hat_at_5s = float(np.mean([rec.d_hat_w for _, _, rec, _ in dist_trace[45:56]]))
    assert abs(d_hat_at_5s - (-10.0)) < 2.5


def test_criterion_1b_mismatch_plant_resilience(cfg: dict[str, Any]) -> None:
    """Criterion 1b: Under ±15–20% mismatch + nonlinear fan + ambient drift, SSE < 0.5 °C and RMSE < 0.35 °C."""
    Engine = _get_engine_cls()
    ts = float(cfg["timing"]["ts_s"])
    setpoint = float(cfg["controller"]["default_setpoint_c"])

    for mode in ("PREDICTIVE_PID", "STATE_FEEDBACK"):
        plant = MockThermalChamber(cfg, mismatch=True, seed=cfg["mock"]["seed"])
        engine = Engine(cfg)
        engine.set_controller_mode(mode)  # type: ignore[arg-type]

        trace = _run_closed_loop(
            plant=plant,
            engine=engine,
            n_steps=1500,
            setpoint_c=setpoint,
            dt_s=ts,
        )
        settled = trace[900:]
        y_err = np.array([rec.y_hat_c - true[1] for _, _, rec, true in settled])
        rmse_y = float(np.sqrt(np.mean(y_err**2)))
        sse = abs(float(np.mean([true[1] for _, _, _, true in trace[-200:]])) - setpoint)

        assert rmse_y < 0.35
        assert sse < 0.5
        assert all(math.isfinite(rec.d_hat_w) for _, _, rec, _ in trace)
        assert all(rec.fault_status != "OVERHEAT" for _, _, rec, _ in trace)


def test_criterion_2_predictive_pid_beats_plain_pid(cfg: dict[str, Any]) -> None:
    """Criterion 2: Predictive PID peak overshoot strictly < Plain PID on 25 -> 55 °C step."""
    Engine = _get_engine_cls()
    ts = float(cfg["timing"]["ts_s"])
    setpoint = 55.0

    def measure_overshoot(mode: ControllerMode) -> float:
        plant = MockThermalChamber(cfg, mismatch=False, seed=cfg["mock"]["seed"])
        engine = Engine(cfg)
        engine.set_controller_mode(mode)
        trace = _run_closed_loop(
            plant=plant,
            engine=engine,
            n_steps=1200,
            setpoint_c=setpoint,
            dt_s=ts,
        )
        peak_ta = max(true[1] for _, _, _, true in trace)
        return peak_ta - setpoint

    overshoot_plain = measure_overshoot("PLAIN_PID")
    overshoot_pred = measure_overshoot("PREDICTIVE_PID")
    print(
        f"Criterion 2 Overshoot -> Plain PID: {overshoot_plain:.3f} °C, "
        f"Predictive PID: {overshoot_pred:.3f} °C"
    )
    assert overshoot_pred < overshoot_plain


def test_criterion_3a_door_open_heat_leak_detection_latency(cfg: dict[str, Any]) -> None:
    """Criterion 3a: DOOR_OPEN (-10 W) triggers HEAT LEAK DETECTED within < 1.5 s."""
    Engine = _get_engine_cls()
    ts = float(cfg["timing"]["ts_s"])
    setpoint = float(cfg["controller"]["default_setpoint_c"])

    plant = MockThermalChamber(cfg, mismatch=False, seed=cfg["mock"]["seed"])
    engine = Engine(cfg)
    _run_closed_loop(plant, engine, n_steps=400, setpoint_c=setpoint, dt_s=ts)

    plant.inject_fault("DOOR_OPEN", magnitude=-10.0)
    fault_trace = _run_closed_loop(plant, engine, n_steps=50, setpoint_c=setpoint, dt_s=ts)

    detected_idx = next(
        (i for i, (_, _, rec, _) in enumerate(fault_trace) if rec.fault_status == "HEAT LEAK DETECTED"),
        None,
    )
    assert detected_idx is not None
    latency_s = (detected_idx + 1) * ts
    assert latency_s < 1.5


def test_criterion_3b_unplug_and_freeze_failsafe_watchdog_and_recovery(
    cfg: dict[str, Any],
) -> None:
    """Criterion 3b: UNPLUG & FREEZE enter FAIL-SAFE VIRTUAL MODE < 1.5 s, gate innovation, derate, 30 s watchdog, bumpless recovery."""
    Engine = _get_engine_cls()
    ts = float(cfg["timing"]["ts_s"])
    setpoint = float(cfg["controller"]["default_setpoint_c"])
    max_virt_pwm = int(cfg["faults"]["virtual_mode_max_heater_pwm"])
    max_dur_s = float(cfg["faults"]["virtual_mode_max_duration_s"])
    safe_fan_pwm = int(cfg["serial"]["safe_fan_pwm"])
    max_step_pwm = float(cfg["controller"]["state_feedback"]["bumpless_max_step_pwm"])

    # --- Part A: UNPLUG_SENSOR -> virtual mode, innovation gated, derated, 30 s watchdog ---
    plant = MockThermalChamber(cfg, mismatch=False, seed=cfg["mock"]["seed"])
    engine = Engine(cfg)
    _run_closed_loop(plant, engine, n_steps=300, setpoint_c=setpoint, dt_s=ts)

    plant.inject_fault("UNPLUG_SENSOR")
    unplug_steps = round((max_dur_s + 5.0) / ts)
    unplug_trace = _run_closed_loop(plant, engine, n_steps=unplug_steps, setpoint_c=setpoint, dt_s=ts)

    first_virt_idx = next(
        (
            i
            for i, (_, _, rec, _) in enumerate(unplug_trace)
            if rec.fault_status == "FAIL-SAFE VIRTUAL MODE"
        ),
        None,
    )
    assert first_virt_idx is not None
    assert (first_virt_idx + 1) * ts < 1.5

    # Innovation gated off: y_hat must remain physically plausible (never dragged toward -999).
    # Bumpless derating ramps heater ceiling to <= max_virt_pwm within <= 1.5 s.
    ramp_ticks = math.ceil((255 - max_virt_pwm) / (0.8 * max_step_pwm)) + 1
    for offset, (_, cmd, rec, _) in enumerate(unplug_trace[first_virt_idx:]):
        assert rec.virtual_mode_active is True
        assert rec.y_hat_c > cfg["faults"]["min_valid_temp_c"]
        if offset >= ramp_ticks:
            assert cmd.heater_pwm <= max_virt_pwm

    # After 30 s virtual-mode watchdog expires, heater must shut down and fan go to safe_fan_pwm.
    final_cmd = unplug_trace[-1][1]
    assert final_cmd.heater_pwm == 0
    assert final_cmd.fan_pwm == safe_fan_pwm

    # --- Part B: FREEZE_SENSOR during active ramp -> virtual mode < 1.5 s & bumpless recovery ---
    plant_f = MockThermalChamber(cfg, mismatch=False, seed=cfg["mock"]["seed"])
    engine_f = Engine(cfg)
    pre_trace = _run_closed_loop(plant_f, engine_f, n_steps=120, setpoint_c=setpoint, dt_s=ts)
    last_pre_pwm = pre_trace[-1][1].heater_pwm

    plant_f.inject_fault("FREEZE_SENSOR")
    freeze_trace = _run_closed_loop(plant_f, engine_f, n_steps=40, setpoint_c=setpoint, dt_s=ts)

    freeze_virt_idx = next(
        (
            i
            for i, (_, _, rec, _) in enumerate(freeze_trace)
            if rec.fault_status == "FAIL-SAFE VIRTUAL MODE"
        ),
        None,
    )
    assert freeze_virt_idx is not None
    assert (freeze_virt_idx + 1) * ts < 1.5

    # Check bumpless entry into FAIL-SAFE VIRTUAL MODE.
    entry_prev = last_pre_pwm if freeze_virt_idx == 0 else freeze_trace[freeze_virt_idx - 1][1].heater_pwm
    assert abs(freeze_trace[freeze_virt_idx][1].heater_pwm - entry_prev) <= max_step_pwm

    # Clear fault and check bumpless recovery back to normal mode.
    plant_f.clear_faults()
    rec_trace = _run_closed_loop(plant_f, engine_f, n_steps=80, setpoint_c=setpoint, dt_s=ts)

    recovered_idx = next(
        (
            i
            for i, (_, _, rec, _) in enumerate(rec_trace)
            if not rec.virtual_mode_active and rec.fault_status not in _FAULT_ALARM_STATUSES
        ),
        None,
    )
    assert recovered_idx is not None
    prev_pwm = (
        freeze_trace[-1][1].heater_pwm
        if recovered_idx == 0
        else rec_trace[recovered_idx - 1][1].heater_pwm
    )
    assert abs(rec_trace[recovered_idx][1].heater_pwm - prev_pwm) <= max_step_pwm


def test_criterion_3c_heat_spike_overheat_and_tmax_cutoff(cfg: dict[str, Any]) -> None:
    """Criterion 3c: HEAT_SPIKE triggers OVERHEAT with fan = 255 and hard cutoff at t_max_c."""
    Engine = _get_engine_cls()
    ts = float(cfg["timing"]["ts_s"])
    t_max_c = float(cfg["faults"]["t_max_c"])

    plant = MockThermalChamber(cfg, mismatch=False, seed=cfg["mock"]["seed"])
    engine = Engine(cfg)
    _run_closed_loop(plant, engine, n_steps=300, setpoint_c=65.0, dt_s=ts)

    # Strong positive thermal runaway spike (> fan max cooling capacity, within physical dT/dt) drives past t_warn_c and t_max_c.
    plant.inject_fault("HEAT_SPIKE", magnitude=220.0)
    spike_trace = _run_closed_loop(plant, engine, n_steps=1200, setpoint_c=65.0, dt_s=ts)

    overheat_records = [
        (cmd, rec, true)
        for _, cmd, rec, true in spike_trace
        if rec.fault_status == "OVERHEAT"
    ]
    assert len(overheat_records) > 0
    fan_enabled = bool(cfg["controller"]["fan"].get("enabled", True))
    if fan_enabled:
        assert all(cmd.fan_pwm == 255 for cmd, _, _ in overheat_records)
    else:
        assert all(cmd.heater_pwm == 0 and cmd.fan_pwm == 0 for cmd, _, _ in overheat_records)

    at_or_above_tmax = [
        (cmd, rec, true)
        for _, cmd, rec, true in spike_trace
        if rec.y_meas_c >= t_max_c or rec.y_hat_c >= t_max_c
    ]
    assert len(at_or_above_tmax) > 0
    expected_fan = 255 if fan_enabled else 0
    assert all(
        cmd.heater_pwm == 0 and cmd.fan_pwm == expected_fan for cmd, _, _ in at_or_above_tmax
    )


def test_criterion_3d_ten_minute_zero_false_alarms(cfg: dict[str, Any]) -> None:
    """Criterion 3d: Zero false fault alarms over a deterministic 10-minute noisy nominal run."""
    Engine = _get_engine_cls()
    ts = float(cfg["timing"]["ts_s"])
    n_steps_10min = round(600.0 / ts)  # 6000 ticks

    plant = MockThermalChamber(cfg, mismatch=False, seed=cfg["mock"]["seed"])
    engine = Engine(cfg)
    trace = _run_closed_loop(
        plant=plant,
        engine=engine,
        n_steps=n_steps_10min,
        setpoint_c=float(cfg["controller"]["default_setpoint_c"]),
        dt_s=ts,
    )

    false_alarms = [
        (idx, rec.fault_status, rec.residual_c, rec.d_hat_w)
        for idx, (_, _, rec, _) in enumerate(trace)
        if rec.fault_status in _FAULT_ALARM_STATUSES
    ]
    assert false_alarms == []


def test_criterion_3e_bumpless_transfer(cfg: dict[str, Any]) -> None:
    """Criterion 3e: Mode switches and Normal <-> Virtual Mode keep step jump <= bumpless_max_step_pwm."""
    Engine = _get_engine_cls()
    ts = float(cfg["timing"]["ts_s"])
    setpoint = float(cfg["controller"]["default_setpoint_c"])
    max_step = float(cfg["controller"]["state_feedback"]["bumpless_max_step_pwm"])

    plant = MockThermalChamber(cfg, mismatch=False, seed=cfg["mock"]["seed"])
    engine = Engine(cfg)

    packet = plant.read_sensor()
    prev_pwm: int | None = None
    switch_schedule: dict[int, ControllerMode] = {
        150: "STATE_FEEDBACK",
        300: "PREDICTIVE_PID",
        450: "PLAIN_PID",
        600: "STATE_FEEDBACK",
    }

    for k in range(1000):
        if k in switch_schedule:
            engine.set_controller_mode(switch_schedule[k])
        if k == 700:
            plant.inject_fault("UNPLUG_SENSOR")
        if k == 760:
            plant.clear_faults()

        cmd, _ = engine.step(packet, setpoint_c=setpoint, dt_s=ts)
        if prev_pwm is not None:
            if k in switch_schedule or k in range(700, 725) or k in range(760, 810):
                assert abs(cmd.heater_pwm - prev_pwm) <= max_step
        prev_pwm = cmd.heater_pwm
        packet = plant.step(cmd, dt_s=ts)


def test_moderate_heat_spike_and_post_watchdog_recovery(cfg: dict[str, Any]) -> None:
    """Verify UI default Heat Spike triggers OVERHEAT and >30s virtual watchdog recovers."""
    Engine = _get_engine_cls()
    ts = float(cfg["timing"]["ts_s"])
    setpoint = float(cfg["controller"]["default_setpoint_c"])

    # 1. Default UI HEAT_SPIKE (40 W) must trigger OVERHEAT and cut lamps (fan=0 when fanless)
    plant = MockThermalChamber(cfg, mismatch=False, seed=cfg["mock"]["seed"])
    engine = Engine(cfg)
    _run_closed_loop(plant, engine, n_steps=300, setpoint_c=setpoint, dt_s=ts)
    plant.inject_fault("HEAT_SPIKE")
    spike_trace = _run_closed_loop(plant, engine, n_steps=150, setpoint_c=setpoint, dt_s=ts)
    overheat_cmds = [cmd for _, cmd, rec, _ in spike_trace if rec.fault_status == "OVERHEAT"]
    assert len(overheat_cmds) > 0
    fan_enabled = bool(cfg["controller"]["fan"].get("enabled", True))
    if fan_enabled:
        assert all(cmd.fan_pwm == 255 for cmd in overheat_cmds)
    else:
        assert all(cmd.heater_pwm == 0 and cmd.fan_pwm == 0 for cmd in overheat_cmds)

    # 2. Post->30s watchdog recovery when sensor reconnects with valid fresh packets
    plant_w = MockThermalChamber(cfg, mismatch=False, seed=cfg["mock"]["seed"])
    engine_w = Engine(cfg)
    _run_closed_loop(plant_w, engine_w, n_steps=100, setpoint_c=setpoint, dt_s=ts)
    plant_w.inject_fault("UNPLUG_SENSOR")
    max_dur = float(cfg["faults"]["virtual_mode_max_duration_s"])
    expired_trace = _run_closed_loop(
        plant_w, engine_w, n_steps=round((max_dur + 3.0) / ts), setpoint_c=setpoint, dt_s=ts
    )
    assert expired_trace[-1][1].heater_pwm == 0
    assert expired_trace[-1][1].fan_pwm == int(cfg["serial"]["safe_fan_pwm"])

    plant_w.clear_faults()
    rec_trace = _run_closed_loop(plant_w, engine_w, n_steps=60, setpoint_c=setpoint, dt_s=ts)
    assert rec_trace[-1][2].virtual_mode_active is False
    assert rec_trace[-1][2].fault_status != "FAIL-SAFE VIRTUAL MODE"
