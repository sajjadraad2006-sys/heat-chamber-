"""Unit tests for DigitalTwinEngine control math, observer stability, multi-rate
gating, Predictive PID overshoot reduction, bumpless transfer, fault isolation,
and SysID fitting (`sys_id.py`).
"""

from __future__ import annotations

import collections
import csv
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from contracts import ActuatorCommand, SensorPacket, load_config
from sys_id import (
    compute_metrics,
    fit_fopdt,
    fit_two_state_from_fopdt,
    run_sys_id,
    simulate_fopdt,
    simulate_two_state,
)
from twin_engine import DigitalTwinEngine, check_observability


class _StandalonePlantSim:
    """Minimal deterministic 2-state chamber simulator for engine unit tests."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        p = cfg["plant"]
        self.ts = float(cfg["timing"]["ts_s"])
        self.c_h = float(p["c_h_j_per_k"])
        self.c_a = float(p["c_a_j_per_k"])
        self.g_ha = float(p["g_ha_w_per_k"])
        self.g_a0 = float(p["g_a0_w_per_k"])
        self.kappa_h = float(p["kappa_h_w_per_pwm"])
        self.kappa_f = float(p["kappa_f_w_per_k_pwm"])
        self.t_amb = float(p["t_amb_c"])
        self.theta_s = float(p["theta_s"])
        self.t_h = self.t_amb
        self.t_a = self.t_amb
        self.d_dist = 0.0
        nd = int(round(self.theta_s / self.ts))
        self.buf: collections.deque[tuple[float, float]] = collections.deque(
            [(0.0, 0.0)] * nd, maxlen=max(1, nd)
        )
        self.tick = 0
        self.conv_ticks = max(1, int(round(float(cfg["mock"]["sensor_conversion_s"]) / self.ts)))
        self.held_temp = self.t_a

    def step(self, cmd: ActuatorCommand) -> SensorPacket:
        uh_d, uf_d = self.buf[0]
        self.buf.append((float(cmd.heater_pwm), float(cmd.fan_pwm)))
        sub = 10
        dt = self.ts / sub
        for _ in range(sub):
            dth = (-self.g_ha * (self.t_h - self.t_a) + self.kappa_h * uh_d) / self.c_h
            dta = (
                self.g_ha * (self.t_h - self.t_a)
                - (self.g_a0 + self.kappa_f * uf_d) * (self.t_a - self.t_amb)
                + self.d_dist
            ) / self.c_a
            self.t_h += dth * dt
            self.t_a += dta * dt

        self.tick += 1
        is_fresh = 1 if (self.tick % self.conv_ticks == 0) else 0
        if is_fresh:
            self.held_temp = self.t_a
        return SensorPacket(
            temp_c=self.held_temp,
            is_fresh=is_fresh,
            rx_timestamp_s=self.tick * self.ts,
        )


@pytest.fixture
def base_config() -> dict[str, Any]:
    return load_config(Path(__file__).resolve().parent.parent / "config.json")


def test_zoh_observability_and_conditioning(base_config: dict[str, Any]) -> None:
    engine = DigitalTwinEngine(base_config)
    diag = engine.get_diagnostics()

    assert diag["Ad"].shape == (3, 3)
    assert diag["Bd"].shape == (3, 2)
    assert diag["Cd"].shape == (1, 3)
    assert diag["rank"] == 3
    assert np.isfinite(diag["cond"]) and diag["cond"] < 1e6
    print(f"\n[Observability] rank={diag['rank']}, cond={diag['cond']:.3e}")

    # Verify check_observability fails loudly when rank < 3
    bad_ad = np.eye(3, dtype=np.float64)
    bad_cd = np.array([[0.0, 1.0, 0.0]], dtype=np.float64)
    with pytest.raises(RuntimeError):
        check_observability(bad_ad, bad_cd)


def test_observer_speed_stability_sweep(base_config: dict[str, Any]) -> None:
    engine = DigitalTwinEngine(base_config)
    s_min = float(base_config["observer"]["pole_speed_min"])
    s_max = float(base_config["observer"]["pole_speed_max"])

    for speed in np.linspace(s_min, s_max, 7):
        engine.set_observer_speed(float(speed))
        diag = engine.get_diagnostics()
        Ad = diag["Ad"]
        Cd = diag["Cd"]
        L = diag["L"]
        e1 = float(np.max(np.abs(np.linalg.eigvals(Ad - L @ Cd))))
        e2 = float(np.max(np.abs(np.linalg.eigvals(Ad @ (Ad - L @ Cd)))))
        assert e1 < 1.0, f"Single-rate unstable at speed={speed}: {e1}"
        assert e2 < 1.0, f"Multi-rate unstable at speed={speed}: {e2}"

    with pytest.raises(ValueError):
        engine.set_observer_speed(s_min - 0.1)
    with pytest.raises(ValueError):
        engine.set_observer_speed(s_max + 0.1)


def test_multirate_is_fresh_gating(base_config: dict[str, Any]) -> None:
    engine = DigitalTwinEngine(base_config)
    diag = engine.get_diagnostics()
    Ad = diag["Ad"]
    t_amb = float(base_config["plant"]["t_amb_c"])

    # Step 1: held packet (is_fresh=0) with offset measurement must NOT apply innovation L
    pkt_held = SensorPacket(temp_c=t_amb + 3.0, is_fresh=0, rx_timestamp_s=0.1)
    _, rec1 = engine.step(pkt_held, setpoint_c=55.0)
    assert rec1.y_hat_c == pytest.approx(t_amb, abs=1e-9)

    # Next tick prediction should remain strictly zero-innovation (x_hat_dev == 0 when u_delayed == 0)
    pkt_held2 = SensorPacket(temp_c=t_amb + 3.0, is_fresh=0, rx_timestamp_s=0.2)
    _, rec2 = engine.step(pkt_held2, setpoint_c=55.0)
    assert rec2.y_hat_c == pytest.approx(t_amb, abs=1e-9)
    assert rec2.d_hat_w == pytest.approx(0.0, abs=1e-9)

    # Step 3: fresh packet (is_fresh=1) MUST trigger innovation update on next tick
    pkt_fresh = SensorPacket(temp_c=t_amb + 3.0, is_fresh=1, rx_timestamp_s=0.3)
    engine.step(pkt_fresh, setpoint_c=55.0)
    pkt_next = SensorPacket(temp_c=t_amb + 3.0, is_fresh=0, rx_timestamp_s=0.4)
    _, rec4 = engine.step(pkt_next, setpoint_c=55.0)
    assert rec4.y_hat_c > t_amb + 0.1
    assert np.all(np.isfinite(Ad))

    # Disconnect sentinel (-999.0) even with is_fresh=0 must NEVER poison observer
    engine.reset()
    for k in range(5):
        _, rec_disc = engine.step(
            SensorPacket(temp_c=-999.0, is_fresh=0, rx_timestamp_s=(k + 1) * 0.1),
            setpoint_c=55.0,
        )
        assert abs(rec_disc.y_hat_c - t_amb) < 5.0
        assert abs(rec_disc.d_hat_w) < 1e-6


def test_exact_kd_disturbance_cancellation(base_config: dict[str, Any]) -> None:
    engine = DigitalTwinEngine(base_config)
    diag = engine.get_diagnostics()
    kappa_h = float(base_config["plant"]["kappa_h_w_per_pwm"])
    g_ha = float(base_config["plant"]["g_ha_w_per_k"])
    k_sf = diag["K_sf"]
    k_d = diag["k_d"]

    k_d_analytic = -(1.0 / kappa_h + float(k_sf[0, 0]) / g_ha)
    assert k_d == pytest.approx(k_d_analytic, rel=1e-10, abs=1e-12)

    # Closed-loop State-Feedback steady-state zero-error check under -10 W heat leak
    engine.set_controller_mode("STATE_FEEDBACK")
    plant = _StandalonePlantSim(base_config)
    pkt = SensorPacket(temp_c=plant.t_a, is_fresh=1, rx_timestamp_s=0.0)
    for k in range(1800):
        if k == 800:
            plant.d_dist = -10.0
        cmd, rec = engine.step(pkt, setpoint_c=55.0)
        pkt = plant.step(cmd)

    assert abs(plant.t_a - 55.0) < 0.1
    assert abs(rec.d_hat_w - (-10.0)) < 0.3


def test_predictive_pid_lowers_overshoot_vs_plain_pid(base_config: dict[str, Any]) -> None:
    def run_mode(mode: str) -> float:
        engine = DigitalTwinEngine(base_config)
        engine.set_controller_mode(mode)  # type: ignore[arg-type]
        plant = _StandalonePlantSim(base_config)
        pkt = SensorPacket(temp_c=plant.t_a, is_fresh=1, rx_timestamp_s=0.0)
        max_temp = plant.t_a
        for _ in range(1200):
            cmd, _ = engine.step(pkt, setpoint_c=55.0)
            pkt = plant.step(cmd)
            if plant.t_a > max_temp:
                max_temp = plant.t_a
        return max_temp - 55.0

    overshoot_plain = run_mode("PLAIN_PID")
    overshoot_pred = run_mode("PREDICTIVE_PID")
    print(
        f"\n[Overshoot 25->55 C] Plain PID = {overshoot_plain:.3f} C, "
        f"Predictive PID = {overshoot_pred:.3f} C"
    )
    assert overshoot_pred < overshoot_plain
    assert overshoot_pred < 1.5


def test_bumpless_mode_transitions(base_config: dict[str, Any]) -> None:
    engine = DigitalTwinEngine(base_config)
    engine.set_controller_mode("PREDICTIVE_PID")
    plant = _StandalonePlantSim(base_config)
    max_step_bound = float(base_config["controller"]["state_feedback"]["bumpless_max_step_pwm"])

    pkt = SensorPacket(temp_c=plant.t_a, is_fresh=1, rx_timestamp_s=0.0)
    prev_pwm = 0
    transition_ticks = {300: "STATE_FEEDBACK", 350: "PLAIN_PID", 400: "STATE_FEEDBACK", 450: "PREDICTIVE_PID"}

    for k in range(550):
        if k in transition_ticks:
            engine.set_controller_mode(transition_ticks[k])  # type: ignore[arg-type]
        cmd, _ = engine.step(pkt, setpoint_c=55.0)
        if k > 0 and any(abs(k - t) <= 5 for t in transition_ticks):
            jump = abs(cmd.heater_pwm - prev_pwm)
            assert jump <= max_step_bound, f"Spike at tick {k}: jump={jump} > {max_step_bound}"
        prev_pwm = cmd.heater_pwm
        pkt = plant.step(cmd)


def test_fault_isolation_virtual_freeze_leak_overheat(base_config: dict[str, Any]) -> None:
    # 1. Disconnect -> Virtual mode -> Recovery
    engine = DigitalTwinEngine(base_config)
    plant = _StandalonePlantSim(base_config)
    pkt = SensorPacket(temp_c=plant.t_a, is_fresh=1, rx_timestamp_s=0.0)
    for _ in range(100):
        cmd, _ = engine.step(pkt, setpoint_c=55.0)
        pkt = plant.step(cmd)

    prev_u = cmd.heater_pwm
    for k in range(15):
        cmd, rec = engine.step(
            SensorPacket(temp_c=-999.0, is_fresh=0, rx_timestamp_s=10.0 + k * 0.1),
            setpoint_c=55.0,
        )
        assert abs(cmd.heater_pwm - prev_u) <= float(
            base_config["controller"]["state_feedback"]["bumpless_max_step_pwm"]
        )
        prev_u = cmd.heater_pwm
    assert rec.fault_status == "FAIL-SAFE VIRTUAL MODE"
    assert rec.virtual_mode_active is True
    assert rec.heater_pwm <= int(base_config["faults"]["virtual_mode_max_heater_pwm"])

    # Recover with valid fresh packets
    rec_samples = int(base_config["faults"]["recovery_valid_samples"])
    for k in range(rec_samples + 1):
        cmd, rec = engine.step(
            SensorPacket(temp_c=rec.y_hat_c, is_fresh=1, rx_timestamp_s=12.0 + k * 0.1),
            setpoint_c=55.0,
        )
    assert rec.virtual_mode_active is False

    # 2. Sensor freeze detection (fresh constant values while model predicts change)
    engine.reset()
    frozen_t = float(base_config["plant"]["t_amb_c"])
    for k in range(60):
        cmd, rec = engine.step(
            SensorPacket(temp_c=frozen_t, is_fresh=1, rx_timestamp_s=(k + 1) * 0.1),
            setpoint_c=55.0,
        )
        if rec.fault_status == "FAIL-SAFE VIRTUAL MODE":
            break
    assert rec.fault_status == "FAIL-SAFE VIRTUAL MODE"

    # 3. Overheat hard cutoff at T >= t_max_c
    engine.reset()
    t_max = float(base_config["faults"]["t_max_c"])
    fan_enabled = bool(base_config["controller"]["fan"].get("enabled", True))
    cmd, rec = engine.step(
        SensorPacket(temp_c=t_max + 0.5, is_fresh=1, rx_timestamp_s=0.1),
        setpoint_c=55.0,
    )
    assert rec.fault_status == "OVERHEAT"
    assert cmd.heater_pwm == 0
    assert cmd.fan_pwm == (255 if fan_enabled else 0)

    # 4. Heat leak isolation under door-open disturbance
    engine.reset()
    plant = _StandalonePlantSim(base_config)
    pkt = SensorPacket(temp_c=plant.t_a, is_fresh=1, rx_timestamp_s=0.0)
    saw_leak = False
    for k in range(1200):
        if k == 600:
            plant.d_dist = -10.0
        cmd, rec = engine.step(pkt, setpoint_c=55.0)
        if rec.fault_status == "HEAT LEAK DETECTED":
            saw_leak = True
        pkt = plant.step(cmd)
    assert saw_leak

    # 5. Virtual mode 30 s watchdog -> safe shutdown
    engine.reset()
    max_dur = float(base_config["faults"]["virtual_mode_max_duration_s"])
    n_ticks = int(round(max_dur / float(base_config["timing"]["ts_s"]))) + 5
    for k in range(n_ticks):
        cmd, rec = engine.step(
            SensorPacket(temp_c=-999.0, is_fresh=0, rx_timestamp_s=(k + 1) * 0.1),
            setpoint_c=55.0,
        )
    assert rec.virtual_mode_active is True
    assert cmd.heater_pwm == 0
    assert cmd.fan_pwm == int(base_config["serial"]["safe_fan_pwm"])


def test_fan_hysteresis_and_overshoot_predicted_badge(base_config: dict[str, Any]) -> None:
    engine = DigitalTwinEngine(base_config)
    engine.set_controller_mode("PREDICTIVE_PID")
    plant = _StandalonePlantSim(base_config)
    pkt = SensorPacket(temp_c=plant.t_a, is_fresh=1, rx_timestamp_s=0.0)
    saw_overshoot_badge = False
    for _ in range(400):
        cmd, rec = engine.step(pkt, setpoint_c=55.0)
        if rec.fault_status == "OVERSHOOT PREDICTED":
            saw_overshoot_badge = True
        assert cmd.fan_pwm == 0
        pkt = plant.step(cmd)
    assert saw_overshoot_badge

    # Lamp-only heat reduction: when temperature exceeds setpoint, lamps cut to 0 PWM (no fan)
    engine.reset(initial_temp_c=58.0)
    cmd_hot, _ = engine.step(
        SensorPacket(temp_c=58.0, is_fresh=1, rx_timestamp_s=0.1),
        setpoint_c=50.0,
    )
    assert cmd_hot.heater_pwm == 0
    assert cmd_hot.fan_pwm == 0

    # When fan is explicitly enabled in config, hysteresis still operates properly
    import copy

    fan_cfg = copy.deepcopy(base_config)
    fan_cfg["controller"]["fan"]["enabled"] = True
    fan_cfg["controller"]["fan"]["auto_pwm"] = 160
    fan_cfg["plant"]["kappa_f_w_per_k_pwm"] = 0.01
    fan_engine = DigitalTwinEngine(fan_cfg)
    fan_engine.reset(initial_temp_c=55.0)
    sp = 55.0
    on_t = sp + float(fan_cfg["controller"]["fan"]["on_margin_c"])
    off_t = sp + float(fan_cfg["controller"]["fan"]["off_margin_c"])

    cmd_below, _ = fan_engine.step(SensorPacket(temp_c=sp + 1.0, is_fresh=1, rx_timestamp_s=0.1), setpoint_c=sp)
    assert cmd_below.fan_pwm == 0
    cmd_mid, _ = fan_engine.step(SensorPacket(temp_c=sp + 1.6, is_fresh=1, rx_timestamp_s=0.2), setpoint_c=sp)
    assert cmd_mid.fan_pwm == 0
    cmd_on, _ = fan_engine.step(SensorPacket(temp_c=on_t + 0.1, is_fresh=1, rx_timestamp_s=0.3), setpoint_c=sp)
    assert cmd_on.fan_pwm == 160
    fan_engine.step(SensorPacket(temp_c=sp + 1.5, is_fresh=1, rx_timestamp_s=0.4), setpoint_c=sp)
    cmd_hyst, _ = fan_engine.step(SensorPacket(temp_c=sp + 1.0, is_fresh=1, rx_timestamp_s=0.5), setpoint_c=sp)
    assert cmd_hyst.fan_pwm == 160
    cmd_off, _ = fan_engine.step(SensorPacket(temp_c=off_t - 0.1, is_fresh=1, rx_timestamp_s=0.6), setpoint_c=sp)
    assert cmd_off.fan_pwm == 0


def test_sys_id_fitting_and_csv_pipeline(base_config: dict[str, Any], tmp_path: Path) -> None:
    ts_s = float(base_config["timing"]["ts_s"])
    t_amb = float(base_config["plant"]["t_amb_c"])
    rng = np.random.default_rng(123)

    # Synthetic FOPDT identification check
    t_fopdt = np.arange(0.0, 120.0, ts_s)
    u_fopdt = np.full_like(t_fopdt, 153.0)
    y_fopdt = simulate_fopdt(t_fopdt, u_fopdt, t_amb, 0.30, 33.0, 3.3) + rng.normal(0.0, 0.05, size=t_fopdt.size)
    fitted_f = fit_fopdt(t_fopdt, u_fopdt, y_fopdt, t_amb)
    assert abs(fitted_f["k_c_per_pwm"] - 0.30) < 0.02
    assert abs(fitted_f["tau_s"] - 33.0) < 2.0
    assert abs(fitted_f["theta_s"] - 3.3) < 0.5

    # Synthetic 2-state heating + cooling + held-out 40% PWM validation
    plant_p = base_config["plant"]
    t_train = np.arange(0.0, 180.0, ts_s)
    uh_train = np.where(t_train < 120.0, 153.0, 0.0)
    uf_train = np.where(t_train >= 120.0, 200.0, 0.0)
    y_train = simulate_two_state(t_train, uh_train, uf_train, t_amb, plant_p) + rng.normal(
        0.0, 0.05, size=t_train.size
    )

    t_val = np.arange(0.0, 90.0, ts_s)
    uh_val = np.full_like(t_val, 102.0)
    uf_val = np.zeros_like(t_val)
    y_val = simulate_two_state(t_val, uh_val, uf_val, t_amb, plant_p) + rng.normal(
        0.0, 0.05, size=t_val.size
    )

    fopdt_tr = fit_fopdt(t_train[:1200], uh_train[:1200], y_train[:1200], t_amb)
    split_f = float(base_config["sys_id"]["parameter_split_ch_fraction"])
    two_st = fit_two_state_from_fopdt(t_train, uh_train, uf_train, y_train, t_amb, fopdt_tr, split_f)
    y_val_pred = simulate_two_state(t_val, uh_val, uf_val, t_amb, two_st)
    metrics = compute_metrics(y_val, y_val_pred)
    assert metrics["nrmse"] < 0.05
    assert metrics["r2"] > 0.98

    # End-to-end CSV run_sys_id without mutating config.json
    csv_file = tmp_path / "synthetic_step.csv"
    with csv_file.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["phase", "time_s", "u_heater", "u_fan", "y_temp"])
        for i in range(len(t_train)):
            w.writerow(["train", t_train[i], uh_train[i], uf_train[i], y_train[i]])
        for i in range(len(t_val)):
            w.writerow(["validation", t_val[i], uh_val[i], uf_val[i], y_val[i]])

    cfg_path = Path(__file__).resolve().parent.parent / "config.json"
    result = run_sys_id("csv", str(cfg_path), csv_path=str(csv_file), write_config=False)
    assert result["rank"] == 3
    assert result["validation_metrics"]["nrmse"] < 0.05
    assert result["validation_metrics"]["r2"] > 0.98
    assert "System Identification" in result["derivation_markdown"]


def test_lamp_only_downward_setpoint_heat_reduction(base_config: dict[str, Any]) -> None:
    """Verify all 3 controllers reduce heat cleanly by dimming/turning off lamps with fan_pwm=0."""
    for mode in ("PLAIN_PID", "PREDICTIVE_PID", "STATE_FEEDBACK"):
        engine = DigitalTwinEngine(base_config)
        engine.set_controller_mode(mode)  # type: ignore[arg-type]
        plant = _StandalonePlantSim(base_config)
        pkt = SensorPacket(temp_c=plant.t_a, is_fresh=1, rx_timestamp_s=0.0)

        # Warm up toward 60 C
        for _ in range(900):
            cmd, _ = engine.step(pkt, setpoint_c=60.0)
            assert cmd.fan_pwm == 0
            pkt = plant.step(cmd)
        assert abs(plant.t_a - 60.0) < 0.5

        # Step setpoint down to 45 C -> lamps must drop to 0 and chamber cools passively to 45 C
        min_lamp_after_drop = 255
        for k in range(1200):
            cmd, _ = engine.step(pkt, setpoint_c=45.0)
            assert cmd.fan_pwm == 0
            if k < 50:
                min_lamp_after_drop = min(min_lamp_after_drop, cmd.heater_pwm)
            pkt = plant.step(cmd)

        assert min_lamp_after_drop == 0
        assert abs(plant.t_a - 45.0) < 0.35
