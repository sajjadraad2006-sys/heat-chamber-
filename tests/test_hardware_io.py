"""Hardware I/O, fake MCU socket://, real-time jitter, and resilience tests.

Verifies:
1. 20-second real-time mock closed-loop execution (`p99_jitter_ms < 5.0`,
   `overrun_count == 0`).
2. Stale RX queue draining (newest valid packet retained) and malformed packet
   resilience without loop crash.
3. MCU local command watchdog (`> mcu_watchdog_timeout_ms` -> `heater_pwm == 0`).
4. Full closed-loop `SerialPlantIO` <-> `FakeMCUServer` over
   `socket://127.0.0.1:<ephemeral_port>` covering multi-rate `is_fresh`,
   mid-run `simulate_disconnect` -> `LINK LOST` safe PWM `(0, 255)` ->
   non-blocking automatic reconnect and recovery.
"""

from __future__ import annotations

import socket
import sys
import time
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from contracts import ActuatorCommand, load_config
from fake_mcu import FakeMCUServer
from hardware_io import RealTimeControlLoop, SerialPlantIO
from mock_plant import MockThermalChamber
from twin_engine import DigitalTwinEngine


def test_realtime_20s_mock_jitter_and_zero_overruns() -> None:
    """Verify 20 s RealTimeControlLoop meets < 5 ms p99 jitter and 0 overruns."""
    cfg = load_config("config.json")
    plant = MockThermalChamber(cfg)
    engine = DigitalTwinEngine(cfg)
    loop = RealTimeControlLoop(plant, engine, cfg)

    try:
        loop.set_setpoint(55.0)
        loop.start()
        time.sleep(20.0)
    finally:
        loop.stop()
        plant.close()

    stats = loop.get_timing_stats()
    snapshot = loop.get_snapshot(max_points=50)
    print(
        f"\n[20s RT Mock] tick_count={stats.tick_count}, "
        f"p99_jitter_ms={stats.p99_jitter_ms:.3f}, "
        f"last_latency_ms={stats.last_latency_ms:.3f}, "
        f"overrun_count={stats.overrun_count}"
    )

    assert stats.tick_count >= 180
    assert stats.p99_jitter_ms < 5.0
    assert stats.overrun_count == 0
    assert len(snapshot) == 50
    assert snapshot[-1].t_h_true_c is not None


def test_serial_stale_rx_flushing_and_malformed_packet_resilience() -> None:
    """Verify SerialPlantIO drains stale RX lines and survives malformed packets."""
    cfg = load_config("config.json")
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    srv.settimeout(2.0)
    port = int(srv.getsockname()[1])

    plant = SerialPlantIO(cfg, port_override=f"socket://127.0.0.1:{port}")
    conn, _ = srv.accept()
    try:
        # 1. Queue 4 packets at once: stale lines must be discarded, newest kept.
        conn.sendall(b"25.00,0\n30.00,0\n35.00,0\n42.50,1\n")
        time.sleep(0.05)
        pkt = plant.read_sensor()
        assert pkt.temp_c == pytest.approx(42.50)
        assert pkt.is_fresh == 1

        # 2. Inject malformed packets followed by a valid packet.
        conn.sendall(b"bad_line\nnan,1\n36.0,2\n36.0\n38.75,1\n")
        time.sleep(0.05)
        pkt2 = plant.read_sensor()
        sync = plant.get_sync_health()

        assert pkt2.temp_c == pytest.approx(38.75)
        assert pkt2.is_fresh == 1
        assert sync.malformed_packets == 4
        assert sync.connected is True
    finally:
        conn.close()
        plant.close()
        srv.close()


def test_fake_mcu_watchdog_timeout_forces_safe_heater_zero() -> None:
    """Verify FakeMCUServer forces heater=0 when PC commands stop arriving."""
    cfg = load_config("config.json")
    server = FakeMCUServer(cfg, host="127.0.0.1", port=0)
    server.start()
    plant = SerialPlantIO(cfg, port_override=server.serial_url)

    try:
        plant.write_actuators(ActuatorCommand(heater_pwm=200, fan_pwm=0))
        deadline = time.perf_counter() + 1.0
        while time.perf_counter() < deadline:
            if server.get_last_command().heater_pwm == 200:
                break
            time.sleep(0.02)
        assert server.get_last_command().heater_pwm == 200

        # Stop sending commands longer than mcu_watchdog_timeout_ms (1000 ms).
        wait_s = float(cfg["serial"]["mcu_watchdog_timeout_ms"]) / 1000.0 + 0.35
        time.sleep(wait_s)

        safe_cmd = server.get_last_command()
        assert safe_cmd.heater_pwm == int(cfg["serial"]["safe_heater_pwm"])
        assert safe_cmd.fan_pwm == int(cfg["serial"]["safe_fan_pwm"])
    finally:
        plant.close()
        server.stop()


def test_graceful_unplugged_startup_then_auto_connect() -> None:
    """Verify SerialPlantIO + RealTimeControlLoop boots without crashing when port is unplugged."""
    import copy
    import socket

    cfg = copy.deepcopy(load_config("config.json"))
    cfg["use_real_hardware"] = True
    cfg["serial"]["link_loss_timeout_ms"] = 300
    cfg["serial"]["reconnect_interval_s"] = 0.2

    # Reserve an unused port so initial startup sees an unplugged port
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    io = SerialPlantIO(cfg, port_override=f"socket://127.0.0.1:{port}")
    engine = DigitalTwinEngine(cfg)
    loop = RealTimeControlLoop(io, engine, cfg)
    server = FakeMCUServer(cfg, host="127.0.0.1", port=port)
    try:
        loop.start()
        time.sleep(0.5)
        latest = loop.get_latest()
        assert latest is not None
        assert latest.fault_status == "LINK LOST"
        assert latest.heater_pwm == int(cfg["serial"]["safe_heater_pwm"])
        assert latest.fan_pwm == int(cfg["serial"]["safe_fan_pwm"])

        # Plug in MCU (start FakeMCUServer) and verify automatic recovery
        server.start()
        deadline = time.perf_counter() + 4.0
        recovered = False
        while time.perf_counter() < deadline:
            cur = loop.get_latest()
            if cur is not None and cur.fault_status != "LINK LOST" and cur.sync_health_pct > 0.0:
                recovered = True
                break
            time.sleep(0.1)
        assert recovered
    finally:
        loop.stop()
        io.close()
        server.stop()


def test_closed_loop_socket_multirate_disconnect_and_reconnect_recovery() -> None:
    """Full closed-loop socket:// test: multi-rate is_fresh, LINK LOST safe PWM, and recovery."""
    cfg = load_config("config.json")
    server = FakeMCUServer(cfg, host="127.0.0.1", port=0)
    server.start()

    plant = SerialPlantIO(cfg, port_override=server.serial_url)
    engine = DigitalTwinEngine(cfg)
    loop = RealTimeControlLoop(plant, engine, cfg)

    try:
        loop.set_setpoint(55.0)
        loop.start()

        # 1. Normal closed-loop operation (collect >= 15 ticks to observe multi-rate is_fresh)
        time.sleep(1.8)
        snap = loop.get_snapshot()
        assert len(snap) >= 12
        fresh_flags = {rec.is_fresh for rec in snap}
        assert 1 in fresh_flags
        assert 0 in fresh_flags

        latest = loop.get_latest()
        assert latest is not None
        assert latest.heater_pwm > 0
        assert plant.get_sync_health().connected is True

        # 2. Simulate link drop: verify LINK LOST, safe PWM (0, 255), loop stays alive
        ticks_before_drop = loop.get_timing_stats().tick_count
        server.simulate_disconnect(duration_s=2.0)

        link_lost_seen = False
        deadline = time.perf_counter() + 2.0
        while time.perf_counter() < deadline:
            rec = loop.get_latest()
            if (
                rec is not None
                and rec.fault_status == "LINK LOST"
                and rec.heater_pwm == int(cfg["serial"]["safe_heater_pwm"])
                and rec.fan_pwm == int(cfg["serial"]["safe_fan_pwm"])
                and rec.sync_health_pct == 0.0
            ):
                link_lost_seen = True
                break
            time.sleep(0.05)

        assert link_lost_seen, "Expected LINK LOST with safe PWM (0, 255) after disconnect"
        assert loop.get_timing_stats().tick_count > ticks_before_drop

        # 3. Wait for disconnect window + reconnect + virtual-mode recovery
        recovered = False
        rec_deadline = time.perf_counter() + 5.5
        while time.perf_counter() < rec_deadline:
            rec = loop.get_latest()
            sync = plant.get_sync_health()
            if (
                sync.connected
                and sync.sync_health_pct > 50.0
                and rec is not None
                and rec.fault_status not in ("LINK LOST", "FAIL-SAFE VIRTUAL MODE")
            ):
                recovered = True
                break
            time.sleep(0.1)

        assert recovered, "Expected SerialPlantIO and DigitalTwinEngine to recover automatically"

        stats = loop.get_timing_stats()
        print(
            f"\n[Socket Closed-Loop] tick_count={stats.tick_count}, "
            f"p99_jitter_ms={stats.p99_jitter_ms:.3f}, "
            f"last_latency_ms={stats.last_latency_ms:.3f}, "
            f"overrun_count={stats.overrun_count}"
        )
        assert stats.overrun_count == 0
        assert stats.p99_jitter_ms < 5.0
    finally:
        loop.stop()
        plant.close()
        server.stop()


def test_graceful_unplugged_startup_then_auto_connect() -> None:
    """Verify SerialPlantIO + RealTimeControlLoop boots without crashing when port is unplugged."""
    import copy
    import socket

    cfg = copy.deepcopy(load_config("config.json"))
    cfg["use_real_hardware"] = True
    cfg["serial"]["link_loss_timeout_ms"] = 300
    cfg["serial"]["reconnect_interval_s"] = 0.2

    # Reserve an unused port so initial startup sees an unplugged port
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    io = SerialPlantIO(cfg, port_override=f"socket://127.0.0.1:{port}")
    engine = DigitalTwinEngine(cfg)
    loop = RealTimeControlLoop(io, engine, cfg)
    server = FakeMCUServer(cfg, host="127.0.0.1", port=port)
    try:
        loop.start()
        time.sleep(0.5)
        latest = loop.get_latest()
        assert latest is not None
        assert latest.fault_status == "LINK LOST"
        assert latest.heater_pwm == int(cfg["serial"]["safe_heater_pwm"])
        assert latest.fan_pwm == int(cfg["serial"]["safe_fan_pwm"])

        # Plug in MCU (start FakeMCUServer) and verify automatic recovery
        server.start()
        deadline = time.perf_counter() + 4.0
        recovered = False
        while time.perf_counter() < deadline:
            cur = loop.get_latest()
            if cur is not None and cur.fault_status != "LINK LOST" and cur.sync_health_pct > 0.0:
                recovered = True
                break
            time.sleep(0.1)
        assert recovered
    finally:
        loop.stop()
        io.close()
        server.stop()


def test_fanless_fake_mcu_single_field_and_unplug_cutoff() -> None:
    """Verify FakeMCUServer ignores fan when fan.enabled=False, accepts <lamps_pwm>\\n, and cuts off on unplug."""
    cfg = load_config("config.json")
    assert cfg["controller"]["fan"]["enabled"] is False
    server = FakeMCUServer(cfg, host="127.0.0.1", port=0)
    server.start()
    sock = socket.create_connection(("127.0.0.1", server.port), timeout=2.0)
    try:
        sock.sendall(b"180\n")
        deadline = time.perf_counter() + 1.0
        while time.perf_counter() < deadline:
            if server.get_last_command().heater_pwm == 180:
                break
            time.sleep(0.02)
        cmd = server.get_last_command()
        assert cmd.heater_pwm == 180
        assert cmd.fan_pwm == 0

        # Thermocouple open/unplug forces safe (0, 0) on fanless hardware
        server.inject_fault("UNPLUG_SENSOR")
        deadline = time.perf_counter() + 1.0
        while time.perf_counter() < deadline:
            if server.get_last_command().heater_pwm == 0:
                break
            time.sleep(0.02)
        safe_cmd = server.get_last_command()
        assert safe_cmd.heater_pwm == 0
        assert safe_cmd.fan_pwm == 0
    finally:
        sock.close()
        server.stop()


def test_serial_batched_packets_not_flagged_late() -> None:
    """Two valid packets arriving across a 2*Ts boundary have per_pkt_dt == Ts and zero late penalty."""
    cfg = load_config("config.json")
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    srv.settimeout(2.0)
    port = int(srv.getsockname()[1])

    plant = SerialPlantIO(cfg, port_override=f"socket://127.0.0.1:{port}")
    conn, _ = srv.accept()
    try:
        conn.sendall(b"25.00,1\n")
        time.sleep(0.05)
        pkt1 = plant.read_sensor()
        assert pkt1.temp_c == pytest.approx(25.00)

        # Wait ~2*Ts (0.20 s) and deliver 2 packets together -> per_pkt_dt ~ 0.10 s
        time.sleep(0.20)
        conn.sendall(b"25.25,0\n25.50,1\n")
        time.sleep(0.02)
        pkt2 = plant.read_sensor()
        sync = plant.get_sync_health()

        assert pkt2.temp_c == pytest.approx(25.50)
        assert sync.late_packets == 0
        assert sync.missed_packets == 0
        assert sync.sync_health_pct >= 90.0
    finally:
        conn.close()
        plant.close()
        srv.close()
