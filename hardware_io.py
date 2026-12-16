"""Real-time serial/socket hardware I/O and deterministic control-loop thread.

Implements:
- `SerialPlantIO`: Cross-platform PySerial (`serial.serial_for_url`) adapter for
  both physical COM/tty ports and `socket://127.0.0.1:<port>` TCP emulation,
  with non-blocking stale-RX flushing, wire validation, link-loss detection,
  and non-blocking background auto-reconnect.
- `RealTimeControlLoop`: Dedicated daemon thread running at `Ts = config["timing"]["ts_s"]`
  using monotonic `time.perf_counter()` absolute-deadline scheduling, Windows
  1 ms multimedia timer resolution (`timeBeginPeriod(1)` / `timeEndPeriod(1)`),
  hybrid sleep + spin-wait tail, thread-safe `TelemetryRecord` snapshot ring
  buffer, and `LINK LOST` safe-PWM fallback.
"""

from __future__ import annotations

import ctypes
import dataclasses
import math
import sys
import threading
import time
from collections import deque
from typing import Any

import numpy as np
import serial

from contracts import (
    ActuatorCommand,
    ControllerMode,
    FaultStatus,
    LoopTimingStats,
    SensorPacket,
    SyncHealthStats,
    TelemetryRecord,
    ChamberPlantProtocol,
    validate_config,
)
from twin_engine import DigitalTwinEngine

_RX_READ_CHUNK_BYTES: int = 4096
_HEALTH_WINDOW_LEN: int = 50
_JITTER_WINDOW_LEN: int = 1000
_LATE_FACTOR: float = 1.25
_MISSED_FACTOR: float = 1.50


class SerialPlantIO:
    """Cross-platform serial/TCP plant adapter implementing `ChamberPlantProtocol`.

    Wire Contract (115200 baud, 8N1, ASCII ``\\n``-terminated):
        - MCU -> PC (every ``Ts``): ``<temp_c>,<is_fresh>\\n``
        - PC -> MCU (every ``Ts``): ``<heater_pwm>,<fan_pwm>\\n``

    On each ``read_sensor()`` tick, all waiting RX bytes are drained
    non-blockingly and only the newest valid packet is retained so serial
    buffering never adds artificial dead time. Link-loss timeouts and socket
    disconnects trigger non-blocking background reconnect attempts on
    ``reconnect_interval_s`` cadence so the 100 ms control deadline is never
    stalled.
    """

    def __init__(
        self,
        config: dict[str, Any],
        port_override: str | None = None,
    ) -> None:
        """Initialize the serial/socket I/O adapter from validated config.

        Args:
            config: Validated configuration dictionary matching `config.json`.
            port_override: Optional serial URL or device path overriding
                `config["serial"]["port"]`.
        """
        cfg = validate_config(config)
        timing_cfg = cfg["timing"]
        serial_cfg = cfg["serial"]
        ctrl_cfg = cfg["controller"]
        faults_cfg = cfg["faults"]

        self._ts_s: float = float(timing_cfg["ts_s"])
        self._port: str = (
            port_override.strip()
            if port_override is not None and port_override.strip()
            else str(serial_cfg["port"])
        )
        self._baudrate: int = int(serial_cfg["baudrate"])
        self._read_timeout_s: float = float(serial_cfg["read_timeout_s"])
        self._link_loss_timeout_ms: float = float(serial_cfg["link_loss_timeout_ms"])
        self._reconnect_interval_s: float = float(serial_cfg["reconnect_interval_s"])
        self._disconnect_sentinel_c: float = float(faults_cfg["disconnect_sentinel_c"])

        self._heater_min: int = int(ctrl_cfg["heater_pwm_min"])
        self._heater_max: int = int(ctrl_cfg["heater_pwm_max"])
        self._fan_enabled: bool = bool(ctrl_cfg["fan"].get("enabled", True))
        self._fan_min: int = int(ctrl_cfg["fan_pwm_min"])
        self._fan_max: int = int(ctrl_cfg["fan_pwm_max"])
        self._is_physical_serial: bool = not self._port.lower().startswith("socket://")
        self._connect_grace_ms: float = (
            max(self._link_loss_timeout_ms, 3500.0)
            if self._is_physical_serial
            else self._link_loss_timeout_ms
        )

        self._lock = threading.Lock()
        self._ser: serial.SerialBase | None = None
        self._closed: bool = False
        self._connected: bool = False
        self._awaiting_reconnect_packet: bool = False
        self._awaiting_first_packet: bool = self._is_physical_serial
        self._reconnecting: bool = False
        self._reconnect_thread: threading.Thread | None = None
        self._last_reconnect_attempt_s: float = 0.0
        self._connect_start_s: float = time.perf_counter()

        self._rx_buffer = bytearray()
        self._last_valid_packet: SensorPacket | None = None
        self._last_valid_rx_s: float | None = None

        self._rx_jitter_ms: float = 0.0
        self._missed_packets: int = 0
        self._late_packets: int = 0
        self._malformed_packets: int = 0
        self._health_window: deque[float] = deque(maxlen=_HEALTH_WINDOW_LEN)

        self._try_open_sync()

    def _open_port(self) -> serial.SerialBase:
        """Open the configured serial port or ``socket://`` URL."""
        return serial.serial_for_url(
            self._port,
            baudrate=self._baudrate,
            timeout=self._read_timeout_s,
            write_timeout=self._read_timeout_s,
        )

    def _try_open_sync(self) -> None:
        """Attempt immediate initial connection without raising on unavailable port."""
        now = time.perf_counter()
        self._last_reconnect_attempt_s = now
        try:
            ser = self._open_port()
        except (serial.SerialException, OSError, ValueError):
            self._ser = None
            self._connected = False
            self._awaiting_reconnect_packet = True
            return

        with self._lock:
            if self._closed:
                try:
                    ser.close()
                except (serial.SerialException, OSError):
                    pass
                return
            self._ser = ser
            self._connected = True
            self._awaiting_reconnect_packet = False
            self._awaiting_first_packet = self._is_physical_serial
            self._connect_start_s = now
            self._last_valid_rx_s = now

    def _schedule_reconnect_unlocked(self, now: float) -> None:
        """Launch a non-blocking background reconnect worker if interval elapsed."""
        if self._closed or self._reconnecting:
            return
        if (now - self._last_reconnect_attempt_s) < self._reconnect_interval_s:
            return
        self._reconnecting = True
        self._last_reconnect_attempt_s = now
        thread = threading.Thread(
            target=self._reconnect_worker,
            name="SerialPlantIOReconnect",
            daemon=True,
        )
        self._reconnect_thread = thread
        thread.start()

    def _reconnect_worker(self) -> None:
        """Background thread that opens the port without blocking the 100 ms loop."""
        new_ser: serial.SerialBase | None = None
        try:
            new_ser = self._open_port()
        except (serial.SerialException, OSError, ValueError):
            new_ser = None

        now = time.perf_counter()
        with self._lock:
            self._reconnecting = False
            if self._closed or new_ser is None:
                if new_ser is not None:
                    try:
                        new_ser.close()
                    except (serial.SerialException, OSError):
                        pass
                return

            if self._ser is not None:
                try:
                    self._ser.close()
                except (serial.SerialException, OSError):
                    pass
            self._ser = new_ser
            self._rx_buffer.clear()
            self._connect_start_s = now
            # Require at least one valid packet after link loss before marking connected,
            # preventing false recovery on half-open or paused sockets.
            self._awaiting_reconnect_packet = True
            self._connected = False

    @staticmethod
    def _safe_close_handle(ser: serial.SerialBase) -> None:
        """Close a serial/socket handle safely (off-thread safe for SocketSerial 0.3 s sleep)."""
        try:
            ser.close()
        except (serial.SerialException, OSError):
            pass

    def _drop_connection_unlocked(self, now: float) -> None:
        """Detach broken serial handle without blocking the 100 ms loop, and reconnect."""
        old_ser = self._ser
        self._ser = None
        self._rx_buffer.clear()
        self._connected = False
        self._awaiting_reconnect_packet = True
        self._last_valid_rx_s = None
        if old_ser is not None:
            # PySerial SocketSerial.close() sleeps 0.3 s internally; close off-thread.
            threading.Thread(
                target=self._safe_close_handle,
                args=(old_ser,),
                name="SerialPlantIOClose",
                daemon=True,
            ).start()
        self._schedule_reconnect_unlocked(now)

    def _drain_rx_bytes_unlocked(self) -> None:
        """Drain all waiting RX bytes non-blockingly into ``self._rx_buffer``."""
        ser = self._ser
        if ser is None or not ser.is_open:
            raise serial.SerialException("Port is not open")

        waiting = ser.in_waiting
        if waiting <= 0:
            return

        prev_timeout = getattr(ser, "timeout", self._read_timeout_s)
        try:
            if prev_timeout != 0.0:
                ser.timeout = 0.0
            while ser.in_waiting > 0:
                chunk = ser.read(max(int(ser.in_waiting), _RX_READ_CHUNK_BYTES))
                if not chunk:
                    break
                self._rx_buffer.extend(chunk)
        finally:
            if prev_timeout != 0.0 and ser.is_open:
                try:
                    ser.timeout = prev_timeout
                except (serial.SerialException, OSError):
                    pass

    @staticmethod
    def _parse_packet_line(text: str) -> tuple[float, int] | None:
        """Parse and validate a single ``<temp_c>,<is_fresh>`` line."""
        parts = text.split(",")
        if len(parts) != 2:
            return None
        try:
            temp_c = float(parts[0].strip())
            fresh_str = parts[1].strip()
            if fresh_str not in ("0", "1"):
                return None
            is_fresh = int(fresh_str)
        except ValueError:
            return None
        if not math.isfinite(temp_c):
            return None
        return temp_c, is_fresh

    def _sentinel_packet(self, now: float) -> SensorPacket:
        """Return a disconnect sentinel packet with ``is_fresh=0``."""
        return SensorPacket(
            temp_c=self._disconnect_sentinel_c,
            is_fresh=0,
            rx_timestamp_s=now,
            raw_line="",
        )

    def read_sensor(self) -> SensorPacket:
        """Drain all waiting RX bytes and return the newest valid ``SensorPacket``.

        Stale lines buffered in the OS/socket RX queue are discarded so only the
        most recent valid packet drives the observer and controller. Invalid or
        non-finite lines increment ``malformed_packets`` without raising. If no
        valid packet arrives within ``link_loss_timeout_ms``, transitions to
        disconnected and emits the configured disconnect sentinel.
        """
        now = time.perf_counter()
        with self._lock:
            if self._closed:
                return self._sentinel_packet(now)

            if self._ser is None:
                self._schedule_reconnect_unlocked(now)
                return self._sentinel_packet(now)

            try:
                self._drain_rx_bytes_unlocked()
            except (serial.SerialException, OSError):
                self._drop_connection_unlocked(now)
                return self._sentinel_packet(now)

            valid_packets: list[tuple[float, int, str]] = []
            malformed_in_batch = 0

            while True:
                newline_idx = self._rx_buffer.find(b"\n")
                if newline_idx < 0:
                    break
                raw_line_bytes = bytes(self._rx_buffer[:newline_idx])
                del self._rx_buffer[: newline_idx + 1]

                text = raw_line_bytes.decode("ascii", errors="replace").strip()
                if not text:
                    continue
                parsed = self._parse_packet_line(text)
                if parsed is None:
                    self._malformed_packets += 1
                    malformed_in_batch += 1
                else:
                    valid_packets.append((parsed[0], parsed[1], text))

            if valid_packets:
                newest_temp, newest_fresh, newest_raw = valid_packets[-1]
                n_valid = len(valid_packets)
                was_awaiting = self._awaiting_reconnect_packet
                self._connected = True
                self._awaiting_reconnect_packet = False
                self._awaiting_first_packet = False

                if self._last_valid_rx_s is not None and not was_awaiting:
                    dt_rx = max(0.0, now - self._last_valid_rx_s)
                    per_pkt_dt = dt_rx / float(n_valid)
                    self._rx_jitter_ms = abs(per_pkt_dt - self._ts_s) * 1000.0

                    if n_valid == 1 and dt_rx > _MISSED_FACTOR * self._ts_s:
                        missed = max(1, round(dt_rx / self._ts_s) - 1)
                        self._missed_packets += missed
                        score = 0.0
                    elif dt_rx > _LATE_FACTOR * self._ts_s:
                        self._late_packets += 1
                        score = 0.7
                    else:
                        score = 1.0
                else:
                    self._rx_jitter_ms = 0.0
                    score = 1.0

                if malformed_in_batch > 0:
                    score = max(0.0, score - 0.3 * float(malformed_in_batch))
                self._health_window.append(score)

                self._last_valid_rx_s = now
                packet = SensorPacket(
                    temp_c=newest_temp,
                    is_fresh=newest_fresh,
                    rx_timestamp_s=now,
                    raw_line=newest_raw,
                )
                self._last_valid_packet = packet
                return packet

            # No new valid packet parsed in this tick.
            if malformed_in_batch > 0:
                self._health_window.append(0.0)

            if self._awaiting_reconnect_packet:
                if (now - self._connect_start_s) * 1000.0 > self._link_loss_timeout_ms:
                    self._drop_connection_unlocked(now)
                return self._sentinel_packet(now)

            timeout_ms = (
                self._connect_grace_ms
                if self._awaiting_first_packet
                else self._link_loss_timeout_ms
            )
            if (
                self._last_valid_rx_s is not None
                and (now - self._last_valid_rx_s) * 1000.0 > timeout_ms
            ):
                self._drop_connection_unlocked(now)
                return self._sentinel_packet(now)

            if self._connected and self._last_valid_packet is not None:
                return SensorPacket(
                    temp_c=self._last_valid_packet.temp_c,
                    is_fresh=0,
                    rx_timestamp_s=now,
                    raw_line="",
                )

            return self._sentinel_packet(now)

    def write_actuators(self, cmd: ActuatorCommand) -> None:
        """Send clamped ``<heater_pwm>,<fan_pwm>\\n`` command to the MCU.

        Serial/socket errors are caught gracefully, marking the link
        disconnected and scheduling background reconnection without raising.
        """
        heater = max(self._heater_min, min(self._heater_max, int(cmd.heater_pwm)))
        fan = (
            max(self._fan_min, min(self._fan_max, int(cmd.fan_pwm)))
            if self._fan_enabled
            else 0
        )
        payload = f"{heater},{fan}\n".encode("ascii")
        now = time.perf_counter()

        with self._lock:
            if self._closed:
                return
            if self._ser is None or not self._ser.is_open:
                self._connected = False
                self._schedule_reconnect_unlocked(now)
                return
            try:
                self._ser.write(payload)
            except (serial.SerialException, OSError):
                self._drop_connection_unlocked(now)

    def get_sync_health(self) -> SyncHealthStats:
        """Return current synchronization health metrics in ``[0.0, 100.0]``."""
        with self._lock:
            if not self._connected:
                sync_pct = 0.0
            elif not self._health_window:
                sync_pct = 100.0
            else:
                base_pct = 100.0 * (sum(self._health_window) / float(len(self._health_window)))
                jitter_penalty = max(0.0, self._rx_jitter_ms - 5.0) * 0.2
                sync_pct = float(max(0.0, min(100.0, base_pct - jitter_penalty)))

            return SyncHealthStats(
                rx_jitter_ms=self._rx_jitter_ms,
                missed_packets=self._missed_packets,
                late_packets=self._late_packets,
                malformed_packets=self._malformed_packets,
                sync_health_pct=sync_pct,
                connected=self._connected,
            )

    def close(self) -> None:
        """Close the serial/socket handle cleanly and stop reconnection."""
        reconnect_thread: threading.Thread | None = None
        with self._lock:
            self._closed = True
            self._connected = False
            if self._ser is not None:
                try:
                    self._ser.close()
                except (serial.SerialException, OSError):
                    pass
                self._ser = None
            reconnect_thread = self._reconnect_thread

        if reconnect_thread is not None and reconnect_thread.is_alive():
            reconnect_thread.join(timeout=0.2)


class RealTimeControlLoop:
    """Dedicated real-time control thread executing at fixed period ``Ts``.

    Schedules each tick on an absolute ``time.perf_counter()`` deadline
    (``next_tick += Ts``). On Windows, enables 1 ms multimedia timer precision
    via ``winmm.timeBeginPeriod(1)`` for the thread lifetime and uses a hybrid
    sleep + spin-wait tail (sleeping until ``remaining <= spin_tail_s`` and
    spin-waiting the final tail) to achieve sub-5 ms p99 wake-up jitter.
    """

    def __init__(
        self,
        plant: ChamberPlantProtocol,
        engine: DigitalTwinEngine,
        config: dict[str, Any],
    ) -> None:
        """Initialize the real-time loop around a plant, engine, and config."""
        cfg = validate_config(config)
        timing_cfg = cfg["timing"]
        ctrl_cfg = cfg["controller"]
        serial_cfg = cfg["serial"]

        self._plant: ChamberPlantProtocol = plant
        self._engine: DigitalTwinEngine = engine
        self._ts_s: float = float(timing_cfg["ts_s"])
        self._spin_tail_s: float = float(timing_cfg["spin_tail_s"])
        self._history_maxlen: int = int(timing_cfg["history_maxlen"])

        self._setpoint_min_c: float = float(ctrl_cfg["setpoint_min_c"])
        self._setpoint_max_c: float = float(ctrl_cfg["setpoint_max_c"])
        self._setpoint_c: float = float(ctrl_cfg["default_setpoint_c"])

        self._safe_heater_pwm: int = int(serial_cfg["safe_heater_pwm"])
        self._safe_fan_pwm: int = int(serial_cfg["safe_fan_pwm"])

        self._engine_lock = threading.Lock()
        self._data_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        self._history: deque[TelemetryRecord] = deque(maxlen=self._history_maxlen)
        self._jitter_window: deque[float] = deque(maxlen=_JITTER_WINDOW_LEN)
        self._timing_stats = LoopTimingStats(
            last_latency_ms=0.0,
            p99_jitter_ms=0.0,
            overrun_count=0,
            tick_count=0,
        )

    def start(self) -> None:
        """Start the background real-time control daemon thread."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_loop,
            name="RealTimeControlLoop",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        """Signal the real-time loop to exit and wait for clean shutdown."""
        self._stop_event.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=max(2.0, 5.0 * self._ts_s))
        self._thread = None

    def set_setpoint(self, sp: float) -> None:
        """Update target chamber setpoint (°C), clamped to configured limits."""
        clamped = max(self._setpoint_min_c, min(self._setpoint_max_c, float(sp)))
        with self._engine_lock:
            self._setpoint_c = clamped

    def set_controller_mode(self, mode: ControllerMode) -> None:
        """Switch active control law bumplessly on the engine."""
        with self._engine_lock:
            self._engine.set_controller_mode(mode)

    def set_pid_gains(self, kp: float, ki: float, kd: float) -> None:
        """Update PID controller gains thread-safely."""
        with self._engine_lock:
            self._engine.set_pid_gains(kp, ki, kd)

    def set_observer_speed(self, speed_multiplier: float) -> None:
        """Rescale Luenberger observer poles thread-safely."""
        with self._engine_lock:
            self._engine.set_observer_speed(speed_multiplier)

    def get_model_diagnostics(self) -> dict[str, Any]:
        """Return a thread-safe snapshot of the Digital Twin model diagnostics."""
        with self._engine_lock:
            return self._engine.get_diagnostics()

    def get_snapshot(self, max_points: int | None = None) -> list[TelemetryRecord]:
        """Return a thread-safe list copy of recent `TelemetryRecord` snapshots."""
        with self._data_lock:
            if max_points is not None:
                if max_points <= 0:
                    return []
                if len(self._history) > max_points:
                    start_idx = len(self._history) - max_points
                    return [self._history[i] for i in range(start_idx, len(self._history))]
            return list(self._history)

    def get_latest(self) -> TelemetryRecord | None:
        """Return the most recent `TelemetryRecord`, or ``None`` before first tick."""
        with self._data_lock:
            return self._history[-1] if self._history else None

    def get_timing_stats(self) -> LoopTimingStats:
        """Return current deterministic thread timing statistics."""
        with self._data_lock:
            return self._timing_stats

    def _wait_until_deadline(self, target_s: float) -> None:
        """Sleep until ``target_s - spin_tail_s`` then spin-wait on ``perf_counter()``."""
        while not self._stop_event.is_set():
            remaining = target_s - time.perf_counter()
            if remaining <= 0.0:
                return
            if remaining > self._spin_tail_s:
                time.sleep(max(0.0, remaining - self._spin_tail_s))
            else:
                while time.perf_counter() < target_s and not self._stop_event.is_set():
                    pass
                return

    def _run_loop(self) -> None:
        """Execute absolute-deadline 100 ms ticks with Windows 1 ms timer guard."""
        winmm_active = False
        winmm: Any = None
        if sys.platform == "win32":
            try:
                winmm = ctypes.windll.winmm
                winmm_active = winmm.timeBeginPeriod(1) == 0
            except Exception:
                winmm_active = False

        try:
            next_tick = time.perf_counter()
            overrun_count = 0
            tick_count = 0

            while not self._stop_event.is_set():
                tick_start = time.perf_counter()
                wake_err_s = tick_start - next_tick
                wake_err_ms = abs(wake_err_s) * 1000.0
                self._jitter_window.append(wake_err_ms)

                packet = self._plant.read_sensor()
                sync = self._plant.get_sync_health()
                t_h_true_c: float | None = None
                if hasattr(self._plant, "get_true_state"):
                    try:
                        true_state = self._plant.get_true_state()
                        t_h_true_c = float(true_state[0])
                    except Exception:
                        t_h_true_c = None

                with self._engine_lock:
                    sp = self._setpoint_c
                    cmd, telemetry = self._engine.step(
                        packet,
                        sp,
                        dt_s=self._ts_s,
                        link_connected=sync.connected,
                    )

                fault_status: FaultStatus = telemetry.fault_status

                self._plant.write_actuators(cmd)

                tick_end = time.perf_counter()
                latency_ms = (tick_end - tick_start) * 1000.0
                if (tick_end - next_tick) > self._ts_s or wake_err_s > self._ts_s:
                    overrun_count += 1

                tick_count += 1
                p99_jitter_ms = float(np.percentile(self._jitter_window, 99))

                enriched = dataclasses.replace(
                    telemetry,
                    heater_pwm=cmd.heater_pwm,
                    fan_pwm=cmd.fan_pwm,
                    fault_status=fault_status,
                    loop_latency_ms=latency_ms,
                    p99_jitter_ms=p99_jitter_ms,
                    overrun_count=overrun_count,
                    sync_health_pct=sync.sync_health_pct,
                    rx_jitter_ms=sync.rx_jitter_ms,
                    missed_packets=sync.missed_packets,
                    late_packets=sync.late_packets,
                    malformed_packets=sync.malformed_packets,
                    t_h_true_c=t_h_true_c,
                )

                stats = LoopTimingStats(
                    last_latency_ms=latency_ms,
                    p99_jitter_ms=p99_jitter_ms,
                    overrun_count=overrun_count,
                    tick_count=tick_count,
                )
                with self._data_lock:
                    self._history.append(enriched)
                    self._timing_stats = stats

                next_tick += self._ts_s
                if tick_end - next_tick > self._ts_s:
                    # Resync deadline after major stall to avoid burst catch-up ticks
                    next_tick = tick_end + self._ts_s

                self._wait_until_deadline(next_tick)
        finally:
            if winmm_active and winmm is not None:
                try:
                    winmm.timeEndPeriod(1)
                except Exception:
                    pass
