"""Cross-platform TCP serial MCU emulator for closed-loop Digital Twin testing.

Emulates an Arduino Uno microcontroller running the MAX6675 Type-K thermocouple
and lamp-only MOSFET firmware over a localhost TCP socket compatible with
``serial.serial_for_url("socket://...")`` on both Windows and Linux (zero POSIX
``pty`` dependency).

Features:
- Physics backed by `MockThermalChamber` stepped at exact ``Ts`` cadence.
- Enforces the strict wire contract:
  * MCU -> PC (every ``Ts``): ``<temp_c>,<is_fresh>\\n``
  * PC -> MCU (async RX): ``<heater_pwm>,<fan_pwm>\\n``
- Local MCU command watchdog (``> mcu_watchdog_timeout_ms`` -> ``heater=0, fan=safe_fan_pwm``).
- Local hardware safety cutoff (``T >= t_max_c`` or sensor disconnect -> ``heater=0, fan=255``).
- Ephemeral port binding via ``port=0`` (exposing actual bound port via ``self.port``).
- Fault and disconnect simulation methods for automated integration testing.
"""

from __future__ import annotations

import argparse
import ctypes
import select
import socket
import sys
import threading
import time
from typing import Any

from contracts import ActuatorCommand, MockFaultType, load_config, validate_config
from mock_plant import MockThermalChamber

_RX_CHUNK_BYTES: int = 4096
_SELECT_SLICE_S: float = 0.01


class FakeMCUServer:
    """TCP socket server emulating the thermal chamber MCU firmware."""

    def __init__(
        self,
        config: dict[str, Any],
        host: str = "127.0.0.1",
        port: int = 5555,
    ) -> None:
        """Initialize the fake MCU TCP server from validated configuration.

        Args:
            config: Validated configuration dictionary matching `config.json`.
            host: Bind host address (default ``127.0.0.1``).
            port: TCP port to bind; ``0`` selects an ephemeral OS-assigned port.
        """
        cfg = validate_config(config)
        timing_cfg = cfg["timing"]
        serial_cfg = cfg["serial"]
        ctrl_cfg = cfg["controller"]
        faults_cfg = cfg["faults"]

        self._config: dict[str, Any] = cfg
        self._host: str = host
        self._requested_port: int = int(port)
        self._bound_port: int = int(port)

        self._ts_s: float = float(timing_cfg["ts_s"])
        self._spin_tail_s: float = float(timing_cfg["spin_tail_s"])
        self._watchdog_timeout_ms: float = float(serial_cfg["mcu_watchdog_timeout_ms"])
        self._safe_heater_pwm: int = int(serial_cfg["safe_heater_pwm"])
        self._safe_fan_pwm: int = int(serial_cfg["safe_fan_pwm"])
        self._heater_min: int = int(ctrl_cfg["heater_pwm_min"])
        self._heater_max: int = int(ctrl_cfg["heater_pwm_max"])
        self._fan_enabled: bool = bool(ctrl_cfg["fan"].get("enabled", True))
        self._fan_min: int = int(ctrl_cfg["fan_pwm_min"])
        self._fan_max: int = int(ctrl_cfg["fan_pwm_max"])
        self._t_max_c: float = float(faults_cfg["t_max_c"])
        self._disconnect_sentinel_c: float = float(faults_cfg["disconnect_sentinel_c"])

        self._plant = MockThermalChamber(cfg)
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._force_drop_event = threading.Event()

        self._server_sock: socket.socket | None = None
        self._client_sock: socket.socket | None = None
        self._rx_buffer = bytearray()
        self._thread: threading.Thread | None = None

        self._pc_cmd = ActuatorCommand(heater_pwm=0, fan_pwm=0)
        self._effective_cmd = ActuatorCommand(heater_pwm=0, fan_pwm=0)
        self._last_cmd_rx_s: float = time.perf_counter()
        self._accept_paused_until_s: float = 0.0

    @property
    def port(self) -> int:
        """Return the bound TCP port (resolves ephemeral ``port=0`` after ``start()``)."""
        return self._bound_port

    @property
    def serial_url(self) -> str:
        """Return the PySerial ``socket://`` URL for this server."""
        return f"socket://{self._host}:{self._bound_port}"

    def start(self) -> None:
        """Bind the listening socket and start the 100 ms MCU loop thread."""
        if self._thread is not None and self._thread.is_alive():
            return

        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        if self._requested_port != 0:
            srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((self._host, self._requested_port))
        self._bound_port = int(srv.getsockname()[1])
        srv.listen(4)
        srv.setblocking(False)

        self._server_sock = srv
        self._stop_event.clear()
        self._force_drop_event.clear()
        self._last_cmd_rx_s = time.perf_counter()

        self._thread = threading.Thread(
            target=self._run_server,
            name=f"FakeMCUServer-{self._bound_port}",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        """Stop the MCU thread and close all active sockets."""
        self._stop_event.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=max(2.0, 5.0 * self._ts_s))
        self._thread = None

        self._close_client_sock()
        if self._server_sock is not None:
            try:
                self._server_sock.close()
            except OSError:
                pass
            self._server_sock = None
        self._plant.close()

    def inject_fault(self, fault: MockFaultType, magnitude: float | None = None) -> None:
        """Inject a thermal or sensor fault into the emulated plant."""
        with self._lock:
            self._plant.inject_fault(fault, magnitude=magnitude)

    def clear_faults(self) -> None:
        """Clear all active thermal disturbances and sensor faults."""
        with self._lock:
            self._plant.clear_faults()

    def simulate_disconnect(self, duration_s: float) -> None:
        """Drop any active client and reject connections for ``duration_s`` seconds."""
        if duration_s < 0.0:
            raise ValueError(f"duration_s must be >= 0, got {duration_s}")
        with self._lock:
            self._accept_paused_until_s = time.perf_counter() + float(duration_s)
        self._force_drop_event.set()

    def get_last_command(self) -> ActuatorCommand:
        """Return the currently enforced actuator command (after watchdog/cutoff)."""
        with self._lock:
            return self._effective_cmd

    def _close_client_sock(self) -> None:
        """Close the active client TCP socket if open."""
        if self._client_sock is not None:
            try:
                self._client_sock.close()
            except OSError:
                pass
            self._client_sock = None
        self._rx_buffer.clear()

    def _parse_rx_lines(self, now: float) -> None:
        """Parse all complete ``<heater_pwm>,<fan_pwm>\\n`` or ``<heater_pwm>\\n`` commands."""
        while True:
            idx = self._rx_buffer.find(b"\n")
            if idx < 0:
                break
            raw = bytes(self._rx_buffer[:idx])
            del self._rx_buffer[: idx + 1]
            text = raw.decode("ascii", errors="replace").strip()
            if not text:
                continue
            parts = text.split(",")
            if len(parts) == 1:
                try:
                    h_raw = int(parts[0].strip())
                except ValueError:
                    continue
                f_raw = 0
            elif len(parts) == 2:
                try:
                    h_raw = int(parts[0].strip())
                    f_raw = int(parts[1].strip())
                except ValueError:
                    continue
            else:
                continue
            h_clamped = max(self._heater_min, min(self._heater_max, h_raw))
            f_clamped = (
                max(self._fan_min, min(self._fan_max, f_raw)) if self._fan_enabled else 0
            )
            with self._lock:
                self._pc_cmd = ActuatorCommand(heater_pwm=h_clamped, fan_pwm=f_clamped)
                self._last_cmd_rx_s = now

    def _poll_sockets(self, timeout_s: float) -> None:
        """Service incoming connections and client RX commands without blocking past timeout."""
        if self._force_drop_event.is_set():
            self._force_drop_event.clear()
            self._close_client_sock()

        read_socks: list[socket.socket] = []
        if self._server_sock is not None:
            read_socks.append(self._server_sock)
        if self._client_sock is not None:
            read_socks.append(self._client_sock)

        if not read_socks:
            if timeout_s > 0.0:
                time.sleep(timeout_s)
            return

        try:
            readable, _, _ = select.select(read_socks, [], [], max(0.0, timeout_s))
        except (OSError, ValueError):
            self._close_client_sock()
            return

        now = time.perf_counter()

        if self._server_sock is not None and self._server_sock in readable:
            try:
                conn, _ = self._server_sock.accept()
            except OSError:
                conn = None

            if conn is not None:
                with self._lock:
                    paused = now < self._accept_paused_until_s
                if paused:
                    try:
                        conn.close()
                    except OSError:
                        pass
                else:
                    self._close_client_sock()
                    conn.setblocking(False)
                    try:
                        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    except OSError:
                        pass
                    self._client_sock = conn
                    with self._lock:
                        self._last_cmd_rx_s = now
                        pkt = self._plant.read_sensor()
                    try:
                        conn.sendall(f"{pkt.temp_c:.2f},{pkt.is_fresh}\n".encode("ascii"))
                    except OSError:
                        self._close_client_sock()

        if self._client_sock is not None and self._client_sock in readable:
            try:
                data = self._client_sock.recv(_RX_CHUNK_BYTES)
                if not data:
                    self._close_client_sock()
                else:
                    self._rx_buffer.extend(data)
                    self._parse_rx_lines(now)
            except BlockingIOError:
                pass
            except OSError:
                self._close_client_sock()

    def _step_and_broadcast(self, now: float) -> None:
        """Enforce watchdog and safety cutoff, step physics, and send sensor line."""
        with self._lock:
            cmd = self._pc_cmd
            watchdog_expired = (now - self._last_cmd_rx_s) * 1000.0 > self._watchdog_timeout_ms
            if watchdog_expired:
                cmd = ActuatorCommand(
                    heater_pwm=self._safe_heater_pwm,
                    fan_pwm=self._safe_fan_pwm if self._fan_enabled else 0,
                )

            _, t_a_true, _ = self._plant.get_true_state()
            last_pkt = self._plant.read_sensor()
            if (
                t_a_true >= self._t_max_c
                or last_pkt.temp_c >= self._t_max_c
                or last_pkt.temp_c <= self._disconnect_sentinel_c
            ):
                cmd = ActuatorCommand(
                    heater_pwm=self._heater_min,
                    fan_pwm=self._fan_max if self._fan_enabled else 0,
                )

            self._effective_cmd = cmd
            packet = self._plant.step(cmd, dt_s=self._ts_s)
            paused = now < self._accept_paused_until_s

        if self._client_sock is not None and not paused:
            wire = f"{packet.temp_c:.2f},{packet.is_fresh}\n".encode("ascii")
            try:
                self._client_sock.sendall(wire)
            except OSError:
                self._close_client_sock()

    def _run_server(self) -> None:
        """Main 100 ms absolute-deadline MCU loop."""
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
            while not self._stop_event.is_set():
                now = time.perf_counter()
                remaining = next_tick - now
                if remaining > self._spin_tail_s:
                    self._poll_sockets(min(remaining - self._spin_tail_s, _SELECT_SLICE_S))
                    continue
                if remaining > 0.0:
                    while time.perf_counter() < next_tick and not self._stop_event.is_set():
                        pass

                tick_now = time.perf_counter()
                self._poll_sockets(0.0)
                self._step_and_broadcast(tick_now)

                next_tick += self._ts_s
                if tick_now - next_tick > self._ts_s:
                    next_tick = tick_now + self._ts_s
        finally:
            if winmm_active and winmm is not None:
                try:
                    winmm.timeEndPeriod(1)
                except Exception:
                    pass


def main() -> None:
    """CLI entry point: ``python fake_mcu.py --port 5555``."""
    parser = argparse.ArgumentParser(description="Thermal Chamber Fake MCU TCP Server")
    parser.add_argument("--config", default="config.json", help="Path to config.json")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host address")
    parser.add_argument("--port", type=int, default=5555, help="TCP port to listen on")
    args = parser.parse_args()

    cfg = load_config(args.config)
    server = FakeMCUServer(cfg, host=args.host, port=args.port)
    server.start()
    print(f"FakeMCUServer listening on {server.serial_url} (Ctrl+C to stop)", flush=True)
    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()


if __name__ == "__main__":
    main()
