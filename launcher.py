"""Plug-and-play auto-launcher for the Thermal Chamber Digital Twin.

Performs smart USB-serial port scanning and handshake verification against the
strict Serial Contract (`<temp_c>,<is_fresh>\\n`), checks hardware calibration
status before safely offering `sys_id.py` calibration, and launches `app.py`
in either Real Hardware Mode or Mock Plant Mode without mutating `config.json`.
"""

from __future__ import annotations

import argparse
import math
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import serial
import serial.tools.list_ports

import app as dashboard_app
import sys_id
from contracts import load_config

_USB_UART_KEYWORDS: tuple[str, ...] = (
    "arduino",
    "ch340",
    "cp210",
    "ftdi",
    "esp32",
    "usb serial",
    "usb-serial",
    "uart",
    "silicon labs",
    "wch",
)
_SKIP_PORT_KEYWORDS: tuple[str, ...] = (
    "bluetooth",
    "bt",
    "modem",
    "virtual",
    "incoming",
)
_DEFAULT_PROBE_TIMEOUT_S: float = 3.5
_DEFAULT_MIN_VALID_LINES: int = 2


def parse_serial_contract_line(line: str) -> tuple[float, int] | None:
    """Validate one ASCII line against the MCU->PC Serial Contract.

    Expected format: ``<temp_c>,<is_fresh>\\n`` where ``temp_c`` is a finite float
    and ``is_fresh`` is strictly ``0`` or ``1``.
    """
    stripped = line.strip()
    if not stripped or "," not in stripped:
        return None
    parts = stripped.split(",")
    if len(parts) != 2:
        return None
    try:
        temp_c = float(parts[0].strip())
    except ValueError:
        return None
    if not math.isfinite(temp_c):
        return None
    fresh_str = parts[1].strip()
    if fresh_str not in ("0", "1"):
        return None
    return (temp_c, int(fresh_str))


def rank_candidate_ports(ports: Sequence[Any]) -> list[str]:
    """Filter out virtual/Bluetooth COM ports and prioritize USB-UART adapters."""
    priority: list[str] = []
    secondary: list[str] = []

    for info in ports:
        device = str(getattr(info, "device", "") or "").strip()
        if not device:
            continue
        desc = " ".join(
            [
                str(getattr(info, "description", "") or ""),
                str(getattr(info, "manufacturer", "") or ""),
                str(getattr(info, "hwid", "") or ""),
            ]
        ).lower()

        is_usb_uart = any(kw in desc for kw in _USB_UART_KEYWORDS)
        is_skipped = (not is_usb_uart) and any(kw in desc for kw in _SKIP_PORT_KEYWORDS)
        if is_skipped:
            continue

        if is_usb_uart:
            priority.append(device)
        else:
            secondary.append(device)

    return priority + secondary


def probe_port(
    port_name: str,
    baudrate: int,
    timeout_s: float = _DEFAULT_PROBE_TIMEOUT_S,
    min_valid_lines: int = _DEFAULT_MIN_VALID_LINES,
) -> bool:
    """Probe a serial/socket port for valid `<temp_c>,<is_fresh>\\n` MCU frames.

    Always closes the serial handle cleanly before returning so downstream
    `SerialPlantIO` or `sys_id.py` acquires the port without conflict.
    """
    handle: Any = None
    try:
        handle = serial.serial_for_url(
            port_name,
            baudrate=baudrate,
            timeout=0.1,
            write_timeout=0.1,
        )
        deadline = time.perf_counter() + timeout_s
        valid_count = 0
        while time.perf_counter() < deadline:
            raw = handle.readline()
            if not raw:
                continue
            try:
                text = raw.decode("ascii", errors="strict")
            except UnicodeDecodeError:
                continue
            if parse_serial_contract_line(text) is not None:
                valid_count += 1
                if valid_count >= min_valid_lines:
                    return True
        return False
    except (serial.SerialException, OSError, ValueError):
        return False
    finally:
        if handle is not None:
            try:
                handle.close()
            except Exception:
                pass


def detect_chamber_port(
    config: dict[str, Any],
    extra_ports: Sequence[str] | None = None,
    probe_timeout_s: float = _DEFAULT_PROBE_TIMEOUT_S,
) -> str | None:
    """Scan serial ports and return the first port speaking the Thermal Chamber contract."""
    baudrate = int(config["serial"]["baudrate"])
    listed = list(serial.tools.list_ports.comports())
    candidates = rank_candidate_ports(listed)
    if extra_ports:
        for p in extra_ports:
            if p and p not in candidates:
                candidates.append(p)

    for port_name in candidates:
        print(f"[Launcher] Probing {port_name} @ {baudrate} baud...")
        if probe_port(port_name, baudrate=baudrate, timeout_s=probe_timeout_s):
            print(f"[Launcher] Thermal Chamber MCU handshake verified on {port_name}.")
            return port_name
    return None


def prompt_calibration_if_needed(
    config: dict[str, Any],
    detected_port: str,
    config_path: str | Path,
    input_fn: Callable[[str], str] = input,
) -> bool:
    """Prompt safely before running hardware SysID if `hardware_calibrated` is False.

    Returns:
        True if hardware SysID calibration was executed, False otherwise.
    """
    if bool(config["sys_id"].get("hardware_calibrated", False)):
        cal_port = config["sys_id"].get("calibrated_port") or detected_port
        print(f"[Launcher] Hardware already calibrated (port={cal_port}). Launching Dashboard...")
        return False

    print("\n" + "=" * 68)
    print("  NOTICE: Real Thermal Chamber hardware detected, but")
    print("  'sys_id.hardware_calibrated' is FALSE in config.json.")
    print("  Current model constants and exports/ belong to Mock defaults.")
    print("  Calibration takes ~4.5 min and ENERGIZES THE LAMPS (~60-70% PWM).")
    print("=" * 68)
    try:
        reply = input_fn(
            f"Run `python sys_id.py --port {detected_port}` calibration now? [y/N]: "
        ).strip().lower()
    except EOFError:
        reply = ""

    if reply in ("y", "yes"):
        print(f"[Launcher] Running hardware System Identification on {detected_port}...")
        try:
            sys_id.run_sys_id(
                "serial",
                str(config_path),
                port=detected_port,
                write_config=True,
            )
        except RuntimeError as exc:
            print(f"[Launcher] ERROR: Calibration aborted: {exc}")
            print("[Launcher] Launching Dashboard with existing uncalibrated config parameters.")
            return False
        print("[Launcher] Hardware calibration complete and saved to config.json.")
        return True

    print("[Launcher] Skipping calibration; launching Dashboard with existing config parameters.")
    return False


def _parse_socket_host_port(port_url: str) -> tuple[str, int]:
    """Extract `(host, port)` from a `socket://host:port` URL."""
    if port_url.startswith("socket://"):
        parsed = urlparse(port_url)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or 5555
        return host, port
    return "127.0.0.1", 5555


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plug-and-Play Auto-Launcher for Thermal Chamber Digital Twin"
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--auto",
        action="store_true",
        help="Auto-detect MCU via serial handshake, else fall back to Mock Mode (default)",
    )
    mode_group.add_argument("--mock", action="store_true", help="Force Mock Plant Mode")
    mode_group.add_argument("--real", action="store_true", help="Force Real Hardware Mode")
    mode_group.add_argument(
        "--calibrate",
        action="store_true",
        help="Detect MCU (or use --port), confirm & run hardware SysID, then launch Dashboard",
    )
    mode_group.add_argument(
        "--fake-mcu",
        action="store_true",
        help="Start fake_mcu.py TCP emulator and launch Dashboard connected over socket://",
    )
    parser.add_argument("--config", type=str, default="config.json", help="Path to config.json")
    parser.add_argument("--port", type=str, default=None, help="Explicit serial/socket port override")
    parser.add_argument(
        "--open-browser",
        action="store_true",
        help="Open default browser automatically once Dashboard responds",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Resolve hardware/mock mode, check calibration safely, and launch Dashboard."""
    args = _parse_args(argv)
    cfg_path = Path(args.config)
    cfg = load_config(cfg_path)

    print("\n============================================================")
    print("  THERMAL CHAMBER DIGITAL TWIN (TRACK B) — AUTO LAUNCHER")
    print("============================================================")

    if args.mock:
        print("[Launcher] Mode: MOCK PLANT (forced via --mock)")
        dashboard_app.main(
            config_path=cfg_path,
            mode_override="mock",
            open_browser=args.open_browser,
        )
        return 0

    if args.fake_mcu:
        from fake_mcu import FakeMCUServer

        host, tcp_port = _parse_socket_host_port(args.port or str(cfg["serial"]["port"]))
        server = FakeMCUServer(cfg, host=host, port=tcp_port)
        server.start()
        print(f"[Launcher] Started FakeMCUServer on {server.serial_url}")
        try:
            dashboard_app.main(
                config_path=cfg_path,
                mode_override="real",
                port_override=server.serial_url,
                open_browser=args.open_browser,
            )
        finally:
            server.stop()
        return 0

    if args.calibrate:
        target_port = args.port or detect_chamber_port(cfg)
        if not target_port:
            print("[Launcher] ERROR: No Thermal Chamber MCU detected for --calibrate.")
            return 1
        prompt_calibration_if_needed(cfg, target_port, cfg_path)
        dashboard_app.main(
            config_path=cfg_path,
            mode_override="real",
            port_override=target_port,
            open_browser=args.open_browser,
        )
        return 0

    if args.real:
        target_port = args.port or str(cfg["serial"]["port"])
        print(f"[Launcher] Mode: REAL HARDWARE (forced on {target_port})")
        prompt_calibration_if_needed(cfg, target_port, cfg_path)
        dashboard_app.main(
            config_path=cfg_path,
            mode_override="real",
            port_override=target_port,
            open_browser=args.open_browser,
        )
        return 0

    # Default --auto mode
    extra = [args.port] if args.port else None
    detected_port = detect_chamber_port(cfg, extra_ports=extra)
    if detected_port is not None:
        print(f"[Launcher] Mode: REAL HARDWARE ({detected_port})")
        prompt_calibration_if_needed(cfg, detected_port, cfg_path)
        dashboard_app.main(
            config_path=cfg_path,
            mode_override="real",
            port_override=detected_port,
            open_browser=args.open_browser,
        )
    else:
        print("[Launcher] No physical MCU detected -> Falling back to MOCK PLANT MODE.")
        dashboard_app.main(
            config_path=cfg_path,
            mode_override="mock",
            open_browser=args.open_browser,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
