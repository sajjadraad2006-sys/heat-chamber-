"""Unit and integration tests for plug-and-play launcher.py and calibration flags."""

from __future__ import annotations

import copy
import itertools
import json
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from contracts import load_config
from fake_mcu import FakeMCUServer
from hardware_io import SerialPlantIO
import launcher
import sys_id


def test_parse_serial_contract_line() -> None:
    """Validate strict <temp_c>,<is_fresh> parsing and rejection of malformed frames."""
    assert launcher.parse_serial_contract_line("36.45,1\n") == (36.45, 1)
    assert launcher.parse_serial_contract_line("-999.0,0\r\n") == (-999.0, 0)
    assert launcher.parse_serial_contract_line(" 25.00 , 0 ") == (25.0, 0)

    assert launcher.parse_serial_contract_line("") is None
    assert launcher.parse_serial_contract_line("garbage") is None
    assert launcher.parse_serial_contract_line("36.45,2\n") is None
    assert launcher.parse_serial_contract_line("nan,1\n") is None
    assert launcher.parse_serial_contract_line("inf,0\n") is None
    assert launcher.parse_serial_contract_line("36.45,1,extra\n") is None


def test_rank_candidate_ports_filters_bluetooth_and_prioritizes_usb_uart() -> None:
    """USB-UART adapters rank first and Bluetooth/virtual modem ports are excluded."""
    ports = [
        SimpleNamespace(device="COM3", description="Standard Serial over Bluetooth link", manufacturer="Microsoft", hwid="BTHENUM"),
        SimpleNamespace(device="COM4", description="Communications Port", manufacturer="Generic", hwid="ACPI"),
        SimpleNamespace(device="COM7", description="USB-SERIAL CH340 (COM7)", manufacturer="wch.cn", hwid="USB\\VID_1A86"),
        SimpleNamespace(device="COM9", description="Silicon Labs CP210x USB to UART Bridge", manufacturer="Silicon Labs", hwid="USB\\VID_10C4"),
        SimpleNamespace(device="COM11", description="Virtual Modem Device", manufacturer="Unknown", hwid="ROOT"),
    ]
    ranked = launcher.rank_candidate_ports(ports)
    assert ranked == ["COM7", "COM9", "COM4"]


def test_probe_port_mocked_accepts_valid_and_closes_cleanly() -> None:
    """Mocked serial streams: valid contract returns True; garbage/silent returns False; always closes."""
    valid_handle = MagicMock()
    valid_handle.readline.side_effect = [b"booting...\n", b"25.25,1\n", b"25.25,0\n"]

    with patch("launcher.serial.serial_for_url", return_value=valid_handle):
        assert launcher.probe_port("COM7", 115200, timeout_s=0.5) is True
    valid_handle.close.assert_called_once()

    garbage_handle = MagicMock()
    garbage_handle.readline.side_effect = itertools.chain(
        [b"AT+OK\n", b"12.3,9\n"],
        itertools.repeat(b""),
    )
    with patch("launcher.serial.serial_for_url", return_value=garbage_handle):
        assert launcher.probe_port("COM8", 115200, timeout_s=0.15) is False
    garbage_handle.close.assert_called_once()


def test_detect_chamber_port_end_to_end_with_fake_mcu_and_port_release() -> None:
    """Real socket:// handshake via FakeMCUServer succeeds and releases port for SerialPlantIO."""
    cfg = copy.deepcopy(load_config("config.json"))
    server = FakeMCUServer(cfg, host="127.0.0.1", port=0)
    server.start()
    try:
        with patch("launcher.serial.tools.list_ports.comports", return_value=[]):
            detected = launcher.detect_chamber_port(
                cfg,
                extra_ports=[server.serial_url],
                probe_timeout_s=1.5,
            )
        assert detected == server.serial_url

        # Immediately acquire via SerialPlantIO to verify zero port-lock conflict
        io = SerialPlantIO(cfg, port_override=detected)
        try:
            deadline = time.perf_counter() + 1.0
            pkt = io.read_sensor()
            while pkt.temp_c <= cfg["faults"]["disconnect_sentinel_c"] and time.perf_counter() < deadline:
                time.sleep(0.05)
                pkt = io.read_sensor()
            assert pkt.temp_c > cfg["faults"]["disconnect_sentinel_c"]
            assert io.get_sync_health().connected is True
        finally:
            io.close()
    finally:
        server.stop()


def test_launcher_auto_fallback_to_mock_and_real_selection() -> None:
    """Auto mode falls back to mock when no MCU found, and selects real when MCU detected."""
    with patch("launcher.detect_chamber_port", return_value=None), patch(
        "launcher.dashboard_app.main"
    ) as mock_app_main:
        rc = launcher.main(["--auto"])
    assert rc == 0
    mock_app_main.assert_called_once()
    assert mock_app_main.call_args.kwargs["mode_override"] == "mock"

    with patch("launcher.detect_chamber_port", return_value="COM7"), patch(
        "launcher.prompt_calibration_if_needed", return_value=False
    ) as mock_cal, patch("launcher.dashboard_app.main") as mock_app_main:
        rc = launcher.main(["--auto", "--open-browser"])
    assert rc == 0
    mock_cal.assert_called_once()
    assert mock_app_main.call_args.kwargs["mode_override"] == "real"
    assert mock_app_main.call_args.kwargs["port_override"] == "COM7"
    assert mock_app_main.call_args.kwargs["open_browser"] is True


def test_prompt_calibration_if_needed_logic(tmp_path: Path) -> None:
    """Prompt triggers SysID only when hardware_calibrated is False and user confirms 'y'."""
    cfg = copy.deepcopy(load_config("config.json"))
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

    # Case 1: uncalibrated + user declines ('n')
    with patch("launcher.sys_id.run_sys_id") as mock_sys_id:
        ran = launcher.prompt_calibration_if_needed(cfg, "COM7", cfg_path, input_fn=lambda _: "n")
    assert ran is False
    mock_sys_id.assert_not_called()

    # Case 2: uncalibrated + user confirms ('y')
    with patch("launcher.sys_id.run_sys_id") as mock_sys_id:
        ran = launcher.prompt_calibration_if_needed(cfg, "COM7", cfg_path, input_fn=lambda _: "y")
    assert ran is True
    mock_sys_id.assert_called_once_with("serial", str(cfg_path), port="COM7", write_config=True)

    # Case 3: already calibrated -> never prompts or runs SysID
    cfg["sys_id"]["hardware_calibrated"] = True
    cfg["sys_id"]["calibrated_port"] = "COM7"
    prompt_mock = MagicMock()
    with patch("launcher.sys_id.run_sys_id") as mock_sys_id:
        ran = launcher.prompt_calibration_if_needed(cfg, "COM7", cfg_path, input_fn=prompt_mock)
    assert ran is False
    prompt_mock.assert_not_called()
    mock_sys_id.assert_not_called()


def test_sys_id_hardware_calibrated_flag_mock_vs_serial(tmp_path: Path) -> None:
    """Mock SysID leaves hardware_calibrated False; Serial SysID sets it True."""
    cfg = copy.deepcopy(load_config("config.json"))
    cfg["sys_id"]["heat_duration_s"] = 3.0
    cfg["sys_id"]["cool_duration_s"] = 2.0
    cfg["sys_id"]["validation_duration_s"] = 2.0
    cfg["dashboard"]["export_dir"] = str(tmp_path / "exports")

    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

    sys_id.run_sys_id("mock", str(cfg_path), csv_path=str(tmp_path / "mock.csv"), write_config=True)
    after_mock = load_config(cfg_path)
    assert after_mock["sys_id"]["hardware_calibrated"] is False

    server = FakeMCUServer(cfg, host="127.0.0.1", port=0)
    server.start()
    try:
        sys_id.run_sys_id(
            "serial",
            str(cfg_path),
            port=server.serial_url,
            csv_path=str(tmp_path / "serial.csv"),
            write_config=True,
        )
    finally:
        server.stop()

    after_serial = load_config(cfg_path)
    assert after_serial["sys_id"]["hardware_calibrated"] is True
    assert after_serial["sys_id"]["calibrated_port"] == server.serial_url
    assert isinstance(after_serial["sys_id"]["calibrated_at"], str)


def test_sys_id_aborts_on_disconnected_sensor_without_mutating_config(tmp_path: Path) -> None:
    """SysID must abort fast on -999.0 sensor faults and leave config.json untouched."""
    import pytest

    cfg = copy.deepcopy(load_config("config.json"))
    cfg["sys_id"]["heat_duration_s"] = 2.0
    cfg["sys_id"]["cool_duration_s"] = 2.0
    cfg["sys_id"]["validation_duration_s"] = 2.0
    cfg["serial"]["link_loss_timeout_ms"] = 200
    cfg["dashboard"]["export_dir"] = str(tmp_path / "exports")

    cfg_path = tmp_path / "config.json"
    orig_text = json.dumps(cfg, indent=2)
    cfg_path.write_text(orig_text, encoding="utf-8")

    server = FakeMCUServer(cfg, host="127.0.0.1", port=0)
    server.inject_fault("UNPLUG_SENSOR")
    server.start()
    try:
        with pytest.raises(RuntimeError, match="invalid/disconnected sensor reading"):
            sys_id.run_sys_id(
                "serial",
                str(cfg_path),
                port=server.serial_url,
                csv_path=str(tmp_path / "bad.csv"),
                write_config=True,
            )
    finally:
        server.stop()

    assert cfg_path.read_text(encoding="utf-8") == orig_text
    assert load_config(cfg_path)["sys_id"]["hardware_calibrated"] is False

    # Launcher wrapper handles aborted calibration gracefully without crashing
    with patch("launcher.sys_id.run_sys_id", side_effect=RuntimeError("sensor fault")):
        ran = launcher.prompt_calibration_if_needed(cfg, "COM3", cfg_path, input_fn=lambda _: "y")
    assert ran is False
