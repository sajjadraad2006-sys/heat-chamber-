"""Unit and integration tests for ``report_exporter.py`` and ``app.py``."""

from __future__ import annotations

import copy
import csv
import json
import struct
import sys
import time
from pathlib import Path
from typing import Any

import pytest

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from app import create_app
from contracts import TelemetryRecord, load_config
from hardware_io import RealTimeControlLoop
from mock_plant import MockThermalChamber
from report_exporter import CSV_COLUMNS, export_report_package
from twin_engine import DigitalTwinEngine

_PNG_SIGNATURE: bytes = b"\x89PNG\r\n\x1a\n"
_METERS_PER_INCH: float = 0.0254
_EXPECTED_DPI: int = 300


def _read_png_dpi(png_path: Path) -> tuple[int, int]:
    """Parse PNG ``pHYs`` chunk and return ``(dpi_x, dpi_y)``."""
    data = png_path.read_bytes()
    assert data.startswith(_PNG_SIGNATURE), f"{png_path.name} is not a valid PNG"
    offset = len(_PNG_SIGNATURE)
    while offset + 8 <= len(data):
        length, chunk_type = struct.unpack(">I4s", data[offset : offset + 8])
        chunk_data = data[offset + 8 : offset + 8 + length]
        if chunk_type == b"pHYs":
            ppu_x, ppu_y, unit_specifier = struct.unpack(">IIB", chunk_data)
            assert unit_specifier == 1, "Expected meter unit specifier in pHYs chunk"
            dpi_x = round(ppu_x * _METERS_PER_INCH)
            dpi_y = round(ppu_y * _METERS_PER_INCH)
            return dpi_x, dpi_y
        offset += 12 + length
    raise AssertionError(f"Missing pHYs DPI metadata chunk in {png_path.name}")


def _make_sample_records(count: int = 12) -> list[TelemetryRecord]:
    """Create synthetic ``TelemetryRecord`` sequence covering normal and fault states."""
    records: list[TelemetryRecord] = []
    for idx in range(count):
        t_s = 100.0 + idx * 0.1
        is_fault = idx >= count // 2
        fault_status = "HEAT LEAK DETECTED" if is_fault else "NORMAL"
        residual = 1.15 if is_fault else 0.12
        horizon_t = tuple(t_s + (step + 1) * 0.1 for step in range(180))
        horizon_y = tuple(45.0 + 0.02 * step for step in range(180))
        records.append(
            TelemetryRecord(
                timestamp_s=t_s,
                y_meas_c=45.0 + 0.1 * idx,
                is_fresh=1 if idx % 2 == 0 else 0,
                y_hat_c=45.1 + 0.1 * idx,
                t_h_hat_c=60.0 + 0.2 * idx,
                d_hat_w=-6.5 if is_fault else -0.2,
                setpoint_c=55.0,
                setpoint_adj_c=54.5,
                residual_c=residual,
                residual_threshold_c=0.85,
                heater_pwm=140,
                fan_pwm=0 if not is_fault else 160,
                controller_mode="PREDICTIVE_PID",
                fault_status=fault_status,
                virtual_mode_active=False,
                predictive_horizon_t_s=horizon_t,
                predictive_horizon_y_c=horizon_y,
                loop_latency_ms=0.45,
                p99_jitter_ms=1.10,
                overrun_count=0,
                sync_health_pct=100.0,
                rx_jitter_ms=0.25,
                missed_packets=0,
                late_packets=0,
                malformed_packets=0,
                t_h_true_c=60.2 + 0.2 * idx,
            )
        )
    return records


def _post_dash_callback(
    client: Any,
    output: str,
    outputs: dict[str, Any],
    inputs: list[dict[str, Any]],
    state: list[dict[str, Any]] | None = None,
    changed_prop_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Invoke a Dash callback via ``/_dash-update-component`` on Flask test client."""
    payload = {
        "output": output,
        "outputs": outputs,
        "inputs": inputs,
        "changedPropIds": changed_prop_ids or [f"{item['id']}.{item['property']}" for item in inputs],
        "state": state or [],
    }
    resp = client.post(
        "/_dash-update-component",
        data=json.dumps(payload),
        content_type="application/json",
    )
    assert resp.status_code == 200, f"Callback failed ({resp.status_code}): {resp.data}"
    return json.loads(resp.data.decode("utf-8"))


def test_export_report_package_empty_raises(tmp_path: Path) -> None:
    """Empty record list must raise ``ValueError``."""
    with pytest.raises(ValueError, match="must not be empty"):
        export_report_package([], output_root=tmp_path)


def test_export_report_package_csv_and_300dpi_pngs(tmp_path: Path) -> None:
    """Verify CSV columns/rows and 4 non-empty 300-DPI PNG files."""
    records = _make_sample_records(12)
    out_dir = export_report_package(records, output_root=tmp_path)

    assert out_dir.exists()
    assert out_dir.parent == tmp_path
    assert out_dir.name.startswith("session_")

    csv_path = out_dir / "session_telemetry.csv"
    assert csv_path.exists() and csv_path.stat().st_size > 0
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))
    assert tuple(rows[0]) == CSV_COLUMNS
    assert len(rows) == len(records) + 1

    expected_pngs = (
        "fig1_temperature_prediction.png",
        "fig2_residual_and_faults.png",
        "fig3_soft_sensors.png",
        "fig4_control_effort.png",
    )
    for png_name in expected_pngs:
        png_path = out_dir / png_name
        assert png_path.exists(), f"Missing {png_name}"
        assert png_path.stat().st_size > 0, f"Empty {png_name}"
        dpi_x, dpi_y = _read_png_dpi(png_path)
        assert dpi_x == _EXPECTED_DPI and dpi_y == _EXPECTED_DPI

    # Optional diagnostics -> model_summary.md
    cfg = load_config("config.json")
    diag = DigitalTwinEngine(cfg).get_diagnostics()
    assert "A" in diag and "B" in diag and "C" in diag
    assert "obs_max_eig_multirate" in diag and "fopdt" in diag and "pid" in diag
    out_dir_diag = export_report_package(records, output_root=tmp_path, diagnostics=diag)
    summary_path = out_dir_diag / "model_summary.md"
    assert summary_path.exists() and summary_path.stat().st_size > 0
    summary_text = summary_path.read_text(encoding="utf-8")
    assert "Observability" in summary_text
    assert "FOPDT" in summary_text
    assert "Luenberger" in summary_text


def test_dash_app_smoke_and_callbacks(tmp_path: Path) -> None:
    """Verify HTTP 200 and live callbacks against ``RealTimeControlLoop`` in mock mode."""
    cfg = copy.deepcopy(load_config("config.json"))
    cfg["use_real_hardware"] = False
    cfg["dashboard"]["export_dir"] = str(tmp_path)

    plant = MockThermalChamber(cfg)
    engine = DigitalTwinEngine(cfg)
    loop = RealTimeControlLoop(plant=plant, engine=engine, config=cfg)

    loop.start()
    try:
        # Wait for at least a few 100 ms ticks to populate history
        deadline = time.perf_counter() + 2.0
        while loop.get_latest() is None and time.perf_counter() < deadline:
            time.sleep(0.05)
        assert loop.get_latest() is not None

        app = create_app(cfg, loop, plant)
        client = app.server.test_client()

        index_resp = client.get("/")
        assert index_resp.status_code == 200
        # Math model inspector is hidden by default (show_math_model=False)
        assert b"Toggle Model Inspector" not in index_resp.data

        # 1. Update setpoint via callback
        sp_res = _post_dash_callback(
            client,
            output="setpoint-status.children",
            outputs={"id": "setpoint-status", "property": "children"},
            inputs=[{"id": "setpoint-slider", "property": "value", "value": 62.5}],
        )
        assert "62.5" in sp_res["response"]["setpoint-status"]["children"]

        # 2. Switch controller mode via callback
        mode_res = _post_dash_callback(
            client,
            output="controller-mode-status.children",
            outputs={"id": "controller-mode-status", "property": "children"},
            inputs=[{"id": "controller-mode-toggle", "property": "value", "value": "STATE_FEEDBACK"}],
        )
        assert "STATE_FEEDBACK" in mode_res["response"]["controller-mode-status"]["children"]

        # Wait briefly for loop to reflect updated setpoint and mode
        time.sleep(0.25)
        latest = loop.get_latest()
        assert latest is not None
        assert latest.setpoint_c == pytest.approx(62.5)
        assert latest.controller_mode == "STATE_FEEDBACK"

        # 3. Inject and clear a mock fault via callbacks
        fault_inputs = [
            {"id": "btn-fault-door", "property": "n_clicks", "value": 1},
            {"id": "btn-fault-unplug", "property": "n_clicks", "value": None},
            {"id": "btn-fault-freeze", "property": "n_clicks", "value": None},
            {"id": "btn-fault-heat", "property": "n_clicks", "value": None},
            {"id": "btn-fault-clear", "property": "n_clicks", "value": None},
        ]
        inj_res = _post_dash_callback(
            client,
            output="fault-action-status.children",
            outputs={"id": "fault-action-status", "property": "children"},
            inputs=fault_inputs,
            changed_prop_ids=["btn-fault-door.n_clicks"],
        )
        assert "DOOR_OPEN" in inj_res["response"]["fault-action-status"]["children"]

        clear_inputs = [
            {"id": "btn-fault-door", "property": "n_clicks", "value": 1},
            {"id": "btn-fault-unplug", "property": "n_clicks", "value": None},
            {"id": "btn-fault-freeze", "property": "n_clicks", "value": None},
            {"id": "btn-fault-heat", "property": "n_clicks", "value": None},
            {"id": "btn-fault-clear", "property": "n_clicks", "value": 1},
        ]
        clr_res = _post_dash_callback(
            client,
            output="fault-action-status.children",
            outputs={"id": "fault-action-status", "property": "children"},
            inputs=clear_inputs,
            changed_prop_ids=["btn-fault-clear.n_clicks"],
        )
        assert "Cleared" in clr_res["response"]["fault-action-status"]["children"]

        # 4. Verify live telemetry refresh callback (12 outputs when show_math_model=False)
        refresh_outputs = [
            {"id": "main-overlay-graph", "property": "figure"},
            {"id": "residual-fault-graph", "property": "figure"},
            {"id": "status-badge", "property": "children"},
            {"id": "status-badge", "property": "color"},
            {"id": "kpi-th-hat", "property": "children"},
            {"id": "kpi-d-hat", "property": "children"},
            {"id": "kpi-heater-pwm", "property": "children"},
            {"id": "kpi-fan-pwm", "property": "children"},
            {"id": "kpi-timing", "property": "children"},
            {"id": "kpi-sync-health", "property": "children"},
            {"id": "kpi-active-ctrl", "property": "children"},
            {"id": "kpi-active-fault", "property": "children"},
        ]
        output_spec = ".." + "...".join(f"{o['id']}.{o['property']}" for o in refresh_outputs) + ".."
        ref_res = _post_dash_callback(
            client,
            output=output_spec,
            outputs=refresh_outputs,
            inputs=[{"id": "telemetry-interval", "property": "n_intervals", "value": 1}],
        )
        assert ref_res["response"]["kpi-active-ctrl"]["children"] == "STATE_FEEDBACK"

        # 5. Trigger report export via callback (must include model_summary.md)
        exp_res = _post_dash_callback(
            client,
            output="export-status.children",
            outputs={"id": "export-status", "property": "children"},
            inputs=[{"id": "export-report-btn", "property": "n_clicks", "value": 1}],
        )
        export_msg = exp_res["response"]["export-status"]["children"]
        assert "Exported report package to:" in export_msg
        session_dirs = list(tmp_path.glob("session_*"))
        assert len(session_dirs) == 1
        assert (session_dirs[0] / "session_telemetry.csv").exists()
        assert (session_dirs[0] / "fig1_temperature_prediction.png").exists()
        assert (session_dirs[0] / "model_summary.md").exists()
        assert "Passive" in ref_res["response"]["kpi-fan-pwm"]["children"]
    finally:
        loop.stop()
        plant.close()
