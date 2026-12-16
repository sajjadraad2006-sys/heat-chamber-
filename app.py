"""Plotly Dash Industry 4.0 dashboard for the Thermal Chamber Digital Twin.

Provides real-time visualization of measured and observer-estimated chamber
temperatures, 18 s FOPDT predictive horizon, observer residual and fault
isolation badges, soft sensors, actuator PWM duties, and interactive control
tuning / mock fault injection / 300-DPI report export.

All control math executes strictly inside the background ``RealTimeControlLoop``
thread; Dash callbacks only read immutable ``TelemetryRecord`` snapshots and
forward thread-safe user commands.
"""

from __future__ import annotations

import argparse
import atexit
import threading
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path
from typing import Any

import dash
import dash_bootstrap_components as dbc
import numpy as np
import plotly.graph_objects as go
from dash import Input, Output, State, ctx, dcc, html, no_update

from contracts import (
    VALID_CONTROLLER_MODES,
    ChamberPlantProtocol,
    ControllerMode,
    FaultStatus,
    MockFaultType,
    TelemetryRecord,
    load_config,
    validate_config,
)
from hardware_io import RealTimeControlLoop, SerialPlantIO
from mock_plant import MockThermalChamber
from report_exporter import export_report_package
from twin_engine import DigitalTwinEngine

_PWM_FULL_SCALE: float = 255.0
_PERCENT_SCALE: float = 100.0
_UI_REVISION_KEY: str = "constant"
_PLOTLY_TEMPLATE: str = "plotly_dark"

_FAULT_BADGE_COLORS: dict[FaultStatus, str] = {
    "NORMAL": "success",
    "OVERSHOOT PREDICTED": "warning",
    "HEAT LEAK DETECTED": "warning",
    "FAIL-SAFE VIRTUAL MODE": "info",
    "OVERHEAT": "danger",
    "LINK LOST": "secondary",
}


def _build_empty_main_figure() -> go.Figure:
    """Create initial empty Main Overlay Plotly figure with preserved uirevision."""
    fig = go.Figure()
    fig.update_layout(
        template=_PLOTLY_TEMPLATE,
        title={
            "text": "Chamber Temperature, Observer Estimate & 18 s Predictive Horizon",
            "y": 0.96,
            "yanchor": "top",
        },
        xaxis_title="Elapsed Time (s)",
        yaxis_title="Temperature (°C)",
        uirevision=_UI_REVISION_KEY,
        margin={"l": 55, "r": 20, "t": 68, "b": 70},
        legend={"orientation": "h", "yanchor": "top", "y": -0.20, "xanchor": "center", "x": 0.5},
    )
    return fig


def _build_empty_residual_figure() -> go.Figure:
    """Create initial empty Residual & Fault Plotly figure with preserved uirevision."""
    fig = go.Figure()
    fig.update_layout(
        template=_PLOTLY_TEMPLATE,
        title={
            "text": "Observer Residual |y - y_hat| & Fault Threshold",
            "y": 0.96,
            "yanchor": "top",
        },
        xaxis_title="Elapsed Time (s)",
        yaxis_title="|Residual| (°C)",
        uirevision=_UI_REVISION_KEY,
        margin={"l": 55, "r": 20, "t": 68, "b": 70},
        legend={"orientation": "h", "yanchor": "top", "y": -0.20, "xanchor": "center", "x": 0.5},
    )
    return fig


def _build_main_figure(records: list[TelemetryRecord]) -> go.Figure:
    """Build Main Overlay figure from immutable telemetry snapshots."""
    fig = _build_empty_main_figure()
    if not records:
        return fig

    t0 = records[0].timestamp_s
    t_rel = [r.timestamp_s - t0 for r in records]

    fig.add_trace(
        go.Scatter(
            x=t_rel,
            y=[r.y_meas_c for r in records],
            mode="lines",
            name="Measured y(t)",
            line={"color": "#38bdf8", "width": 2},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=t_rel,
            y=[r.y_hat_c for r in records],
            mode="lines",
            name="Observer y_hat(t)",
            line={"color": "#22c55e", "width": 2},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=t_rel,
            y=[r.setpoint_c for r in records],
            mode="lines",
            name="Setpoint r(t)",
            line={"color": "#e2e8f0", "width": 1.5, "dash": "dash"},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=t_rel,
            y=[r.setpoint_adj_c for r in records],
            mode="lines",
            name="Adjusted r_adj(t)",
            line={"color": "#f59e0b", "width": 2, "dash": "dot"},
        )
    )

    latest = records[-1]
    if latest.predictive_horizon_t_s and latest.predictive_horizon_y_c:
        hor_t = [ht - t0 for ht in latest.predictive_horizon_t_s]
        fig.add_trace(
            go.Scatter(
                x=hor_t,
                y=list(latest.predictive_horizon_y_c),
                mode="lines",
                name="18 s Predictive Horizon",
                line={"color": "#f43f5e", "width": 2, "dash": "dashdot"},
            )
        )

    return fig


def _build_residual_figure(records: list[TelemetryRecord]) -> go.Figure:
    """Build Residual & Fault figure from immutable telemetry snapshots."""
    fig = _build_empty_residual_figure()
    if not records:
        return fig

    t0 = records[0].timestamp_s
    t_rel = [r.timestamp_s - t0 for r in records]
    latest = records[-1]

    fig.add_trace(
        go.Scatter(
            x=t_rel,
            y=[abs(r.residual_c) for r in records],
            mode="lines",
            name="Residual |y - y_hat|",
            line={"color": "#0ea5e9", "width": 2},
        )
    )
    fig.add_hline(
        y=latest.residual_threshold_c,
        line_dash="dash",
        line_color="#ef4444",
        annotation_text=f"Threshold ({latest.residual_threshold_c:.2f} °C)",
        annotation_position="top left",
    )
    return fig


def _format_np_block(mat: Any, precision: int = 5) -> str:
    """Format a NumPy matrix or vector for crisp monospace display."""
    arr = np.asarray(mat, dtype=np.float64)
    return np.array2string(arr, precision=precision, suppress_small=False, floatmode="fixed")


def _format_diagnostics_panels(diag: dict[str, Any]) -> tuple[str, str, str]:
    """Format diagnostics dict into three dark-theme monospace text blocks."""
    phys = diag.get("physical", {})
    fopdt = diag.get("fopdt", {})
    pid = diag.get("pid", {})
    ts_s = float(diag.get("ts_s", 0.1))
    fan_enabled = bool(diag.get("fan_enabled", True))

    fan_line = (
        f"kappa_f = {float(phys.get('kappa_f_w_per_k_pwm', 0.0)):.4f} W/(K*PWM) | "
        f"b_f (lin) = {float(phys.get('b_f_c_per_s_pwm', 0.0)):.6f} C/(s*PWM)\n"
        if fan_enabled
        else "Fan: Disabled (Lamp-Only Passive Cooling)\n"
    )

    fopdt_text = (
        f"G(s) = ({float(fopdt.get('k_c_per_pwm', 0.0)):.4f} * exp(-{float(fopdt.get('theta_s', 0.0)):.2f}s))"
        f" / ({float(fopdt.get('tau_s', 1.0)):.2f}s + 1)\n"
        f"Horizon = {float(fopdt.get('horizon_s', 18.0)):.1f} s | Ts = {ts_s:.3f} s | "
        f"Delay Buffer = {round(float(phys.get('theta_s', 0.0)) / ts_s)} steps\n"
        f"C_h = {float(phys.get('c_h_j_per_k', 0.0)):.3f} J/K | "
        f"C_a = {float(phys.get('c_a_j_per_k', 0.0)):.3f} J/K\n"
        f"G_ha = {float(phys.get('g_ha_w_per_k', 0.0)):.3f} W/K | "
        f"G_a0 = {float(phys.get('g_a0_w_per_k', 0.0)):.3f} W/K\n"
        f"kappa_h = {float(phys.get('kappa_h_w_per_pwm', 0.0)):.4f} W/PWM | "
        f"T_amb = {float(phys.get('t_amb_c', 25.0)):.2f} C\n"
        f"{fan_line}"
        f"PID: Kp={float(pid.get('kp', 0.0)):.4f}, Ki={float(pid.get('ki', 0.0)):.4f}, "
        f"Kd={float(pid.get('kd', 0.0)):.4f}"
    )

    matrices_text = (
        f"A (Continuous 3x3):\n{_format_np_block(diag.get('A', []))}\n\n"
        f"B (Continuous 3x2):\n{_format_np_block(diag.get('B', []))}\n\n"
        f"Ad (ZOH Ts={ts_s:.2f}s):\n{_format_np_block(diag.get('Ad', []))}\n\n"
        f"Bd (ZOH Ts={ts_s:.2f}s):\n{_format_np_block(diag.get('Bd', []))}\n\n"
        f"Cd: {_format_np_block(diag.get('Cd', []))}"
    )

    obs_eigs = np.abs(np.asarray(diag.get("obs_eigs", [])))
    obs_multi = np.abs(np.asarray(diag.get("obs_eigs_multirate", [])))
    cl_eigs = np.abs(np.asarray(diag.get("cl_eigs", [])))
    stability_text = (
        f"Observability rank(O) = {int(diag.get('rank', 0))} / 3  |  "
        f"cond(O) = {float(diag.get('cond', 0.0)):.3e}\n"
        f"Observer Speed = {float(diag.get('pole_speed_multiplier', 1.0)):.2f}x\n\n"
        f"Luenberger Gain L:\n{_format_np_block(diag.get('L', []))}\n\n"
        f"|eig(Ad - L@Cd)|      = {np.array2string(obs_eigs, precision=5)} "
        f"(max {float(diag.get('obs_max_eig', 0.0)):.5f} < 1)\n"
        f"|eig(Ad@(Ad - L@Cd))| = {np.array2string(obs_multi, precision=5)} "
        f"(max {float(diag.get('obs_max_eig_multirate', 0.0)):.5f} < 1)\n\n"
        f"State-Feedback K_sf   = {_format_np_block(diag.get('K_sf', []))}\n"
        f"N_bar = {float(diag.get('N_bar', 0.0)):.5f}  |  k_d = {float(diag.get('k_d', 0.0)):.5f}\n"
        f"|eig(Ad2 - Bd2@K_sf)| = {np.array2string(cl_eigs, precision=5)} "
        f"(max {float(diag.get('cl_max_eig', 0.0)):.5f} < 1)"
    )
    return fopdt_text, matrices_text, stability_text


def _telemetry_card(title: str, value_id: str, initial_value: str = "--") -> dbc.Col:
    """Build a compact Industry 4.0 KPI telemetry card."""
    return dbc.Col(
        dbc.Card(
            dbc.CardBody(
                [
                    html.Div(title, className="text-muted small text-uppercase fw-semibold"),
                    html.Div(initial_value, id=value_id, className="fs-5 fw-bold mt-1"),
                ],
                className="py-2 px-3",
            ),
            className="h-100 border-secondary",
        ),
        xs=6,
        sm=4,
        md=3,
        lg=3,
        className="mb-2",
    )


def create_app(
    config: dict[str, Any],
    loop: RealTimeControlLoop,
    plant: ChamberPlantProtocol,
) -> dash.Dash:
    """Create and configure the Plotly Dash Digital Twin web application.

    Args:
        config: Validated configuration dictionary matching ``config.json``.
        loop: Running or ready ``RealTimeControlLoop`` instance.
        plant: Plant instance implementing ``ChamberPlantProtocol``.

    Returns:
        Configured ``dash.Dash`` application ready for ``app.run(...)``.
    """
    cfg = validate_config(config)
    timing_cfg = cfg["timing"]
    ctrl_cfg = cfg["controller"]
    obs_cfg = cfg["observer"]
    dash_cfg = cfg["dashboard"]
    pid_cfg = ctrl_cfg["pid"]

    use_real_hw: bool = bool(cfg["use_real_hardware"])
    ui_refresh_ms: int = int(timing_cfg["ui_refresh_ms"])
    plot_max_points: int = int(timing_cfg["plot_max_points"])
    export_dir: str = str(dash_cfg["export_dir"])
    show_math_model: bool = bool(dash_cfg.get("show_math_model", False))

    sp_min: float = float(ctrl_cfg["setpoint_min_c"])
    sp_max: float = float(ctrl_cfg["setpoint_max_c"])
    sp_default: float = float(ctrl_cfg["default_setpoint_c"])
    default_mode: str = str(ctrl_cfg["default_mode"])
    fan_enabled: bool = bool(ctrl_cfg["fan"].get("enabled", True))
    kappa_h_w_per_pwm: float = float(cfg["plant"]["kappa_h_w_per_pwm"])

    pole_min: float = float(obs_cfg["pole_speed_min"])
    pole_max: float = float(obs_cfg["pole_speed_max"])

    fault_buttons_disabled: bool = use_real_hw or not hasattr(plant, "inject_fault")
    fault_note: str = (
        "Fault injection disabled in Real Hardware mode."
        if use_real_hw
        else "Mock fault injection ready."
    )

    app = dash.Dash(
        __name__,
        external_stylesheets=[dbc.themes.DARKLY],
        title="Thermal Chamber Digital Twin",
        update_title=None,
    )

    app.layout = dbc.Container(
        [
            dcc.Interval(id="telemetry-interval", interval=ui_refresh_ms, n_intervals=0),
            # Header
            dbc.Row(
                [
                    dbc.Col(
                        html.Div(
                            [
                                html.H3(
                                    "Thermal Chamber Digital Twin — Industry 4.0 Control",
                                    className="mb-0 fw-bold",
                                ),
                                html.Small(
                                    (
                                        f"Mode: {'REAL HARDWARE' if use_real_hw else 'MOCK PLANT'} | "
                                        f"Ts = {timing_cfg['ts_s']} s | UI = {ui_refresh_ms} ms"
                                        if fan_enabled
                                        else f"Mode: {'REAL HARDWARE' if use_real_hw else 'MOCK PLANT'} | "
                                        f"Lamps: 2x21W (42W) on D9 | Sensor: MAX6675 (D6/D5/D4) | "
                                        f"Cooling: Passive (No Fan) | Ts = {timing_cfg['ts_s']} s"
                                    ),
                                    className="text-muted",
                                ),
                            ]
                        ),
                        md=8,
                    ),
                    dbc.Col(
                        html.Div(
                            [
                                dbc.Badge(
                                    "NORMAL",
                                    id="status-badge",
                                    color="success",
                                    className="fs-6 px-3 py-2",
                                )
                            ],
                            className="d-flex justify-content-md-end align-items-center h-100 mt-2 mt-md-0",
                        ),
                        md=4,
                    ),
                ],
                className="py-3 border-bottom border-secondary mb-3",
            ),
            # Telemetry KPI Cards
            dbc.Row(
                [
                    _telemetry_card("Soft Sensor T_h_hat (°C)", "kpi-th-hat"),
                    _telemetry_card("Disturbance d_hat (W)", "kpi-d-hat"),
                    _telemetry_card(
                        "Heater PWM (%)" if fan_enabled else "Lamps PWM (%) [D9]",
                        "kpi-heater-pwm",
                    ),
                    _telemetry_card(
                        "Fan PWM (%)" if fan_enabled else "Lamps Power / Cooling",
                        "kpi-fan-pwm",
                    ),
                    _telemetry_card("Latency / p99 Jitter (ms)", "kpi-timing"),
                    _telemetry_card("Packet Sync Health (%)", "kpi-sync-health"),
                    _telemetry_card("Active Controller", "kpi-active-ctrl", default_mode),
                    _telemetry_card("Active Fault", "kpi-active-fault", "NORMAL"),
                ],
                className="mb-2",
            ),
            # Main Plots
            dbc.Row(
                [
                    dbc.Col(
                        dbc.Card(
                            dbc.CardBody(
                                dcc.Graph(
                                    id="main-overlay-graph",
                                    figure=_build_empty_main_figure(),
                                    config={"displaylogo": False},
                                )
                            ),
                            className="border-secondary",
                        ),
                        lg=7,
                        className="mb-3",
                    ),
                    dbc.Col(
                        dbc.Card(
                            dbc.CardBody(
                                dcc.Graph(
                                    id="residual-fault-graph",
                                    figure=_build_empty_residual_figure(),
                                    config={"displaylogo": False},
                                )
                            ),
                            className="border-secondary",
                        ),
                        lg=5,
                        className="mb-3",
                    ),
                ]
            ),
            # Interactive Controls Row
            dbc.Row(
                [
                    # Setpoint, Mode, Observer Speed
                    dbc.Col(
                        dbc.Card(
                            [
                                dbc.CardHeader("Controller & Observer Tuning"),
                                dbc.CardBody(
                                    [
                                        html.Label(
                                            f"Setpoint (°C) [{sp_min:.0f} – {sp_max:.0f}]",
                                            className="fw-semibold small",
                                        ),
                                        dbc.Input(
                                            id="setpoint-slider",
                                            type="range",
                                            min=sp_min,
                                            max=sp_max,
                                            step=0.5,
                                            value=sp_default,
                                            className="form-range",
                                        ),
                                        html.Div(
                                            [
                                                html.Span(f"{sp_min:.0f}°C", style={"color": "#cbd5e1"}),
                                                html.Span(
                                                    f"Target setpoint updated: {sp_default:.1f} °C",
                                                    id="setpoint-status",
                                                    className="fw-bold",
                                                    style={"color": "#38bdf8"},
                                                ),
                                                html.Span(f"{sp_max:.0f}°C", style={"color": "#cbd5e1"}),
                                            ],
                                            className="d-flex justify-content-between small mt-1 mb-3",
                                        ),
                                        html.Label("Controller Mode", className="fw-semibold small"),
                                        dbc.RadioItems(
                                            id="controller-mode-toggle",
                                            options=[
                                                {"label": m.replace("_", " "), "value": m}
                                                for m in VALID_CONTROLLER_MODES
                                            ],
                                            value=default_mode,
                                            inline=True,
                                            className="mb-1",
                                        ),
                                        html.Div(id="controller-mode-status", className="small text-info mb-3"),
                                        html.Label(
                                            f"Observer Speed Multiplier [{pole_min:.1f}x – {pole_max:.1f}x]",
                                            className="fw-semibold small",
                                        ),
                                        dbc.Input(
                                            id="observer-speed-slider",
                                            type="range",
                                            min=pole_min,
                                            max=pole_max,
                                            step=0.1,
                                            value=1.0,
                                            className="form-range",
                                        ),
                                        html.Div(
                                            [
                                                html.Span(f"{pole_min:.1f}x", style={"color": "#cbd5e1"}),
                                                html.Span(
                                                    "Observer pole speed: 1.00x",
                                                    id="observer-speed-status",
                                                    className="fw-bold",
                                                    style={"color": "#38bdf8"},
                                                ),
                                                html.Span(f"{pole_max:.1f}x", style={"color": "#cbd5e1"}),
                                            ],
                                            className="d-flex justify-content-between small mt-1",
                                        ),
                                    ]
                                ),
                            ],
                            className="h-100 border-secondary",
                        ),
                        lg=4,
                        className="mb-3",
                    ),
                    # Live PID Gains
                    dbc.Col(
                        dbc.Card(
                            [
                                dbc.CardHeader("Live PID Gains"),
                                dbc.CardBody(
                                    [
                                        dbc.Row(
                                            [
                                                dbc.Col(
                                                    [
                                                        dbc.Label("Kp", className="small"),
                                                        dbc.Input(
                                                            id="pid-kp-input",
                                                            type="number",
                                                            value=float(pid_cfg["kp"]),
                                                            step="any",
                                                            min=0.0,
                                                        ),
                                                    ],
                                                    width=4,
                                                ),
                                                dbc.Col(
                                                    [
                                                        dbc.Label("Ki", className="small"),
                                                        dbc.Input(
                                                            id="pid-ki-input",
                                                            type="number",
                                                            value=float(pid_cfg["ki"]),
                                                            step="any",
                                                            min=0.0,
                                                        ),
                                                    ],
                                                    width=4,
                                                ),
                                                dbc.Col(
                                                    [
                                                        dbc.Label("Kd", className="small"),
                                                        dbc.Input(
                                                            id="pid-kd-input",
                                                            type="number",
                                                            value=float(pid_cfg["kd"]),
                                                            step="any",
                                                            min=0.0,
                                                        ),
                                                    ],
                                                    width=4,
                                                ),
                                            ],
                                            className="mb-3",
                                        ),
                                        dbc.Button(
                                            "Apply PID Gains",
                                            id="apply-pid-btn",
                                            color="primary",
                                            className="w-100 mb-2",
                                        ),
                                        html.Div(id="pid-feedback", className="small text-info"),
                                    ]
                                ),
                            ],
                            className="h-100 border-secondary",
                        ),
                        lg=4,
                        className="mb-3",
                    ),
                    # Fault Injection & Export
                    dbc.Col(
                        dbc.Card(
                            [
                                dbc.CardHeader("Fault Injection & Session Export"),
                                dbc.CardBody(
                                    [
                                        html.Div(
                                            [
                                                dbc.Button(
                                                    "Door Open",
                                                    id="btn-fault-door",
                                                    color="warning",
                                                    size="sm",
                                                    disabled=fault_buttons_disabled,
                                                    className="me-1 mb-1",
                                                ),
                                                dbc.Button(
                                                    "Unplug Sensor",
                                                    id="btn-fault-unplug",
                                                    color="danger",
                                                    size="sm",
                                                    disabled=fault_buttons_disabled,
                                                    className="me-1 mb-1",
                                                ),
                                                dbc.Button(
                                                    "Freeze Sensor",
                                                    id="btn-fault-freeze",
                                                    color="info",
                                                    size="sm",
                                                    disabled=fault_buttons_disabled,
                                                    className="me-1 mb-1",
                                                ),
                                                dbc.Button(
                                                    "Heat Spike",
                                                    id="btn-fault-heat",
                                                    size="sm",
                                                    disabled=fault_buttons_disabled,
                                                    className="me-1 mb-1",
                                                    style={
                                                        "backgroundColor": "#9333ea",
                                                        "borderColor": "#9333ea",
                                                        "color": "#ffffff",
                                                        "fontWeight": "600",
                                                    },
                                                ),
                                                dbc.Button(
                                                    "Clear Faults",
                                                    id="btn-fault-clear",
                                                    color="success",
                                                    size="sm",
                                                    disabled=fault_buttons_disabled,
                                                    className="mb-1",
                                                ),
                                            ],
                                            className="mb-2",
                                        ),
                                        html.Div(
                                            fault_note,
                                            id="fault-action-status",
                                            className="small text-muted mb-3",
                                        ),
                                        html.Hr(className="my-2"),
                                        dbc.Button(
                                            "Export Report Package",
                                            id="export-report-btn",
                                            color="secondary",
                                            className="w-100 mb-2",
                                        ),
                                        html.Div(
                                            id="export-status",
                                            className="small text-success text-break",
                                        ),
                                    ]
                                ),
                            ],
                            className="h-100 border-secondary",
                        ),
                        lg=4,
                        className="mb-3",
                    ),
                ]
            ),
            *(
                [
                    # Collapsible Mathematical Modeling & Matrices Inspector (Chapter 11)
                    dbc.Row(
                        dbc.Col(
                            dbc.Card(
                                [
                                    dbc.CardHeader(
                                        html.Div(
                                            [
                                                html.Span(
                                                    "Mathematical Model, State-Space Matrices & Stability (Chapter 11)",
                                                    className="fw-semibold",
                                                ),
                                                dbc.Button(
                                                    "Toggle Model Inspector",
                                                    id="btn-toggle-math-model",
                                                    color="info",
                                                    outline=True,
                                                    size="sm",
                                                ),
                                            ],
                                            className="d-flex justify-content-between align-items-center",
                                        )
                                    ),
                                    dbc.Collapse(
                                        dbc.CardBody(
                                            dbc.Row(
                                                [
                                                    dbc.Col(
                                                        [
                                                            html.Div(
                                                                "Physical Plant & FOPDT Model",
                                                                className="small text-info fw-semibold mb-1",
                                                            ),
                                                            html.Pre(
                                                                id="math-fopdt-panel",
                                                                className="p-2 rounded small mb-0",
                                                                style={
                                                                    "backgroundColor": "#0f172a",
                                                                    "color": "#e2e8f0",
                                                                    "border": "1px solid #334155",
                                                                    "whiteSpace": "pre-wrap",
                                                                },
                                                            ),
                                                        ],
                                                        lg=4,
                                                        className="mb-2 mb-lg-0",
                                                    ),
                                                    dbc.Col(
                                                        [
                                                            html.Div(
                                                                "Continuous (A, B) & ZOH Discrete (Ad, Bd, Cd)",
                                                                className="small text-info fw-semibold mb-1",
                                                            ),
                                                            html.Pre(
                                                                id="math-matrices-panel",
                                                                className="p-2 rounded small mb-0",
                                                                style={
                                                                    "backgroundColor": "#0f172a",
                                                                    "color": "#e2e8f0",
                                                                    "border": "1px solid #334155",
                                                                    "whiteSpace": "pre-wrap",
                                                                },
                                                            ),
                                                        ],
                                                        lg=4,
                                                        className="mb-2 mb-lg-0",
                                                    ),
                                                    dbc.Col(
                                                        [
                                                            html.Div(
                                                                "Observability, Luenberger L & Stability",
                                                                className="small text-info fw-semibold mb-1",
                                                            ),
                                                            html.Pre(
                                                                id="math-stability-panel",
                                                                className="p-2 rounded small mb-0",
                                                                style={
                                                                    "backgroundColor": "#0f172a",
                                                                    "color": "#e2e8f0",
                                                                    "border": "1px solid #334155",
                                                                    "whiteSpace": "pre-wrap",
                                                                },
                                                            ),
                                                        ],
                                                        lg=4,
                                                    ),
                                                ]
                                            )
                                        ),
                                        id="math-model-collapse",
                                        is_open=False,
                                    ),
                                ],
                                className="border-secondary",
                            ),
                            width=12,
                        ),
                        className="mb-3",
                    ),
                ]
                if show_math_model
                else []
            ),
        ],
        fluid=True,
        className="pb-4",
    )

    if show_math_model:
        @app.callback(
            Output("math-model-collapse", "is_open"),
            Input("btn-toggle-math-model", "n_clicks"),
            State("math-model-collapse", "is_open"),
            prevent_initial_call=True,
        )
        def _toggle_math_model(n_clicks: int | None, is_open: bool) -> bool:
            if n_clicks:
                return not is_open
            return is_open

        @app.callback(
            Output("math-fopdt-panel", "children"),
            Output("math-matrices-panel", "children"),
            Output("math-stability-panel", "children"),
            Input("telemetry-interval", "n_intervals"),
        )
        def _refresh_math_panels(_n_intervals: int) -> tuple[str, str, str]:
            return _format_diagnostics_panels(loop.get_model_diagnostics())

    @app.callback(
        Output("main-overlay-graph", "figure"),
        Output("residual-fault-graph", "figure"),
        Output("status-badge", "children"),
        Output("status-badge", "color"),
        Output("kpi-th-hat", "children"),
        Output("kpi-d-hat", "children"),
        Output("kpi-heater-pwm", "children"),
        Output("kpi-fan-pwm", "children"),
        Output("kpi-timing", "children"),
        Output("kpi-sync-health", "children"),
        Output("kpi-active-ctrl", "children"),
        Output("kpi-active-fault", "children"),
        Input("telemetry-interval", "n_intervals"),
    )
    def _refresh_telemetry(_n_intervals: int) -> tuple[Any, ...]:
        records = loop.get_snapshot(max_points=plot_max_points)
        latest = loop.get_latest()
        if latest is None:
            return (
                no_update,
                no_update,
                "NORMAL",
                "success",
                "--",
                "--",
                "--",
                "--",
                "--",
                "--",
                default_mode,
                "NORMAL",
            )

        main_fig = _build_main_figure(records)
        res_fig = _build_residual_figure(records)
        badge_color = _FAULT_BADGE_COLORS.get(latest.fault_status, "secondary")

        th_text = f"{latest.t_h_hat_c:.2f} °C"
        if latest.t_h_true_c is not None:
            th_text += f" (true {latest.t_h_true_c:.2f})"
        d_text = f"{latest.d_hat_w:+.2f} W"
        heater_pct = (latest.heater_pwm / _PWM_FULL_SCALE) * _PERCENT_SCALE
        fan_pct = (latest.fan_pwm / _PWM_FULL_SCALE) * _PERCENT_SCALE
        lamp_power_w = kappa_h_w_per_pwm * float(latest.heater_pwm)
        fan_or_power_text = (
            f"{fan_pct:.1f} % ({latest.fan_pwm})"
            if fan_enabled
            else f"{lamp_power_w:.1f} W · Passive"
        )
        timing_text = f"{latest.loop_latency_ms:.2f} / {latest.p99_jitter_ms:.2f}"
        sync_text = f"{latest.sync_health_pct:.1f} %"

        return (
            main_fig,
            res_fig,
            latest.fault_status,
            badge_color,
            th_text,
            d_text,
            f"{heater_pct:.1f} % ({latest.heater_pwm})",
            fan_or_power_text,
            timing_text,
            sync_text,
            latest.controller_mode,
            latest.fault_status,
        )

    @app.callback(
        Output("setpoint-status", "children"),
        Input("setpoint-slider", "value"),
    )
    def _update_setpoint(value: float | None) -> str:
        if value is None:
            return no_update
        loop.set_setpoint(float(value))
        return f"Target setpoint updated: {float(value):.1f} °C"

    @app.callback(
        Output("controller-mode-status", "children"),
        Input("controller-mode-toggle", "value"),
        prevent_initial_call=True,
    )
    def _update_controller_mode(mode: ControllerMode | None) -> Any:
        if mode is None or mode not in VALID_CONTROLLER_MODES:
            return no_update
        loop.set_controller_mode(mode)
        return f"Active mode: {mode}"

    @app.callback(
        Output("observer-speed-status", "children"),
        Input("observer-speed-slider", "value"),
    )
    def _update_observer_speed(multiplier: float | None) -> Any:
        if multiplier is None:
            return no_update
        try:
            loop.set_observer_speed(float(multiplier))
            return f"Observer pole speed: {float(multiplier):.2f}x"
        except (ValueError, RuntimeError) as exc:
            return f"Observer pole speed error: {exc}"

    @app.callback(
        Output("pid-feedback", "children"),
        Input("apply-pid-btn", "n_clicks"),
        State("pid-kp-input", "value"),
        State("pid-ki-input", "value"),
        State("pid-kd-input", "value"),
        prevent_initial_call=True,
    )
    def _apply_pid_gains(
        _n_clicks: int | None,
        kp: float | None,
        ki: float | None,
        kd: float | None,
    ) -> str:
        if kp is None or ki is None or kd is None:
            return "Invalid PID gain input."
        try:
            loop.set_pid_gains(float(kp), float(ki), float(kd))
        except ValueError as exc:
            return f"Error: {exc}"
        return f"Applied Kp={float(kp):.3f}, Ki={float(ki):.4f}, Kd={float(kd):.3f}"

    @app.callback(
        Output("fault-action-status", "children"),
        Input("btn-fault-door", "n_clicks"),
        Input("btn-fault-unplug", "n_clicks"),
        Input("btn-fault-freeze", "n_clicks"),
        Input("btn-fault-heat", "n_clicks"),
        Input("btn-fault-clear", "n_clicks"),
        prevent_initial_call=True,
    )
    def _handle_fault_buttons(
        _door: int | None,
        _unplug: int | None,
        _freeze: int | None,
        _heat: int | None,
        _clear: int | None,
    ) -> str:
        if use_real_hw or not hasattr(plant, "inject_fault"):
            return "Fault injection disabled in Real Hardware mode."

        button_map: dict[str, MockFaultType] = {
            "btn-fault-door": "DOOR_OPEN",
            "btn-fault-unplug": "UNPLUG_SENSOR",
            "btn-fault-freeze": "FREEZE_SENSOR",
            "btn-fault-heat": "HEAT_SPIKE",
        }
        triggered = ctx.triggered_id
        if triggered == "btn-fault-clear":
            plant.clear_faults()  # type: ignore[attr-defined]
            return "Cleared all mock plant faults."
        if triggered in button_map:
            fault_type = button_map[triggered]
            plant.inject_fault(fault_type)  # type: ignore[attr-defined]
            return f"Injected mock fault: {fault_type}"
        return no_update

    @app.callback(
        Output("export-status", "children"),
        Input("export-report-btn", "n_clicks"),
        prevent_initial_call=True,
    )
    def _handle_export(_n_clicks: int | None) -> str:
        records = loop.get_snapshot()
        if not records:
            return "No telemetry records available to export yet."
        out_dir = export_report_package(
            records,
            output_root=export_dir,
            diagnostics=loop.get_model_diagnostics(),
        )
        return f"Exported report package to: {out_dir}"

    return app


def _open_browser_when_ready(url: str, timeout_s: float = 10.0) -> None:
    """Wait until the Dash HTTP server responds 200, then open the default browser once."""
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=0.5) as resp:
                if resp.status == 200:
                    webbrowser.open(url)
                    return
        except (urllib.error.URLError, OSError):
            time.sleep(0.15)


def main(
    config_path: str | Path = "config.json",
    *,
    mode_override: str | None = None,
    port_override: str | None = None,
    open_browser: bool = False,
) -> None:
    """Launch the real-time Digital Twin control loop and Dash web server.

    Args:
        config_path: Path to validated ``config.json`` file.
        mode_override: Optional runtime mode (``"auto"``, ``"mock"``, or ``"real"``).
            When ``None``, uses ``config["use_real_hardware"]`` unchanged.
        port_override: Optional runtime serial port override without mutating
            ``config.json``.
        open_browser: When True, opens the dashboard URL once the server responds.
    """
    cfg = load_config(config_path)
    dash_cfg = cfg["dashboard"]

    if mode_override == "mock":
        cfg["use_real_hardware"] = False
    elif mode_override == "real":
        cfg["use_real_hardware"] = True
    elif mode_override == "auto":
        from launcher import detect_chamber_port

        detected = detect_chamber_port(cfg)
        if detected is not None:
            cfg["use_real_hardware"] = True
            port_override = port_override or detected
        else:
            cfg["use_real_hardware"] = False

    if port_override:
        cfg["serial"]["port"] = str(port_override)

    plant: ChamberPlantProtocol = (
        SerialPlantIO(cfg, port_override=port_override)
        if cfg["use_real_hardware"]
        else MockThermalChamber(cfg)
    )
    engine = DigitalTwinEngine(cfg)
    loop = RealTimeControlLoop(plant=plant, engine=engine, config=cfg)

    cleaned_up = False

    def _cleanup() -> None:
        nonlocal cleaned_up
        if cleaned_up:
            return
        cleaned_up = True
        loop.stop()
        plant.close()

    atexit.register(_cleanup)
    loop.start()
    app = create_app(cfg, loop, plant)

    host = str(dash_cfg["host"])
    port = int(dash_cfg["port"])
    if open_browser:
        url = f"http://{host}:{port}"
        threading.Thread(
            target=_open_browser_when_ready,
            args=(url,),
            daemon=True,
            name="BrowserOpener",
        ).start()

    try:
        app.run(
            host=host,
            port=port,
            debug=False,
            use_reloader=False,
        )
    finally:
        _cleanup()


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Thermal Chamber Digital Twin Dashboard")
    parser.add_argument("--config", type=str, default="config.json", help="Path to config.json")
    parser.add_argument(
        "--mode",
        choices=["auto", "mock", "real"],
        default=None,
        help="Runtime plant mode override (default: follow config.json)",
    )
    parser.add_argument(
        "--port",
        type=str,
        default=None,
        help="Runtime serial port override (does not modify config.json)",
    )
    parser.add_argument(
        "--open-browser",
        action="store_true",
        help="Open default browser automatically once dashboard is live",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    cli_args = _parse_args()
    main(
        config_path=cli_args.config,
        mode_override=cli_args.mode,
        port_override=cli_args.port,
        open_browser=cli_args.open_browser,
    )
