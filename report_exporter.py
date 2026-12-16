"""Session telemetry CSV and 300-DPI publication-ready PNG report exporter.

Generates a timestamped report package containing:
- ``session_telemetry.csv`` with all scalar ``TelemetryRecord`` fields
- ``fig1_temperature_prediction.png`` (measured/estimated air temp, setpoints, 18 s horizon)
- ``fig2_residual_and_faults.png`` (observer residual, threshold, fault annotations)
- ``fig3_soft_sensors.png`` (estimated/true heater core temp & lumped disturbance)
- ``fig4_control_effort.png`` (heater and fan PWM duty percentages)

Uses pure object-oriented Matplotlib (``Figure`` + ``FigureCanvasAgg``) with zero
``pyplot`` or GUI backend state so it is safe to invoke from Dash callbacks or
background threads.
"""

from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from contracts import TelemetryRecord

_EXPORT_DPI: int = 300
_PWM_FULL_SCALE: float = 255.0
_PERCENT_SCALE: float = 100.0
_FIG_WIDTH_IN: float = 10.0
_FIG_HEIGHT_IN: float = 5.5
_FIG_TALL_HEIGHT_IN: float = 7.0
_GRID_ALPHA: float = 0.35

CSV_COLUMNS: tuple[str, ...] = (
    "timestamp_s",
    "y_meas_c",
    "is_fresh",
    "y_hat_c",
    "t_h_hat_c",
    "d_hat_w",
    "setpoint_c",
    "setpoint_adj_c",
    "residual_c",
    "residual_threshold_c",
    "heater_pwm",
    "fan_pwm",
    "controller_mode",
    "fault_status",
    "virtual_mode_active",
    "loop_latency_ms",
    "p99_jitter_ms",
    "overrun_count",
    "sync_health_pct",
    "rx_jitter_ms",
    "missed_packets",
    "late_packets",
    "malformed_packets",
    "t_h_true_c",
)

_FAULT_COLORS: dict[str, str] = {
    "OVERSHOOT PREDICTED": "#f59e0b",
    "HEAT LEAK DETECTED": "#f97316",
    "FAIL-SAFE VIRTUAL MODE": "#a855f7",
    "OVERHEAT": "#ef4444",
    "LINK LOST": "#64748b",
}


def _save_figure(fig: Figure, output_path: Path) -> None:
    """Render and save an OO Matplotlib figure at 300 DPI via Agg."""
    FigureCanvasAgg(fig)
    fig.tight_layout()
    fig.savefig(output_path, dpi=_EXPORT_DPI, format="png", bbox_inches="tight")


def _write_csv(records: Sequence[TelemetryRecord], csv_path: Path) -> None:
    """Write all scalar telemetry fields to ``session_telemetry.csv``."""
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(CSV_COLUMNS)
        for rec in records:
            writer.writerow(
                [
                    rec.timestamp_s,
                    rec.y_meas_c,
                    rec.is_fresh,
                    rec.y_hat_c,
                    rec.t_h_hat_c,
                    rec.d_hat_w,
                    rec.setpoint_c,
                    rec.setpoint_adj_c,
                    rec.residual_c,
                    rec.residual_threshold_c,
                    rec.heater_pwm,
                    rec.fan_pwm,
                    rec.controller_mode,
                    rec.fault_status,
                    rec.virtual_mode_active,
                    rec.loop_latency_ms,
                    rec.p99_jitter_ms,
                    rec.overrun_count,
                    rec.sync_health_pct,
                    rec.rx_jitter_ms,
                    rec.missed_packets,
                    rec.late_packets,
                    rec.malformed_packets,
                    "" if rec.t_h_true_c is None else rec.t_h_true_c,
                ]
            )


def _plot_temperature_prediction(
    records: Sequence[TelemetryRecord],
    t_rel: list[float],
    output_path: Path,
) -> None:
    """Generate Fig 1: Air temperature, observer estimate, setpoints, and 18 s horizon."""
    fig = Figure(figsize=(_FIG_WIDTH_IN, _FIG_HEIGHT_IN), dpi=_EXPORT_DPI)
    ax = fig.add_subplot(1, 1, 1)

    y_meas = [r.y_meas_c for r in records]
    y_hat = [r.y_hat_c for r in records]
    sp = [r.setpoint_c for r in records]
    sp_adj = [r.setpoint_adj_c for r in records]

    ax.plot(t_rel, y_meas, label=r"Measured $y(t)$", color="#38bdf8", linewidth=1.6)
    ax.plot(t_rel, y_hat, label=r"Observer $\hat{y}(t)$", color="#22c55e", linewidth=1.6)
    ax.plot(t_rel, sp, label=r"Setpoint $r(t)$", color="#e2e8f0", linestyle="--", linewidth=1.4)
    ax.plot(
        t_rel,
        sp_adj,
        label=r"Adjusted $r_{\mathrm{adj}}(t)$",
        color="#f59e0b",
        linestyle=":",
        linewidth=1.6,
    )

    last = records[-1]
    if last.predictive_horizon_t_s and last.predictive_horizon_y_c:
        t0 = records[0].timestamp_s
        hor_t = [ht - t0 for ht in last.predictive_horizon_t_s]
        ax.plot(
            hor_t,
            last.predictive_horizon_y_c,
            label="18 s Predictive Horizon",
            color="#f43f5e",
            linestyle="-.",
            linewidth=1.8,
        )

    ax.set_title("Thermal Chamber Temperature Tracking & Predictive Horizon", fontsize=12, fontweight="bold")
    ax.set_xlabel("Elapsed Time (s)")
    ax.set_ylabel("Temperature (°C)")
    ax.grid(True, alpha=_GRID_ALPHA, linestyle="--")
    ax.legend(loc="best", frameon=True)
    _save_figure(fig, output_path)


def _plot_residual_and_faults(
    records: Sequence[TelemetryRecord],
    t_rel: list[float],
    output_path: Path,
) -> None:
    """Generate Fig 2: Observer residual |y - y_hat|, threshold, and fault spans."""
    fig = Figure(figsize=(_FIG_WIDTH_IN, _FIG_HEIGHT_IN), dpi=_EXPORT_DPI)
    ax = fig.add_subplot(1, 1, 1)

    residuals = [r.residual_c for r in records]
    thresholds = [r.residual_threshold_c for r in records]

    ax.plot(t_rel, residuals, label=r"Residual $|y - \hat{y}|$", color="#0ea5e9", linewidth=1.6)
    ax.plot(
        t_rel,
        thresholds,
        label="Fault Threshold",
        color="#ef4444",
        linestyle="--",
        linewidth=1.5,
    )

    # Shade contiguous non-NORMAL fault intervals and annotate first occurrence of each fault type
    annotated_faults: set[str] = set()
    n = len(records)
    idx = 0
    while idx < n:
        status = records[idx].fault_status
        if status == "NORMAL":
            idx += 1
            continue
        end_idx = idx
        while end_idx + 1 < n and records[end_idx + 1].fault_status == status:
            end_idx += 1
        color = _FAULT_COLORS.get(status, "#94a3b8")
        t_start = t_rel[idx]
        t_end = t_rel[end_idx] if end_idx > idx else t_rel[idx] + 0.05
        label = status if status not in annotated_faults else None
        ax.axvspan(t_start, t_end, color=color, alpha=0.22, label=label)
        if status not in annotated_faults:
            annotated_faults.add(status)
            peak_res = max(residuals[idx : end_idx + 1])
            ax.annotate(
                status,
                xy=(t_start, peak_res),
                xytext=(0, 8),
                textcoords="offset points",
                fontsize=8,
                fontweight="bold",
                color=color,
            )
        idx = end_idx + 1

    ax.set_title("Observer Residual & Fault Isolation Timeline", fontsize=12, fontweight="bold")
    ax.set_xlabel("Elapsed Time (s)")
    ax.set_ylabel("Residual (°C)")
    ax.set_ylim(bottom=0.0)
    ax.grid(True, alpha=_GRID_ALPHA, linestyle="--")
    ax.legend(loc="best", frameon=True)
    _save_figure(fig, output_path)


def _plot_soft_sensors(
    records: Sequence[TelemetryRecord],
    t_rel: list[float],
    output_path: Path,
) -> None:
    """Generate Fig 3: Soft sensors T_h_hat (and T_h_true if present) and d_hat (W)."""
    fig = Figure(figsize=(_FIG_WIDTH_IN, _FIG_TALL_HEIGHT_IN), dpi=_EXPORT_DPI)
    ax_th = fig.add_subplot(2, 1, 1)
    ax_d = fig.add_subplot(2, 1, 2, sharex=ax_th)

    t_h_hat = [r.t_h_hat_c for r in records]
    ax_th.plot(t_rel, t_h_hat, label=r"Estimated Core $\hat{T}_h(t)$", color="#f97316", linewidth=1.6)

    true_pts = [(t, r.t_h_true_c) for t, r in zip(t_rel, records) if r.t_h_true_c is not None]
    if true_pts:
        t_true, y_true = zip(*true_pts)
        ax_th.plot(
            t_true,
            y_true,
            label=r"True Core $T_h^{\mathrm{true}}(t)$",
            color="#334155",
            linestyle="--",
            linewidth=1.4,
        )

    ax_th.set_title("Soft Sensors: Heater Core Temperature & Lumped Disturbance", fontsize=12, fontweight="bold")
    ax_th.set_ylabel("Heater Core (°C)")
    ax_th.grid(True, alpha=_GRID_ALPHA, linestyle="--")
    ax_th.legend(loc="best", frameon=True)

    d_hat = [r.d_hat_w for r in records]
    ax_d.plot(t_rel, d_hat, label=r"Disturbance $\hat{d}(t)$", color="#8b5cf6", linewidth=1.6)
    ax_d.axhline(0.0, color="#64748b", linestyle=":", linewidth=1.0)
    ax_d.set_xlabel("Elapsed Time (s)")
    ax_d.set_ylabel("Disturbance Power (W)")
    ax_d.grid(True, alpha=_GRID_ALPHA, linestyle="--")
    ax_d.legend(loc="best", frameon=True)

    _save_figure(fig, output_path)


def _plot_control_effort(
    records: Sequence[TelemetryRecord],
    t_rel: list[float],
    output_path: Path,
    *,
    fan_enabled: bool = True,
) -> None:
    """Generate Fig 4: Lamps/Heater PWM (%) (and Fan PWM % when fan_enabled)."""
    fig = Figure(figsize=(_FIG_WIDTH_IN, _FIG_HEIGHT_IN), dpi=_EXPORT_DPI)
    ax = fig.add_subplot(1, 1, 1)

    heater_pct = [(r.heater_pwm / _PWM_FULL_SCALE) * _PERCENT_SCALE for r in records]
    heater_label = "Heater PWM (%)" if fan_enabled else "Lamps PWM (%)"
    ax.step(t_rel, heater_pct, where="post", label=heater_label, color="#ef4444", linewidth=1.6)

    if fan_enabled:
        fan_pct = [(r.fan_pwm / _PWM_FULL_SCALE) * _PERCENT_SCALE for r in records]
        ax.step(t_rel, fan_pct, where="post", label="Fan PWM (%)", color="#06b6d4", linewidth=1.6)
        ax.set_title("Actuator Control Effort (PWM Duty %)", fontsize=12, fontweight="bold")
    else:
        ax.set_title("Lamps Control Effort (PWM Duty % — Passive Cooling)", fontsize=12, fontweight="bold")

    ax.set_xlabel("Elapsed Time (s)")
    ax.set_ylabel("Duty Cycle (%)")
    ax.set_ylim(-2.0, 105.0)
    ax.grid(True, alpha=_GRID_ALPHA, linestyle="--")
    ax.legend(loc="best", frameon=True)
    _save_figure(fig, output_path)


def _format_matrix_md(name: str, mat: Any) -> str:
    """Format a 1D/2D NumPy array as a clean aligned Markdown code block."""
    arr = np.asarray(mat, dtype=np.float64)
    formatted = np.array2string(arr, precision=6, suppress_small=False, floatmode="fixed")
    return f"**{name}** (`shape={arr.shape}`):\n```text\n{formatted}\n```\n"


def _write_model_summary_md(diagnostics: dict[str, Any], output_path: Path) -> None:
    """Write a report-ready Markdown summary of the active Digital Twin math model."""
    phys = diagnostics.get("physical", {})
    fopdt = diagnostics.get("fopdt", {})
    pid = diagnostics.get("pid", {})
    ts_s = float(diagnostics.get("ts_s", 0.1))
    fan_enabled = bool(diagnostics.get("fan_enabled", True))

    input_desc = (
        "input $u = [u_{\\text{heater}},\\; u_{\\text{fan}}]^T$"
        if fan_enabled
        else "lamp-only input $u_{\\text{lamps}} \\in [0, 255]$ (no cooling fan; passive cooling)"
    )
    cooling_param = (
        f"$\\kappa_f = {float(phys.get('kappa_f_w_per_k_pwm', 0.0)):.4f}\\text{{ W/(K}}\\cdot\\text{{PWM)}}$, "
        f"$b_f = {float(phys.get('b_f_c_per_s_pwm', 0.0)):.6f}\\text{{ °C/(s}}\\cdot\\text{{PWM)}}$, "
        if fan_enabled
        else "Cooling Fan: Disabled (passive heat loss $G_{a0}$ only), "
    )

    lines: list[str] = [
        "# Thermal Chamber Digital Twin — Mathematical Model Summary (Chapter 11)\n\n",
        f"Generated: {datetime.now().isoformat(timespec='seconds')}\n\n",
        "## 1. Governing State-Space & FOPDT Equations\n",
        f"- Deviation state vector: $\\tilde{{x}} = [T_h - T_{{\\text{{amb}}}},\\; T_a - T_{{\\text{{amb}}}},\\; d]^T$, {input_desc}, output $y = T_a - T_{{\\text{{amb}}}}$.\n",
        "- Continuous model: $\\dot{\\tilde{x}} = A\\tilde{x} + Bu$, discretized via exact ZOH at $T_s = "
        + f"{ts_s:.3f}"
        + "\\text{ s}$ with an external FIFO input delay buffer of $\\theta = "
        + f"{float(phys.get('theta_s', 0.0)):.2f}"
        + "\\text{ s}$.\n",
        "- Luenberger observer: $\\hat{\\tilde{x}}[k+1] = A_d \\hat{\\tilde{x}}[k] + B_d u_{\\text{delayed}}[k] + L(y[k] - C_d \\hat{\\tilde{x}}[k])$ (innovation gated on `is_fresh == 1`).\n",
        "- State-Feedback law: $u_h = -K_{\\text{sf}} \\hat{\\tilde{x}}_{[T_h, T_a]} + \\bar{N}(r - T_{\\text{amb}}) + k_d \\hat{d}$.\n",
        f"- FOPDT Transfer Function: $G(s) = \\frac{{{float(fopdt.get('k_c_per_pwm', 0.0)):.4f}\\,e^{{-{float(fopdt.get('theta_s', 0.0)):.2f}s}}}}{{{float(fopdt.get('tau_s', 1.0)):.2f}s + 1}}$ "
        + f"(Prediction Horizon: {float(fopdt.get('horizon_s', 18.0)):.1f} s).\n\n",
        "## 2. Physical Parameters & Controller Gains\n",
        f"- $C_h = {float(phys.get('c_h_j_per_k', 0.0)):.3f}\\text{{ J/K}}$, $C_a = {float(phys.get('c_a_j_per_k', 0.0)):.3f}\\text{{ J/K}}$, $G_{{ha}} = {float(phys.get('g_ha_w_per_k', 0.0)):.3f}\\text{{ W/K}}$, $G_{{a0}} = {float(phys.get('g_a0_w_per_k', 0.0)):.3f}\\text{{ W/K}}$\n",
        f"- $\\kappa_h = {float(phys.get('kappa_h_w_per_pwm', 0.0)):.4f}\\text{{ W/PWM}}$, {cooling_param}$T_{{\\text{{amb}}}} = {float(phys.get('t_amb_c', 25.0)):.2f}\\,^\\circ\\text{{C}}$\n",
        f"- Active PID Gains: $K_p = {float(pid.get('kp', 0.0)):.4f}$, $K_i = {float(pid.get('ki', 0.0)):.4f}$, $K_d = {float(pid.get('kd', 0.0)):.4f}$\n",
        f"- State-Feedback Gains: $\\bar{{N}} = {float(diagnostics.get('N_bar', 0.0)):.6f}$, $k_d = {float(diagnostics.get('k_d', 0.0)):.6f}$\n\n",
        "## 3. Observability & Stability Verification\n",
        f"- Observability Matrix: `rank(O) = {int(diagnostics.get('rank', 0))}`, `cond(O) = {float(diagnostics.get('cond', 0.0)):.3e}`\n",
        f"- Observer Pole Speed Multiplier: `{float(diagnostics.get('pole_speed_multiplier', 1.0)):.2f}x`\n",
        f"- Single-rate Observer Spectral Radius: `max|eig(Ad - L@Cd)| = {float(diagnostics.get('obs_max_eig', 0.0)):.6f} (< 1.0)`\n",
        f"- Multi-rate Observer Spectral Radius: `max|eig(Ad @ (Ad - L@Cd))| = {float(diagnostics.get('obs_max_eig_multirate', 0.0)):.6f} (< 1.0)`\n",
        f"- Closed-loop State-Feedback Spectral Radius: `max|eig(Ad2 - Bd2@K_sf)| = {float(diagnostics.get('cl_max_eig', 0.0)):.6f} (< 1.0)`\n\n",
        "## 4. State-Space & Gain Matrices\n",
    ]
    for key, label in (
        ("A", "Continuous A"),
        ("B", "Continuous B"),
        ("C", "Continuous C"),
        ("Ad", "Discrete Ad (ZOH)"),
        ("Bd", "Discrete Bd (ZOH)"),
        ("Cd", "Discrete Cd"),
        ("L", "Luenberger Observer Gain L"),
        ("K_sf", "State-Feedback Gain K_sf"),
    ):
        if key in diagnostics:
            lines.append(_format_matrix_md(label, diagnostics[key]))

    output_path.write_text("\n".join(lines), encoding="utf-8")


def export_report_package(
    records: list[TelemetryRecord],
    output_root: str | Path = "exports",
    diagnostics: dict[str, Any] | None = None,
) -> Path:
    """Export session telemetry CSV, 4x 300-DPI PNG figures, and optional model summary.

    Args:
        records: Non-empty sequence of immutable ``TelemetryRecord`` snapshots.
        output_root: Parent directory under which ``session_YYYYMMDD_HHMMSS_ffffff``
            will be created.
        diagnostics: Optional dictionary from ``DigitalTwinEngine.get_diagnostics()``;
            when provided, writes ``model_summary.md`` inside the session folder.

    Returns:
        Path to the newly created session report folder.

    Raises:
        ValueError: If ``records`` is empty.
    """
    if not records:
        raise ValueError("Cannot export report package: 'records' must not be empty.")

    root_path = Path(output_root)
    stamp = datetime.now().strftime("session_%Y%m%d_%H%M%S_%f")
    session_dir = root_path / stamp
    session_dir.mkdir(parents=True, exist_ok=True)

    t0 = records[0].timestamp_s
    t_rel = [r.timestamp_s - t0 for r in records]

    fan_enabled = (
        bool(diagnostics.get("fan_enabled", True))
        if diagnostics is not None
        else any(r.fan_pwm > 0 for r in records)
    )

    _write_csv(records, session_dir / "session_telemetry.csv")
    _plot_temperature_prediction(records, t_rel, session_dir / "fig1_temperature_prediction.png")
    _plot_residual_and_faults(records, t_rel, session_dir / "fig2_residual_and_faults.png")
    _plot_soft_sensors(records, t_rel, session_dir / "fig3_soft_sensors.png")
    _plot_control_effort(
        records,
        t_rel,
        session_dir / "fig4_control_effort.png",
        fan_enabled=fan_enabled,
    )
    if diagnostics is not None:
        _write_model_summary_md(diagnostics, session_dir / "model_summary.md")

    return session_dir
