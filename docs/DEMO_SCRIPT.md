# 2-Minute Live Lab Demo Script

**Pre-Demo Checklist (30 s before):**
- Run `python app.py` (Mock Mode, `"use_real_hardware": false`, or `fake_mcu.py` + `"use_real_hardware": true`).
- Open `http://127.0.0.1:8050` in browser; confirm `NORMAL` badge and `Loop Latency < 1 ms`, `p99 Jitter < 0.1 ms`, `0` overruns.

---

## Timeline (0:00 – 2:00)

### 0:00 – 0:25 | Modeling, Real-Time Sync & Predictive Overshoot (Rubric: Modeling + Controller)
- Point to the **Main Overlay Plot**: chamber starts at `25 °C` targeting `55 °C`.
- Highlight the **dashed 18 s Predictive Horizon** curve and `OVERSHOOT PREDICTED` badge as $r_{\text{adj}}(t)$ dynamically pulls back to prevent overshoot (`0.73 °C` vs `2.24 °C` Plain PID).
- Point to **Telemetry Cards**: $\hat{T}_h$ (unmeasured heater core soft sensor leading $T_a$) and `p99 Jitter` (`< 1 ms`, `Sync Health 100%`).

### 0:25 – 0:55 | Bumpless Mode Switch & Disturbance Rejection (Rubric: Observer + Controller)
- Toggle **Controller Mode** from `PREDICTIVE_PID` to `STATE_FEEDBACK` — point out smooth heater PWM (no spike, bumpless transfer).
- Click **`Door Open`** fault button (`-10 W` heat leak):
  - Within `< 1.5 s`, status flips to **`HEAT LEAK DETECTED`**.
  - Point to $\hat{d}$ card dropping to `~ -10 W` and heater PWM automatically boosting via $k_d \hat{d}$ feedforward to hold `55.0 °C`.
- Click **`Clear Faults`**.

### 0:55 – 1:30 | Sensor Failure & Fail-Safe Virtual Mode (Rubric: Fault Resilience)
- Click **`Unplug Sensor`** (`-999.0 °C` sentinel):
  - Status immediately switches to **`FAIL-SAFE VIRTUAL MODE`**.
  - Point out that $\hat{y}$ stays smooth at `55 °C` (observer innovation gated OFF so `-999.0` cannot poison $\hat{x}$) and heater ceiling derates to `50%` (`128 PWM`).
- Click **`Clear Faults`** — show bumpless recovery back to `NORMAL` after 8 valid fresh samples.

### 1:30 – 2:00 | Live SysID & Report Export (Rubric: SysID + Report)
- Click **`Export Report Package`** — show the confirmation banner with the timestamped `exports/session_.../` path containing `session_telemetry.csv` and 4× 300-DPI PNG plots.
- Mention `pytest tests/ -v -s` (`31 passed`, `NRMSE = 0.0033` on `sys_id.py`, and single-flag hardware switch `use_real_hardware: true`).
