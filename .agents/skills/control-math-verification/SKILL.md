---
name: control-math-verification
description: Mandatory post-edit verification checklist for state-space discretization, observability, Luenberger observer poles, controller stability, anti-windup, and bumpless transfer.
---

# Control Math Verification Checklist

Run these checks after ANY modification to `twin_engine.py`, `sys_id.py`, `mock_plant.py`, or model parameters in `config.json`:

1. **Exact ZOH Discretization (`Ts = 0.1 s`):**
   - Verify `(Ad, Bd, Cd, Dd, _)` is computed via `scipy.signal.cont2discrete((A, B, C, D), Ts, method="zoh")`.
   - Confirm no Euler approximation is used for the observer or state-feedback design matrices.

2. **Observability Rank & Conditioning:**
   - Compute `O = np.vstack([Cd, Cd @ Ad, Cd @ Ad @ Ad])`.
   - Assert `np.linalg.matrix_rank(O) == 3`. Fail loudly (`RuntimeError` / `ValueError`) if `rank < 3`.
   - Log and inspect `np.linalg.cond(O)`; ensure no delay-state augmentation was introduced.

3. **Luenberger Observer Stability & Speed-Noise Tradeoff:**
   - Compute `L` via `scipy.signal.place_poles(Ad.T, Cd.T, desired_disc_poles).gain_matrix.T`.
   - Assert BOTH `np.max(np.abs(np.linalg.eigvals(Ad - L @ Cd))) < 1.0` AND multi-rate `np.max(np.abs(np.linalg.eigvals(Ad @ (Ad - L @ Cd)))) < 1.0` across `[pole_speed_min, pole_speed_max]`.
   - Verify observer continuous-equivalent poles are 3–6x faster than dominant closed-loop poles.

4. **Multi-Rate Innovation Gating:**
   - Verify `is_fresh == 1` executes prediction + correction (`+ L @ (y - Cd @ x_hat)`).
   - Verify `is_fresh == 0` OR `FAIL-SAFE VIRTUAL MODE` executes prediction-only (zero innovation update).

5. **Closed-Loop Controller & Anti-Windup:**
   - State-Feedback: verify `max(abs(eig(Ad2 - Bd2 @ K_sf))) < 1.0`, exact `N_bar`, and exact disturbance cancellation `k_d`.
   - PID: verify derivative-on-measurement with 1st-order LPF, back-calculation anti-windup (`Kb * (u_sat - u_raw)`), and `[0, 255]` clamp.
   - Predictive Overshoot: verify horizon rollout uses buffered delayed inputs and demonstrably lowers peak overshoot vs Plain PID on the `25 -> 55 °C` step test.

6. **Bumpless Transfer:**
   - Verify `PID <-> State-Feedback` and `Normal <-> Fail-Safe Virtual Mode` transitions exhibit zero single-step actuator spikes exceeding the configured bound in `pytest`.
