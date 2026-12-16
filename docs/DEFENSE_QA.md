# Oral Defense Q&A Guide (28 Questions Across 6 Subsystems)

Organized by subsystem so our 11-student team can assign 2 students per subsystem (plus 1 system integrator) for crisp oral defense.

---

## Subsystem 1: Physical Modeling & System Identification (Students 1–2)
1. **Q: Why did you choose a 2-state model ($T_h, T_a$) instead of a 1-state lumped model?**
   *A:* A resistive/halogen heater element has thermal mass $C_h$ separate from the chamber air $C_a$. A 1-state model misses the internal thermal lag between electrical power and air heating, which causes overshoot and prevents estimating the unmeasured heater core temperature $\hat{T}_h$.
2. **Q: Why is the disturbance $d$ modeled as $\dot{d} = 0$ (random walk) in $A$?**
   *A:* An augmented constant/step-disturbance state ($\dot{d} = 0$) gives the Luenberger observer integral-like action to absorb constant heat leaks (open door), ambient temperature drift, and steady-state parameter mismatch without steady-state bias.
3. **Q: How did you linearize the cooling fan input $u_f$, and what is the physical meaning of $b_f$?**
   *A:* Cooling power $- (G_{a0} + \kappa_f u_f)(T_a - T_{\text{amb}})$ is bilinear in $(u_f, T_a)$. Linearizing around $(T_{a,\text{nom}} = 50\,^\circ\text{C}, u_{f,\text{nom}} = 0)$ yields $b_f = \kappa_f (T_{a,\text{nom}} - T_{\text{amb}}) / C_a$, representing °C/s of cooling per unit fan PWM at nominal temperature.
4. **Q: Why did you handle dead time $\theta = 2.0\text{ s}$ with an external `deque` buffer instead of augmenting $A$ with 20 delay states?**
   *A:* Augmenting 20 delay states into $A$ creates a $23\times 23$ matrix with near-zero observability singular values, severely inflating $\kappa(\mathcal{O})$ and causing `place_poles` to amplify sensor noise. An external FIFO `deque` keeps $\mathcal{O}$ strictly $3\times 3$ ($\text{rank}=3, \kappa \approx 4.03 \times 10^4$).
5. **Q: How does `sys_id.py` obtain the 2-state parameters from open-loop step data?**
   *A:* It first fits FOPDT $(K, \tau, \theta)$ via nonlinear least squares, then applies a physics-based parameter-splitting rule ($G_{a0} = \kappa_h/K$, $C_{\text{tot}} = \tau G_{a0}$, $C_h = 0.2 C_{\text{tot}}, C_a = 0.8 C_{\text{tot}}$) as the initial guess for 2-state refinement, and validates on a held-out 40% PWM step (`NRMSE = 0.0033`, $R^2 = 0.99988$).

## Subsystem 2: State Observer & Soft Sensors (Students 3–4)
6. **Q: What does `rank(O) == 3` prove mathematically?**
   *A:* It proves the pair $(A_d, C_d)$ is completely observable, meaning all three states ($T_h, T_a, d$) can be uniquely reconstructed from past and present measurements of $T_a$ alone.
7. **Q: Why must observer poles be 3–6× faster than closed-loop poles, and what happens if they are too fast?**
   *A:* By the separation principle, observer estimation error must decay before the controller reacts to it. If poles are too slow, $\hat{d}$ lags disturbances; if too fast, $L$ amplifies 10-bit quantization noise (`0.25 °C` steps) into large $\hat{d}$ spikes.
8. **Q: Why did you verify both `eig(Ad - L @ Cd)` and `eig(Ad @ (Ad - L @ Cd))`?**
   *A:* Because 10-bit DS18B20 updates every `200 ms` while the loop runs at `100 ms`. Over one sensor period, the error evolves as $A_d(A_d - L C_d)$, so checking both guarantees Schur stability under multi-rate operation.
9. **Q: What are the two "soft sensors" in this project?**
   *A:* $\hat{T}_h$ (unmeasured internal heater core temperature in °C) and $\hat{d}$ (unmeasured external heat leak / power disturbance in Watts).
10. **Q: How does the observer behave when `is_fresh == 0`?**
    *A:* It runs **prediction-only** ($\tilde{x}[k+1] = A_d \tilde{x}[k] + B_d u_{\text{delayed}}[k]$) and skips the innovation term $L(y - C_d \hat{x})$, preventing held readings from distorting $\hat{d}$ or triggering false faults.

## Subsystem 3: PID, Predictive Overshoot & State-Feedback (Students 5–6)
11. **Q: How were the initial PID gains derived?**
    *A:* From the identified FOPDT model using IMC (Internal Model Control) tuning with $\tau_c = \theta_{\text{fopdt}}$, giving $K_p = 16.667$, $K_i = 0.6313$, $K_d = 27.5$.
12. **Q: Why use derivative-on-measurement with a low-pass filter and back-calculation anti-windup?**
    *A:* Derivative-on-measurement eliminates setpoint derivative kick; the 1st-order LPF ($\tau_d = 0.5\text{ s}$) attenuates high-frequency quantization steps; back-calculation (`Kb * (u_sat - u_raw)`) prevents integrator windup when PWM saturates at `255` or `0`.
13. **Q: How does Predictive Overshoot Prevention reduce overshoot from `2.24 °C` to `0.73 °C`?**
    *A:* Every 100 ms tick, the parallel FOPDT model rolls forward 18 s using buffered delayed commands. When predicted peak exceeds $r + 0.5\,^\circ\text{C}$, it smoothly lowers the effective setpoint $r_{\text{adj}}$ (rate-limited, with hysteresis) so the heater backs off before the dead-time energy wave arrives.
14. **Q: Derive the exact disturbance feedforward gain $k_d$ in your State-Feedback law.**
    *A:* In steady state with $d \neq 0$, both $u_{ss}$ and $\hat{T}_{h,ss}$ shift ($\Delta \hat{T}_h = -\hat{d}/G_{ha}$). Solving $\begin{bmatrix} A_{d2}-I & B_{d2} \\ C_{d2} & 0 \end{bmatrix} \begin{bmatrix} \Delta x_{ss} \\ \Delta u_{ss} \end{bmatrix} = \begin{bmatrix} -A_{d,[:2,2]} \\ 0 \end{bmatrix}$ gives $k_d = \Delta u_{ss} + K_{\text{sf}} \Delta x_{ss} = -(1/\kappa_h + K_1/G_{ha})$, achieving $< 10^{-6}\,^\circ\text{C}$ steady-state error under constant disturbances and ±15–20% mismatch.
15. **Q: How is bumpless transfer guaranteed when switching `PID <-> State-Feedback`?**
    *A:* Switching to PID aligns the integrator $I = u_{\text{prev}} - P - D$; switching to State-Feedback initializes an exponentially decaying offset $\Delta u_{\text{bump}} = u_{\text{prev}} - u_{\text{sf,raw}}$ ($\tau = 2\text{ s}$), keeping single-step jumps within `<= 15 PWM`.

## Subsystem 4: Fault Detection & Resilience (Students 7–8)
16. **Q: How do you distinguish a `DOOR_OPEN` heat leak from a disconnected or frozen sensor?**
    *A:* In `DOOR_OPEN`, $y$ is fresh, physically valid, and tracked by $\hat{y}$ ($|y - \hat{y}| < 2.5\,^\circ\text{C}$), while $\hat{d}_{\text{EMA}}$ drops below `-5.6 W`. In `UNPLUG_SENSOR`, $y \le -900\,^\circ\text{C}$; in `FREEZE_SENSOR`, fresh readings have near-zero variance while the FOPDT model predicts $\Delta \hat{y}_{\text{fopdt}} > 0.35\,^\circ\text{C}$ or $|y - \hat{y}| > 0.85\,^\circ\text{C}$.
17. **Q: Why must observer innovation be gated OFF during `FAIL-SAFE VIRTUAL MODE`?**
    *A:* If `-999.0 °C` or frozen values entered $L(y - C\hat{x})$, they would immediately corrupt $\hat{T}_h, \hat{T}_a, \hat{d}$ and cause wild actuator commands. Gating off innovation lets the open-loop twin predict safely while derating max heater to `128 PWM` for up to `30 s`.
18. **Q: What happens if a real sensor stays unplugged for >30 s and is then reconnected?**
    *A:* After 30 s, the virtual watchdog commands `(0, 255)` safe shutdown. Once `8` consecutive valid, fresh, unfrozen samples arrive, the engine exits virtual mode bumplessly and resumes closed-loop control.
19. **Q: Why didn't 10-bit quantization (`0.25 °C`) cause false alarms in your 10-minute test?**
    *A:* Freeze detection gates on `y_fopdt_delta` (smooth, unaffected by quantization chatter), and heat-leak detection uses a `0.55` EMA over fresh samples with `2`-sample debounce outside the quantization noise floor (`-5.6 W`).
20. **Q: What layers protect against thermal runaway?**
    *A:* (1) Software `T_max = 85 °C` hard cutoff `(0, 255)`, (2) MCU firmware local `T_max` cutoff + `1000 ms` serial watchdog, and (3) recommended physical series thermal fuse on the 12V heater rail.

## Subsystem 5: Real-Time Sync & Embedded Firmware (Students 9–10)
21. **Q: Why did you need `timeBeginPeriod(1)` on Windows?**
    *A:* Standard Windows `time.sleep()` has ~15.6 ms timer resolution, which would cause jitter/overruns on a 100 ms loop with a 2 ms spin tail. `timeBeginPeriod(1)` + `perf_counter()` spin-tail achieves `p99_jitter_ms ≈ 0.004–0.010 ms` and `0` overruns.
22. **Q: Why do you flush stale RX lines every 100 ms tick?**
    *A:* If the OS serial buffer accumulates multiple queued packets, reading only one line per tick adds artificial dead time. Draining all waiting bytes and keeping only the newest valid line guarantees zero queue lag.
23. **Q: How does `thermal_chamber.ino` avoid the 750 ms blocking trap of DS18B20?**
    *A:* It sets `setResolution(10)` (`187.5 ms` conversion) and `setWaitForConversion(false)`, requests conversion asynchronously, and polls `millis()` every `100 ms`, setting `is_fresh = 1` only when a new conversion completes.
24. **Q: Why does `fake_mcu.py` use `socket://127.0.0.1:<port>` instead of POSIX `pty`?**
    *A:* `pty` does not exist on Windows. PySerial's `serial.serial_for_url("socket://...")` runs the exact `SerialPlantIO` parsing/reconnect code identically on Windows and Ubuntu Linux.

## Subsystem 6: Dashboard, Export & System Integration (Student 11)
25. **Q: Why must control math NEVER run inside Dash callbacks?**
    *A:* Dash callbacks run on HTTP worker threads at 250 ms UI refresh rates and can be delayed by browser rendering. Decoupling the 100 ms `RealTimeControlLoop` thread via `threading.Lock` + immutable `TelemetryRecord` snapshots guarantees deterministic control timing.
26. **Q: Why run Dash with `debug=False, use_reloader=False`?**
    *A:* Werkzeug's reloader spawns a child process, which would start duplicate control threads and cause `SerialException` port-lock conflicts on `COMx`/`/dev/ttyUSB0`.
27. **Q: How do you prevent Plotly from resetting zoom/pan every 250 ms and Matplotlib from crashing in Dash callbacks?**
    *A:* Plotly figures set `uirevision="constant"`, and `report_exporter.py` uses pure OO Matplotlib (`Figure` + `FigureCanvasAgg`) instead of GUI backends like `TkAgg`.
28. **Q: How do you switch from Mock Mode to the real thermal chamber?**
    *A:* Change `"use_real_hardware": true` and set `"serial.port"` in `config.json` — zero Python code changes required.
