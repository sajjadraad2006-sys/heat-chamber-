---
name: serial-contract
description: Strict MCU-to-PC and PC-to-MCU wire protocol, timeouts, stale-buffer flushing, safe-PWM fallback, and cross-platform fake_mcu.py verification procedure.
---

# Serial Contract & Embedded I/O Protocol

## 1. Wire Protocol (`115200` baud, 8N1, ASCII `\n`-terminated)
- **MCU -> PC (every 100 ms):**
  `<temp_c>,<is_fresh>\n`
  - Examples:
    - `36.45,1\n` (newly completed sensor conversion)
    - `36.45,0\n` (held reading while conversion is in progress; do NOT treat as freeze fault)
    - `-999.0,0\n` (hardware sensor disconnect / fault sentinel)
- **PC -> MCU (every 100 ms):**
  `<heater_pwm>,<fan_pwm>\n`
  - Both integers clamped to `[0, 255]`, e.g., `180,0\n`.

## 2. Parsing, Stale Flushing & Timing Rules
- Every 100 ms control tick, flush/drain all waiting RX lines and retain **only the newest valid packet** so serial buffering never introduces artificial dead time.
- Track `rx_jitter_ms`, `missed_packets`, `late_packets`, and `malformed_packets` to compute `sync_health_pct` in `[0.0, 100.0]`.
- Reject non-finite values (`NaN`, `Inf`), wrong field counts, or non-binary `is_fresh` (`not in (0, 1)`), incrementing `malformed_packets` without crashing the loop.

## 3. Link-Loss & Watchdog Safety
- **PC Side:** If no valid packet arrives within `link_loss_timeout_ms`, transition link state to `LINK LOST`, attempt safe PWM command (`heater=0, fan=safe_fan_pwm`), keep UI alive, and trigger auto-reconnect in background without blocking the control deadline.
- **MCU Side:** If no valid `<heater_pwm>,<fan_pwm>\n` command is received within `mcu_watchdog_timeout_ms`, immediately force `heater_pwm = 0` (and safe fan state) until communication resumes.
- **Hardware Safety Cutoff:** Firmware enforces `T >= T_max` or sensor disconnect -> `heater_pwm = 0` locally regardless of PC commands.

## 4. Cross-Platform Verification (`fake_mcu.py`)
- Never use POSIX-only `pty`. Always use `serial.serial_for_url("socket://127.0.0.1:<port>", ...)` (TCP localhost server in `fake_mcu.py`) so tests run identically on Windows and Ubuntu Linux.
- Verify: (1) normal multi-rate `is_fresh` cadence, (2) fault injection (unplug `-999.0`, freeze, heat leak), and (3) mid-run socket drop + auto-reconnect recovery.
