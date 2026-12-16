# Closed-Loop Thermal Chamber Digital Twin (Track B)

**Mechatronics Engineering — Control Systems Lab (Chapter 11: PID Control, State-Space Feedback & State Observers / Soft Sensors)**

A production-grade, real-time Closed-Loop Digital Twin for a benchtop Thermal Chamber featuring a Mock-First architecture, augmented 3-state Luenberger observer ($\hat{T}_h, \hat{T}_a, \hat{d}$), 18 s FOPDT Predictive Overshoot Prevention, State-Feedback with exact discrete disturbance cancellation, multi-rate 10-bit DS18B20 synchronization, fault isolation with Fail-Safe Virtual Sensor Mode, and a live Plotly Dash dashboard with 300-DPI report export.

---

## 1. 1-Click Launch (`run.bat`) — Plug & Play

Double-click `run.bat` (or run from Command Prompt / PowerShell) for zero-configuration startup:

```bat
run.bat                 :: Auto-detect Arduino/ESP32 COM port via handshake, else Mock Mode + opens browser
run.bat --mock          :: Force Mock Plant Mode + opens browser
run.bat --calibrate     :: Detect MCU, confirm & run sys_id.py calibration, then launch Dashboard
run.bat --fake-mcu      :: Start fake_mcu.py (socket://) + Dashboard together for serial demo
run.bat --test          :: Run full automated pytest suite
run.bat --menu          :: Interactive 1-5 mode selector
```

Direct Python equivalents (`launcher.py` / `app.py`):
- `python launcher.py --auto --open-browser`
- `python app.py --mode mock` / `python app.py --mode real --port COM3` (`app.py` with no flags uses `config.json` unchanged).

---

## 2. Quick-Start Setup

```bash
# Python 3.10+ (verified on Python 3.12.10)
pip install -r requirements.txt

# Run the full automated verification suite (38 tests)
pytest tests/ -v -s
```

---

## 2. Running Modes

### A. Mock-First Mode (Zero Physical Hardware)
1. Ensure `"use_real_hardware": false` in `config.json`.
2. Launch the dashboard:
   ```bash
   python app.py
   ```
3. Open `http://127.0.0.1:8050` in your browser. Use the UI to switch between `PLAIN_PID`, `PREDICTIVE_PID`, and `STATE_FEEDBACK`, tune observer poles, inject faults (`Door Open`, `Unplug Sensor`, `Freeze Sensor`, `Heat Spike`), and export CSV + 300-DPI PNG report packages (`exports/`).

### B. Emulated Serial Hardware (`fake_mcu.py` over `socket://`)
Tests the **exact** `SerialPlantIO` code path cross-platform (Windows & Linux) without physical USB hardware:
1. Terminal 1 — Start the TCP MCU emulator:
   ```bash
   python fake_mcu.py --port 5555
   ```
2. Set `"use_real_hardware": true` and `"serial": { "port": "socket://127.0.0.1:5555", ... }` in `config.json`.
3. Terminal 2 — Launch the dashboard:
   ```bash
   python app.py
   ```

### C. Physical Hardware (Arduino Uno/Mega or ESP32)
1. Flash `firmware/thermal_chamber.ino` using Arduino IDE / `arduino-cli` (`OneWire` + `DallasTemperature` libraries).
2. Update `config.json`:
   - `"use_real_hardware": true`
   - **Windows:** `"port": "COM3"` (check Device Manager → Ports).
   - **Ubuntu Linux:** `"port": "/dev/ttyUSB0"` or `"/dev/ttyACM0"` (ensure user is in `dialout` group: `sudo usermod -aG dialout $USER`).
3. Launch `python app.py` (even if the USB cable is unplugged at boot, the UI starts cleanly in `LINK LOST` with safe `(0, 255)` commands and auto-connects once plugged in).

---

## 3. System Identification (`sys_id.py`)

```bash
# Identify & validate on Mock plant (dry run without overwriting config.json)
python sys_id.py --mock --no-write-config

# Identify from real MCU or fake_mcu.py and update config.json
python sys_id.py --port COM3          # or /dev/ttyUSB0 or socket://127.0.0.1:5555

# Re-fit from a previously logged CSV
python sys_id.py --from-csv path/to/step_log.csv
```

---

## 4. Wiring & Safety Summary (`firmware/thermal_chamber.ino`)
- **DS18B20 (10-bit non-blocking, 187.5 ms):** Data pin (`D2` Uno / `GPIO 4` ESP32) with `4.7 kΩ` pull-up to `3.3V`/`5V`.
- **Heater MOSFET:** Logic-level N-channel MOSFET (e.g., IRLZ44N) on `D9` (Uno) / `GPIO 16` (ESP32) with `220 Ω` gate resistor + `10 kΩ` pull-down.
- **Cooling Fan MOSFET:** Logic-level MOSFET on `D10` (Uno) / `GPIO 17` (ESP32) with **1N4007/1N5819 flyback diode** across fan terminals.
- **Mandatory Physical Safety:** Install a **series thermal fuse** (e.g., `90–95 °C` cutoff) on the 12V heater rail independent of software/MCU control.
