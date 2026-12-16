# Closed-Loop Thermal Chamber Digital Twin (Track B)

**Mechatronics Engineering — Control Systems Lab (Chapter 11: PID Control, State-Space Feedback & State Observers / Soft Sensors)**

A production-grade, real-time Closed-Loop Digital Twin for a benchtop Thermal Chamber featuring a Mock-First architecture, augmented 3-state Luenberger observer ($\hat{T}_h, \hat{T}_a, \hat{d}$), 18 s FOPDT Predictive Overshoot Prevention, State-Feedback with exact discrete disturbance cancellation, multi-rate MAX6675 Type-K thermocouple synchronization (`0.25 °C`, `250 ms`), lamp-only MOSFET PWM control (`2×12V/21W = 42W`, no cooling fan / passive cooling), fault isolation with Fail-Safe Virtual Sensor Mode, and a live Plotly Dash dashboard with 300-DPI report export.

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

### C. Physical Hardware (Arduino Uno + 2×21W Lamps MOSFET + MAX6675)
1. Flash `firmware/thermal_chamber.ino` using Arduino IDE / `arduino-cli` (**no external sensor libraries needed** — MAX6675 bit-banged SPI is built in).
2. Update `config.json`:
   - `"use_real_hardware": true`
   - **Windows:** `"port": "COM3"` (check Device Manager → Ports).
   - **Ubuntu Linux:** `"port": "/dev/ttyUSB0"` or `"/dev/ttyACM0"` (ensure user is in `dialout` group: `sudo usermod -aG dialout $USER`).
3. Launch `python app.py` (even if the USB cable is unplugged at boot, the UI starts cleanly in `LINK LOST` with safe `(0, 0)` lamp-off commands and auto-connects once plugged in).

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
- **MAX6675 + Type-K Thermocouple (`0.25 °C`, 250 ms polling):** `+5V` and `Common GND` from Arduino; `SCK -> D6`, `CS -> D5`, `SO -> D4` (per diagram Wire Key).
- **Lamps MOSFET (`Q1`, IRLZ44N, 2× 12V/21W parallel = 42 W, ~3.5 A):** Gate driven via `D9` (`220 Ω` series `R1` + `10 kΩ` pull-down `R2` to GND), Drain to lamp negative, Source to Common GND (use a heatsink on `Q1`; never route lamp current through a breadboard).
- **No Cooling Fan:** Cooling / heat reduction is handled by dimming or turning off the lamps (`heater_pwm -> 0`) with passive natural heat loss (`fan.enabled: false`).
- **Mandatory Physical Safety:** `F1 10 A` main fuse and **TF1 95 °C series thermal cutoff fuse** on the `+12V` lamp rail, independent of Arduino/PC software (`T_max = 85 °C` software cutoff).
