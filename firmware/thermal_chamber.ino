/*
 * Thermal Chamber Digital Twin — Real-Time Non-Blocking MCU Firmware
 * ============================================================================
 * Target MCUs:
 *   - Arduino Uno / Mega (AVR, 5V logic, analogWrite PWM)
 *   - ESP32 (Arduino-ESP32 Core 2.x and Core 3.x LEDC PWM)
 *
 * Pin Map:
 *   +------------------------+--------------------+--------------------+
 *   | Signal                 | Arduino Uno / Mega | ESP32              |
 *   +------------------------+--------------------+--------------------+
 *   | DS18B20 1-Wire Data    | D2                 | GPIO 4             |
 *   | Heater MOSFET Gate PWM | D9  (OC1A)         | GPIO 16            |
 *   | Fan MOSFET Gate PWM    | D10 (OC1B)         | GPIO 17            |
 *   +------------------------+--------------------+--------------------+
 *
 * Hardware Wiring & Safety Notes:
 *   1. DS18B20 Temperature Sensor (10-bit resolution, 0.25 C, ~187.5 ms conv):
 *      - Connect VDD to 3.3V (ESP32) or 5V (Uno/Mega), GND to common GND.
 *      - Place a 4.7 kOhm pull-up resistor between DQ (Data) and VDD.
 *   2. Logic-Level N-Channel MOSFET Low-Side Drivers (Heater & Fan):
 *      - Use logic-level MOSFETs (e.g., IRLZ44N, IRLB8721) rated for 12V load.
 *      - Place a 100-220 Ohm series resistor on each MOSFET gate to limit
 *        inrush current from MCU GPIO pins.
 *      - Place a 10 kOhm pull-down resistor from each MOSFET gate to GND so
 *        both heater and fan remain OFF during MCU reset/bootloader floating.
 *      - Tie 12V power supply GND solidly to MCU GND (star ground).
 *   3. Flyback / Freewheeling Diode (Inductive Cooling Fan Protection):
 *      - Wire a fast Schottky/rectifier flyback diode (e.g., 1N5819 or 1N4007)
 *        in reverse-parallel across the 12V DC fan terminals (cathode to +12V,
 *        anode to MOSFET drain) to clamp inductive turn-off voltage spikes.
 *   4. Independent Physical Thermal Fuse (Mandatory Hardware Fail-Safe):
 *      - Wire a one-shot physical thermal cutoff fuse (e.g., 95 C - 105 C,
 *        rated >= 10 A) directly in SERIES with the 12V resistive heater load.
 *        This protects against welded MOSFETs, MCU lockups, or software faults.
 *
 * Serial Wire Contract (115200 baud, 8N1, ASCII '\n'-terminated):
 *   - MCU -> PC (every 100 ms): <temp_c>,<is_fresh>\n
 *       Example: "36.45,1\n" (new conversion), "36.45,0\n" (held), "-999.0,0\n" (fault)
 *   - PC -> MCU (every 100 ms): <heater_pwm>,<fan_pwm>\n  (integers 0..255)
 * ============================================================================
 */

#include <Arduino.h>
#include <OneWire.h>
#include <DallasTemperature.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

// ---------------------------------------------------------------------------
// Platform Pin & PWM Configuration
// ---------------------------------------------------------------------------
#ifdef ESP32
  #if __has_include(<esp_arduino_version.h>)
    #include <esp_arduino_version.h>
  #endif
  #ifndef ESP_ARDUINO_VERSION_MAJOR
    #define ESP_ARDUINO_VERSION_MAJOR 2
  #endif

  static const uint8_t DS18B20_PIN = 4;
  static const uint8_t HEATER_PIN  = 16;
  static const uint8_t FAN_PIN     = 17;

  static const uint32_t PWM_FREQ_HZ  = 1000;
  static const uint8_t  PWM_RES_BITS = 8;
  static const uint8_t  HEATER_LEDC_CH = 0;
  static const uint8_t  FAN_LEDC_CH    = 1;
#else
  static const uint8_t DS18B20_PIN = 2;
  static const uint8_t HEATER_PIN  = 9;
  static const uint8_t FAN_PIN     = 10;
#endif

// ---------------------------------------------------------------------------
// Protocol & Safety Constants (aligned with config.json)
// ---------------------------------------------------------------------------
static const unsigned long SERIAL_BAUD          = 115200UL;
static const unsigned long CONTROL_PERIOD_MS    = 100UL;
static const unsigned long DS18B20_CONV_MS      = 188UL;   // 10-bit max 187.5 ms
static const unsigned long WATCHDOG_TIMEOUT_MS  = 1000UL;
static const uint8_t       DS18B20_RES_BITS     = 10;
static const float         T_MAX_C              = 85.0f;
static const uint8_t       SAFE_HEATER_PWM      = 0;
static const uint8_t       SAFE_FAN_PWM         = 255;
static const size_t        RX_BUF_LEN           = 48;

// ---------------------------------------------------------------------------
// Global State
// ---------------------------------------------------------------------------
OneWire oneWire(DS18B20_PIN);
DallasTemperature sensors(&oneWire);

static unsigned long lastTickMs       = 0;
static unsigned long convStartMs      = 0;
static unsigned long lastCmdMs        = 0;

static bool  convInProgress           = false;
static bool  sensorValid              = false;
static bool  freshPending             = false;
static float lastValidTempC           = 25.0f;

static uint8_t cmdHeaterPwm           = 0;
static uint8_t cmdFanPwm              = 0;

static char   rxBuf[RX_BUF_LEN];
static size_t rxLen                   = 0;

// ---------------------------------------------------------------------------
// Hardware PWM Abstraction
// ---------------------------------------------------------------------------
static void initPwmChannels() {
#ifdef ESP32
  #if ESP_ARDUINO_VERSION_MAJOR >= 3
    ledcAttach(HEATER_PIN, PWM_FREQ_HZ, PWM_RES_BITS);
    ledcAttach(FAN_PIN, PWM_FREQ_HZ, PWM_RES_BITS);
  #else
    ledcSetup(HEATER_LEDC_CH, PWM_FREQ_HZ, PWM_RES_BITS);
    ledcAttachPin(HEATER_PIN, HEATER_LEDC_CH);
    ledcSetup(FAN_LEDC_CH, PWM_FREQ_HZ, PWM_RES_BITS);
    ledcAttachPin(FAN_PIN, FAN_LEDC_CH);
  #endif
#else
  pinMode(HEATER_PIN, OUTPUT);
  pinMode(FAN_PIN, OUTPUT);
#endif
}

static void writeActuators(uint8_t heaterPwm, uint8_t fanPwm) {
#ifdef ESP32
  #if ESP_ARDUINO_VERSION_MAJOR >= 3
    ledcWrite(HEATER_PIN, heaterPwm);
    ledcWrite(FAN_PIN, fanPwm);
  #else
    ledcWrite(HEATER_LEDC_CH, heaterPwm);
    ledcWrite(FAN_LEDC_CH, fanPwm);
  #endif
#else
  analogWrite(HEATER_PIN, heaterPwm);
  analogWrite(FAN_PIN, fanPwm);
#endif
}

static uint8_t clampPwm(long val) {
  if (val < 0L) return 0;
  if (val > 255L) return 255;
  return static_cast<uint8_t>(val);
}

// ---------------------------------------------------------------------------
// Non-Blocking Serial Line Parser: "<heater_pwm>,<fan_pwm>\n"
// ---------------------------------------------------------------------------
static void processSerialLine(char* line) {
  char* comma = strchr(line, ',');
  if (comma == nullptr) {
    return;
  }
  *comma = '\0';
  const char* hStr = line;
  const char* fStr = comma + 1;

  char* hEnd = nullptr;
  char* fEnd = nullptr;
  long hVal = strtol(hStr, &hEnd, 10);
  long fVal = strtol(fStr, &fEnd, 10);

  if (hEnd == hStr || fEnd == fStr) {
    return;
  }
  while (*hEnd == ' ' || *hEnd == '\r') hEnd++;
  while (*fEnd == ' ' || *fEnd == '\r') fEnd++;
  if (*hEnd != '\0' || *fEnd != '\0') {
    return;
  }

  cmdHeaterPwm = clampPwm(hVal);
  cmdFanPwm    = clampPwm(fVal);
  lastCmdMs    = millis();
}

static void pollSerialCommands() {
  while (Serial.available() > 0) {
    char c = static_cast<char>(Serial.read());
    if (c == '\r') {
      continue;
    }
    if (c == '\n') {
      rxBuf[rxLen] = '\0';
      if (rxLen > 0) {
        processSerialLine(rxBuf);
      }
      rxLen = 0;
    } else if (rxLen < (RX_BUF_LEN - 1)) {
      rxBuf[rxLen++] = c;
    } else {
      // Line overflow: discard malformed line and wait for next '\n'
      rxLen = 0;
    }
  }
}

// ---------------------------------------------------------------------------
// Non-Blocking 10-Bit DS18B20 Conversion State Machine (~187.5 ms)
// ---------------------------------------------------------------------------
static void pollTemperatureSensor(unsigned long nowMs) {
  if (!convInProgress) {
    sensors.requestTemperatures();
    convStartMs    = nowMs;
    convInProgress = true;
    return;
  }

  if ((nowMs - convStartMs) >= DS18B20_CONV_MS) {
    float tempC = sensors.getTempCByIndex(0);
    if (tempC == DEVICE_DISCONNECTED_C || isnan(tempC) || isinf(tempC)) {
      sensorValid  = false;
      freshPending = false;
    } else {
      lastValidTempC = tempC;
      sensorValid    = true;
      freshPending   = true;
    }

    // Immediately trigger next asynchronous 10-bit conversion
    sensors.requestTemperatures();
    convStartMs    = nowMs;
    convInProgress = true;
  }
}

// ---------------------------------------------------------------------------
// Local Watchdog & Hardware T_max Cutoff
// ---------------------------------------------------------------------------
static void applySafeActuators(unsigned long nowMs) {
  bool watchdogExpired = (nowMs - lastCmdMs) > WATCHDOG_TIMEOUT_MS;
  bool overTemp        = sensorValid && (lastValidTempC >= T_MAX_C);

  if (watchdogExpired || overTemp || !sensorValid) {
    writeActuators(SAFE_HEATER_PWM, SAFE_FAN_PWM);
  } else {
    writeActuators(cmdHeaterPwm, cmdFanPwm);
  }
}

// ---------------------------------------------------------------------------
// Arduino Setup & Main Loop
// ---------------------------------------------------------------------------
void setup() {
  initPwmChannels();
  writeActuators(SAFE_HEATER_PWM, 0);

  Serial.begin(SERIAL_BAUD);

  sensors.begin();
  sensors.setResolution(DS18B20_RES_BITS);
  sensors.setWaitForConversion(false);

  unsigned long nowMs = millis();
  lastTickMs = nowMs;
  lastCmdMs  = nowMs;

  sensors.requestTemperatures();
  convStartMs    = nowMs;
  convInProgress = true;
}

void loop() {
  unsigned long nowMs = millis();

  pollSerialCommands();
  pollTemperatureSensor(nowMs);
  applySafeActuators(nowMs);

  if ((nowMs - lastTickMs) >= CONTROL_PERIOD_MS) {
    lastTickMs += CONTROL_PERIOD_MS;
    if ((nowMs - lastTickMs) >= (2UL * CONTROL_PERIOD_MS)) {
      lastTickMs = nowMs;
    }

    if (!sensorValid) {
      Serial.println(F("-999.0,0"));
    } else {
      uint8_t isFresh = freshPending ? 1 : 0;
      freshPending = false;
      Serial.print(lastValidTempC, 2);
      Serial.print(',');
      Serial.println(isFresh);
    }
  }
}
