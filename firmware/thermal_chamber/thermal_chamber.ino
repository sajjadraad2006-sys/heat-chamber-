/*
 * Thermal Chamber Digital Twin — Real-Time Non-Blocking MCU Firmware
 * ============================================================================
 * Target Hardware (matches wiring diagram):
 *   - MCU: Arduino Uno (ATmega328P, USB-powered, 115200 baud serial)
 *   - Lamps Actuator: 2x 12V / 21W parallel lamps (42 W total, ~3.5 A)
 *       driven via 1x IRLZ44N logic-level N-MOSFET (Q1), low-side switch:
 *       * D9 (OC1A PWM) -> R1 (220 Ohm) -> Q1 Gate, with R2 (10 kOhm) pull-down to GND
 *       * F1 10 A main fuse + TF1 95 C series thermal cutoff fuse on +12V lamp rail
 *       * NO cooling fan (passive natural cooling when lamps PWM is reduced/off)
 *   - Temperature Sensor: Type-K Thermocouple + MAX6675 (bit-banged read-only SPI)
 *       * +5V & Common GND from Arduino
 *       * SCK -> D6, CS -> D5, SO -> D4  (per Diagram Wire Key)
 *       * Note: Diagram graphic visually shifts pins near D10/D4/D3/D2, whereas the
 *         Wire Key explicitly specifies D9 (Q1 PWM), D6 (SCK), D5 (CS), D4 (SO).
 *         If you wired to D10/D4/D3/D2 instead, edit the 4 pin constants below.
 *
 * MAX6675 Conversion & Fault Timing:
 *   - 12-bit resolution: 0.25 C/LSB (0 .. 1023.75 C)
 *   - Max conversion time: 220 ms while CS is HIGH. Pulling CS LOW aborts an
 *     active conversion, so we sample MAX6675 every 250 ms while still emitting
 *     <temp_c>,<is_fresh>\n at the exact 100 ms control cadence.
 *   - Bit D2 (0x0004) == 1 indicates open/disconnected Type-K thermocouple.
 *   - Bit D1 (0x0002) == 1 or raw == 0xFFFF indicates missing/faulty MAX6675.
 *
 * Serial Wire Contract (115200 baud, 8N1, ASCII '\n'-terminated):
 *   - MCU -> PC (every 100 ms): <temp_c>,<is_fresh>\n
 *       Example: "36.50,1\n" (new conversion), "36.50,0\n" (held), "-999.0,0\n" (fault)
 *   - PC -> MCU (every 100 ms): <lamps_pwm>,<fan_pwm>\n  (or <lamps_pwm>\n)
 *       Lamps PWM clamped to 0..255; fan field ignored (no fan hardware).
 * ============================================================================
 */

#include <Arduino.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

// ---------------------------------------------------------------------------
// Platform Pin & PWM Configuration (Wire Key: D9=Lamps, D6=SCK, D5=CS, D4=SO)
// ---------------------------------------------------------------------------
#ifdef ESP32
  #if __has_include(<esp_arduino_version.h>)
    #include <esp_arduino_version.h>
  #endif
  #ifndef ESP_ARDUINO_VERSION_MAJOR
    #define ESP_ARDUINO_VERSION_MAJOR 2
  #endif

  static const uint8_t LAMPS_PIN       = 16;
  static const uint8_t MAX6675_SCK_PIN = 18;
  static const uint8_t MAX6675_CS_PIN  = 5;
  static const uint8_t MAX6675_SO_PIN  = 19;

  static const uint32_t PWM_FREQ_HZ    = 1000;
  static const uint8_t  PWM_RES_BITS   = 8;
  static const uint8_t  LAMPS_LEDC_CH  = 0;
#else
  static const uint8_t LAMPS_PIN       = 9;   // D9 (OC1A PWM) -> 220 Ohm -> Q1 Gate
  static const uint8_t MAX6675_SCK_PIN = 6;   // D6 -> MAX6675 SCK
  static const uint8_t MAX6675_CS_PIN  = 5;   // D5 -> MAX6675 CS
  static const uint8_t MAX6675_SO_PIN  = 4;   // D4 -> MAX6675 SO
#endif

// ---------------------------------------------------------------------------
// Protocol & Safety Constants (aligned with config.json)
// ---------------------------------------------------------------------------
static const unsigned long SERIAL_BAUD         = 115200UL;
static const unsigned long CONTROL_PERIOD_MS   = 100UL;
static const unsigned long MAX6675_CONV_MS     = 250UL;   // MAX6675 max conversion is 220 ms
static const unsigned long WATCHDOG_TIMEOUT_MS = 1000UL;
static const float         T_MAX_C             = 85.0f;   // Software cutoff 10 C below 95 C fuse TF1
static const uint8_t       SAFE_LAMPS_PWM      = 0;
static const size_t        RX_BUF_LEN          = 48;

// ---------------------------------------------------------------------------
// Global State
// ---------------------------------------------------------------------------
static unsigned long lastTickMs       = 0;
static unsigned long lastSampleMs     = 0;
static unsigned long lastCmdMs        = 0;

static bool  sensorValid              = false;
static bool  freshPending             = false;
static float lastValidTempC           = 25.0f;

static uint8_t cmdLampsPwm            = 0;

static char   rxBuf[RX_BUF_LEN];
static size_t rxLen                   = 0;

// ---------------------------------------------------------------------------
// Hardware PWM Abstraction (Lamps MOSFET Q1 Only)
// ---------------------------------------------------------------------------
static void initPwmChannel() {
#ifdef ESP32
  #if ESP_ARDUINO_VERSION_MAJOR >= 3
    ledcAttach(LAMPS_PIN, PWM_FREQ_HZ, PWM_RES_BITS);
  #else
    ledcSetup(LAMPS_LEDC_CH, PWM_FREQ_HZ, PWM_RES_BITS);
    ledcAttachPin(LAMPS_PIN, LAMPS_LEDC_CH);
  #endif
#else
  pinMode(LAMPS_PIN, OUTPUT);
#endif
}

static void writeLampsPwm(uint8_t lampsPwm) {
#ifdef ESP32
  #if ESP_ARDUINO_VERSION_MAJOR >= 3
    ledcWrite(LAMPS_PIN, lampsPwm);
  #else
    ledcWrite(LAMPS_LEDC_CH, lampsPwm);
  #endif
#else
  analogWrite(LAMPS_PIN, lampsPwm);
#endif
}

static uint8_t clampPwm(long val) {
  if (val < 0L) return 0;
  if (val > 255L) return 255;
  return static_cast<uint8_t>(val);
}

// ---------------------------------------------------------------------------
// MAX6675 Type-K Thermocouple Bit-Banged SPI Driver (Zero External Libraries)
// ---------------------------------------------------------------------------
static void initMax6675() {
  pinMode(MAX6675_CS_PIN, OUTPUT);
  digitalWrite(MAX6675_CS_PIN, HIGH);
  pinMode(MAX6675_SCK_PIN, OUTPUT);
  digitalWrite(MAX6675_SCK_PIN, LOW);
  // INPUT_PULLUP pulls SO high (0xFFFF) if the MAX6675 module is disconnected.
  pinMode(MAX6675_SO_PIN, INPUT_PULLUP);
}

static bool readMax6675(float& outTempC) {
  digitalWrite(MAX6675_CS_PIN, LOW);
  delayMicroseconds(2);

  uint16_t raw = 0;
  for (int8_t i = 15; i >= 0; --i) {
    digitalWrite(MAX6675_SCK_PIN, LOW);
    delayMicroseconds(2);
    if (digitalRead(MAX6675_SO_PIN)) {
      raw |= (static_cast<uint16_t>(1U) << i);
    }
    digitalWrite(MAX6675_SCK_PIN, HIGH);
    delayMicroseconds(2);
  }

  digitalWrite(MAX6675_SCK_PIN, LOW);
  digitalWrite(MAX6675_CS_PIN, HIGH);  // Rising edge starts next 170-220 ms conversion

  // D2 (0x0004): open thermocouple; D1 (0x0002): must be 0 per MAX6675 datasheet;
  // 0xFFFF: module unplugged/unpowered.
  if (raw == 0xFFFFU || (raw & 0x0004U) != 0U || (raw & 0x0002U) != 0U) {
    return false;
  }

  uint16_t counts = (raw >> 3) & 0x0FFFU;
  float tempC = static_cast<float>(counts) * 0.25f;
  if (!isfinite(tempC)) {
    return false;
  }
  outTempC = tempC;
  return true;
}

// ---------------------------------------------------------------------------
// Non-Blocking Serial Line Parser: "<lamps_pwm>,<fan_pwm>\n" or "<lamps_pwm>\n"
// ---------------------------------------------------------------------------
static void processSerialLine(char* line) {
  char* comma = strchr(line, ',');
  long hVal = 0;

  if (comma == nullptr) {
    char* hEnd = nullptr;
    hVal = strtol(line, &hEnd, 10);
    if (hEnd == line) {
      return;
    }
    while (*hEnd == ' ' || *hEnd == '\r') hEnd++;
    if (*hEnd != '\0') {
      return;
    }
  } else {
    *comma = '\0';
    const char* hStr = line;
    const char* fStr = comma + 1;

    char* hEnd = nullptr;
    char* fEnd = nullptr;
    hVal = strtol(hStr, &hEnd, 10);
    (void)strtol(fStr, &fEnd, 10);

    if (hEnd == hStr || fEnd == fStr) {
      return;
    }
    while (*hEnd == ' ' || *hEnd == '\r') hEnd++;
    while (*fEnd == ' ' || *fEnd == '\r') fEnd++;
    if (*hEnd != '\0' || *fEnd != '\0') {
      return;
    }
  }

  cmdLampsPwm = clampPwm(hVal);
  lastCmdMs   = millis();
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
// Non-Blocking MAX6675 Conversion Polling (>= 250 ms between CS reads)
// ---------------------------------------------------------------------------
static void pollTemperatureSensor(unsigned long nowMs) {
  if ((nowMs - lastSampleMs) >= MAX6675_CONV_MS) {
    lastSampleMs = nowMs;
    float tempC = 0.0f;
    if (readMax6675(tempC)) {
      lastValidTempC = tempC;
      sensorValid    = true;
      freshPending   = true;
    } else {
      sensorValid  = false;
      freshPending = false;
    }
  }
}

// ---------------------------------------------------------------------------
// Local Watchdog & Hardware T_max Cutoff
// ---------------------------------------------------------------------------
static void applySafeActuators(unsigned long nowMs) {
  bool watchdogExpired = (nowMs - lastCmdMs) > WATCHDOG_TIMEOUT_MS;
  bool overTemp        = sensorValid && (lastValidTempC >= T_MAX_C);

  if (watchdogExpired || overTemp || !sensorValid) {
    writeLampsPwm(SAFE_LAMPS_PWM);
  } else {
    writeLampsPwm(cmdLampsPwm);
  }
}

// ---------------------------------------------------------------------------
// Arduino Setup & Main Loop
// ---------------------------------------------------------------------------
void setup() {
  initPwmChannel();
  writeLampsPwm(SAFE_LAMPS_PWM);

  initMax6675();
  Serial.begin(SERIAL_BAUD);

  // Allow one initial MAX6675 conversion (250 ms) with lamps OFF so first packet is ready
  delay(MAX6675_CONV_MS);
  float initTempC = 0.0f;
  if (readMax6675(initTempC)) {
    lastValidTempC = initTempC;
    sensorValid    = true;
    freshPending   = true;
  }

  unsigned long nowMs = millis();
  lastTickMs   = nowMs;
  lastSampleMs = nowMs;
  lastCmdMs    = nowMs;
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
