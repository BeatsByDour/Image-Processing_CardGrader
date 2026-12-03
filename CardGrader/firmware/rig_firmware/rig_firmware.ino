/*
  Rig-firmware: servo (kantelplaat) + 4 LED's, aangestuurd via USB-serieel vanaf de PC.
  Past bij rig.py (SerialRig). Getest voor: ESP32 (Arduino-ESP32 core 2.x en 3.x) en Arduino Uno/Nano.

  Bibliotheken:
    ESP32          -> "ESP32Servo" (Bibliotheekbeheer)
    Arduino Uno/Nano -> "Servo" (zit er standaard bij)

  Bedrading:
    - Servo-signaal op SERVO_PIN. Voed de servo NIET uit de USB/3V3 van het bord: gebruik een aparte 5 V-voeding
      (>= 1 A) en verbind de massa's met elkaar.
    - Elke LED(groep) via een logic-level MOSFET (bv. IRLZ44N of AO3400) op LED_PINS[i]; poort naar GND via 10k.
      Volgorde = LED_NAMES in config.py: left, right, top, bottom (kant van de kaart zoals in de camerabeeld).

  Protocol (115200 baud, regels eindigen op \n):
    PING                -> PONG rig 1
    MOVE <hoek>         -> OK <hoek>        | ERR range
    LEDS <a> <b> <c> <d>-> OK               (0-255 per LED)
    OFF                 -> OK
    DETACH              -> OK               (servo-pulsen stoppen)
    SPEED <ms_per_deg>  -> OK               (rustige beweging; standaard 15 ms per graad)
*/
#if defined(ESP32)
  #include <ESP32Servo.h>
  #else
  #include <Servo.h>
#endif
// ---------------- instellingen ----------------
#if defined(ESP32)
  const int SERVO_PIN = 18;
  const int LED_PINS[4] = {25, 26, 27, 14};
#else
  const int SERVO_PIN = 9;
  const int LED_PINS[4] = { 3,4,5, 6};          // PWM-pinnen op Uno/Nano
#endif
const float SERVO_MIN_DEG   = 40;                 // gelijk houden aan config.py
const float SERVO_MAX_DEG   = 140;
const float SERVO_START_DEG = 90;                 // plaat horizontaal bij het opstarten
const unsigned long SETTLE_MS = 200;              // extra wachttijd na de beweging
// ----------------------------------------------

Servo servo;
float currentDeg = SERVO_START_DEG;
unsigned long msPerDeg = 15;
bool servoAttached = false;

#if defined(ESP32) && (ESP_ARDUINO_VERSION_MAJOR < 3)
  // Arduino-ESP32 2.x heeft geen analogWrite: gebruik LEDC-kanalen (20 kHz, 8 bit)
  void ledSetup(int i) { ledcSetup(i, 20000, 8); ledcAttachPin(LED_PINS[i], i); ledcWrite(i, 0); }
  void ledWrite(int i, int v) { ledcWrite(i, v); }
#elif defined(ESP32)
  void ledSetup(int i) { pinMode(LED_PINS[i], OUTPUT); analogWriteFrequency(LED_PINS[i], 20000); analogWrite(LED_PINS[i], 0); }
  void ledWrite(int i, int v) { analogWrite(LED_PINS[i], v); }
#else
  void ledSetup(int i) { pinMode(LED_PINS[i], OUTPUT); analogWrite(LED_PINS[i], 0); }
  void ledWrite(int i, int v) { analogWrite(LED_PINS[i], v); }
#endif

void moveTo(float target) {
  if (!servoAttached) {
    servo.attach(SERVO_PIN, 500, 2500);
    servo.write((int)(currentDeg + 0.5f));        // eerst naar de bekende stand, dan rustig verder
    servoAttached = true;
    delay(150);
  }
  int dir = (target >= currentDeg) ? 1 : -1;
  while ((dir > 0 && currentDeg < target) || (dir < 0 && currentDeg > target)) {
    currentDeg += dir;
    if ((dir > 0 && currentDeg > target) || (dir < 0 && currentDeg < target)) currentDeg = target;
    servo.write((int)(currentDeg + 0.5f));
    delay(msPerDeg);
  }
  delay(SETTLE_MS);
}

void handleLine(char *line) {
  char *cmd = strtok(line, " ");
  if (!cmd) return;

  if (!strcmp(cmd, "PING")) {
    Serial.println("PONG rig 1");
  } else if (!strcmp(cmd, "MOVE")) {
    char *a = strtok(NULL, " ");
    if (!a) { Serial.println("ERR args"); return; }
    float t = atof(a);
    if (t < SERVO_MIN_DEG || t > SERVO_MAX_DEG) { Serial.println("ERR range"); return; }
    moveTo(t);
    Serial.print("OK "); Serial.println(currentDeg, 1);
  } else if (!strcmp(cmd, "LEDS")) {
    int v[4];
    for (int i = 0; i < 4; i++) {
      char *a = strtok(NULL, " ");
      if (!a) { Serial.println("ERR args"); return; }
      v[i] = constrain(atoi(a), 0, 255);
    }
    for (int i = 0; i < 4; i++) ledWrite(i, v[i]);
    Serial.println("OK");
  } else if (!strcmp(cmd, "OFF")) {
    for (int i = 0; i < 4; i++) ledWrite(i, 0);
    Serial.println("OK");
  } else if (!strcmp(cmd, "DETACH")) {
    if (servoAttached) { servo.detach(); servoAttached = false; }
    Serial.println("OK");
  } else if (!strcmp(cmd, "SPEED")) {
    char *a = strtok(NULL, " ");
    if (!a) { Serial.println("ERR args"); return; }
    msPerDeg = (unsigned long)constrain(atoi(a), 2, 100);
    Serial.println("OK");
  } else {
    Serial.println("ERR cmd");
  }
}

void setup() {
  Serial.begin(115200);
  for (int i = 0; i < 4; i++) ledSetup(i);
}

void loop() {
  static char buf[64];
  static uint8_t n = 0;
  while (Serial.available()) {
    char c = (char)Serial.read();
    if (c == '\r') continue;
    if (c == '\n') {
      buf[n] = 0;
      if (n > 0) handleLine(buf);
      n = 0;
    } else if (n < sizeof(buf) - 1) {
      buf[n++] = c;
    } else {
      n = 0;                                      // te lange regel: weggooien
    }
  }
}
