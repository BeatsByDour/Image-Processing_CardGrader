"""
Aansturing van de rig: servo (kantelen van de kaartplaat) en LED's.

Backends
  dummy            print alleen de commando's (voor testen zonder hardware)
  serial:COM5      ESP32/Arduino via USB-serieel, firmware: firmware/rig_firmware.ino
  gpio:18          Raspberry Pi, servo op GPIO 18 (+ optioneel ',leds=17,27,22,23'), vereist gpiozero

Seriele protocol (regels tekst, afgesloten met \\n):
  PING                -> PONG rig 1
  MOVE <servohoek>    -> OK <hoek>           (na de beweging; ERR range buiten de veiligheidsgrenzen)
  LEDS <a> <b> <c> <d>-> OK                  (vier niveaus 0-255, in de volgorde van LED_NAMES)
  OFF                 -> OK                  (alle LED's uit)
  DETACH              -> OK                  (servo-pulsen stoppen: geen getril/gezoem tijdens de opname)
  SPEED <ms_per_deg>  -> OK                  (snelheid van de rustige beweging)

Snelle test aan de hardware:
  python rig.py --rig serial:COM5 --servo 90        servo naar 90 graden (zoek zo SERVO_FLAT_DEG)
  python rig.py --rig serial:COM5 --test            kantelreeks en alle LED's na elkaar
"""
import argparse
import time

import config as C


class RigError(RuntimeError):
    pass


def tilt_to_servo(tilt_deg):
    """Kantelhoek van de plaat (graden t.o.v. vlak) -> servohoek. Controleert de veiligheidsgrenzen."""
    servo = C.SERVO_FLAT_DEG + C.SERVO_SIGN * tilt_deg / C.SERVO_GEAR
    if not (C.SERVO_MIN_DEG <= servo <= C.SERVO_MAX_DEG):
        raise RigError(f"Kantelhoek {tilt_deg} graden -> servohoek {servo:.1f} valt buiten "
                       f"[{C.SERVO_MIN_DEG}, {C.SERVO_MAX_DEG}] (pas config.py aan als dat veilig is)")
    return servo


class Rig:
    """Basisklasse. Subklassen implementeren _move, _leds en _off."""
    name = "rig"

    def __init__(self):
        self.tilt_deg = None
        self.led_state = {n: 0 for n in C.LED_NAMES}

    # --- publieke API ---
    def tilt(self, deg, settle=None):
        """Kantelt de plaat naar 'deg' graden t.o.v. vlak en wacht tot alles stilstaat."""
        servo = tilt_to_servo(deg)
        self._move(servo)
        self.tilt_deg = deg
        time.sleep(C.RIG_SETTLE_S if settle is None else settle)

    def servo_raw(self, servo_deg):
        """Ruwe servohoek (voor het zoeken van SERVO_FLAT_DEG); ook buiten TILT-berekening, wel binnen de grenzen."""
        if not (C.SERVO_MIN_DEG <= servo_deg <= C.SERVO_MAX_DEG):
            raise RigError(f"servohoek {servo_deg} buiten [{C.SERVO_MIN_DEG}, {C.SERVO_MAX_DEG}]")
        self._move(servo_deg)

    def leds(self, levels, settle=None):
        """levels: dict {naam: 0-255}. Niet genoemde LED's gaan uit."""
        unknown = set(levels) - set(C.LED_NAMES)
        if unknown:
            raise RigError(f"Onbekende LED(s): {sorted(unknown)}; bekend: {C.LED_NAMES}")
        gain = getattr(C, "LED_GAIN", {})
        vals = [int(max(0, min(255, round(levels.get(n, 0) * gain.get(n, 1.0))))) for n in C.LED_NAMES]
        self._leds(vals)
        self.led_state = dict(zip(C.LED_NAMES, vals))
        time.sleep(C.LED_SETTLE_S if settle is None else settle)

    def leds_off(self, settle=0.0):
        self._off()
        self.led_state = {n: 0 for n in C.LED_NAMES}
        if settle:
            time.sleep(settle)

    def diffuse(self):
        self.leds({n: C.LED_DIFFUSE_LEVEL for n in C.LED_NAMES})

    def only(self, name):
        self.leds({name: C.LED_DIRECTIONAL_LEVEL})

    def release(self):
        """Servo ontspannen (geen pulsen meer): voorkomt getril tijdens het fotograferen."""

    def close(self):
        try:
            self.leds_off()
            self.release()
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # --- door subklassen ---
    def _move(self, servo_deg): raise NotImplementedError
    def _leds(self, vals): raise NotImplementedError
    def _off(self): raise NotImplementedError


class DummyRig(Rig):
    name = "dummy"

    def _move(self, servo_deg): print(f"[rig] servo -> {servo_deg:.1f} graden")
    def _leds(self, vals): print(f"[rig] leds {dict(zip(C.LED_NAMES, vals))}")
    def _off(self): print("[rig] leds uit")


class SerialRig(Rig):
    name = "serial"

    def __init__(self, port, baud=C.RIG_BAUD, boot_wait=2.5):
        super().__init__()
        try:
            import serial
        except ImportError as e:
            raise RigError("pyserial ontbreekt: pip install pyserial") from e
        self._serial_mod = serial
        self.ser = serial.Serial(port, baud, timeout=0.2)
        time.sleep(boot_wait)                # ESP32/Arduino resetten bij het openen van de poort
        self.ser.reset_input_buffer()
        reply = self._cmd("PING", timeout=2.0)
        if not reply.startswith("PONG"):
            raise RigError(f"Onverwacht antwoord op PING: {reply!r}")

    def _cmd(self, line, timeout=3.0):
        try:
            return self._cmd_raw(line, timeout)
        except self._serial_mod.SerialException as e:
            raise RigError(f"Verbinding met de rig verbroken ({e}). Zit de USB-kabel er nog in?") from e

    def _cmd_raw(self, line, timeout):
        self.ser.write((line + "\n").encode("ascii"))
        deadline = time.time() + timeout
        buf = b""
        while time.time() < deadline:
            chunk = self.ser.readline()
            if chunk:
                buf += chunk
                if buf.endswith(b"\n"):
                    text = buf.decode("ascii", "replace").strip()
                    if text.startswith("ERR"):
                        raise RigError(f"rig weigerde '{line}': {text}")
                    return text
        raise RigError(f"Geen antwoord van de rig op '{line}' binnen {timeout:.0f} s")

    def _move(self, servo_deg): self._cmd(f"MOVE {servo_deg:.1f}", timeout=8.0)
    def _leds(self, vals):
        vals = (list(vals) + [0, 0, 0, 0])[:4]          # firmware verwacht altijd 4 waarden
        self._cmd("LEDS " + " ".join(str(v) for v in vals))
    def _off(self): self._cmd("OFF")
    def release(self): self._cmd("DETACH")
    def set_speed(self, ms_per_deg): self._cmd(f"SPEED {int(ms_per_deg)}")

    def close(self):
        super().close()
        try:
            self.ser.close()
        except Exception:
            pass


class GpioRig(Rig):
    """Raspberry Pi: servo en (PWM-)LED's rechtstreeks op GPIO. Niet getest op hardware."""
    name = "gpio"

    def __init__(self, servo_pin, led_pins=()):
        super().__init__()
        try:
            from gpiozero import AngularServo, PWMLED
        except ImportError as e:
            raise RigError("gpiozero ontbreekt: pip install gpiozero (op de Raspberry Pi)") from e
        self.servo = AngularServo(servo_pin, min_angle=0, max_angle=180,
                                  min_pulse_width=0.0005, max_pulse_width=0.0025, initial_angle=None)
        if led_pins and len(led_pins) != len(C.LED_NAMES):
            raise RigError(f"{len(C.LED_NAMES)} LED-pinnen verwacht ({C.LED_NAMES}), kreeg {len(led_pins)}")
        self.led_objs = [PWMLED(p, frequency=1000) for p in led_pins]

    def _move(self, servo_deg):
        # rustige beweging: stappen van 1 graad
        cur = self.servo.angle if self.servo.angle is not None else servo_deg
        steps = max(1, int(abs(servo_deg - cur)))
        for i in range(1, steps + 1):
            self.servo.angle = cur + (servo_deg - cur) * i / steps
            time.sleep(0.015)

    def _leds(self, vals):
        for led, v in zip(self.led_objs, vals):
            led.value = v / 255.0

    def _off(self):
        for led in self.led_objs:
            led.off()

    def release(self):
        self.servo.angle = None             # pulsen stoppen

    def close(self):
        super().close()
        try:
            self.servo.close()
            for led in self.led_objs:
                led.close()
        except Exception:
            pass


def open_rig(spec):
    """'dummy' | 'serial:COM5' | 'gpio:18' | 'gpio:18,leds=17,27,22,23'  ->  Rig"""
    spec = (spec or "dummy").strip()
    kind, _, arg = spec.partition(":")
    kind = kind.lower()
    if kind in ("dummy", "none", ""):
        return DummyRig()
    if kind == "serial":
        if not arg:
            raise RigError("Gebruik serial:<poort>, bv. serial:COM5 of serial:/dev/ttyUSB0")
        return SerialRig(arg)
    if kind == "gpio":
        head, _, leds = arg.partition(",leds=")
        return GpioRig(int(head), tuple(int(x) for x in leds.split(",")) if leds else ())
    raise RigError(f"Onbekende rig '{spec}'")


def _selftest(rig):
    print("Kantelreeks:", C.TILT_ANGLES)
    for a in C.TILT_ANGLES:
        rig.tilt(a)
    rig.tilt(0)
    for n in C.LED_NAMES:
        rig.only(n)
        time.sleep(0.6)
    rig.diffuse()
    time.sleep(0.6)
    rig.leds_off()
    print("Test klaar.")


def main():
    ap = argparse.ArgumentParser(description="Test de servo en LED's van de rig")
    ap.add_argument("--rig", default="dummy", help="dummy | serial:COM5 | gpio:18")
    ap.add_argument("--servo", type=float, help="ruwe servohoek (graden) instellen")
    ap.add_argument("--tilt", type=float, help="kantelhoek (graden t.o.v. vlak) instellen")
    ap.add_argument("--led", help="naam van een LED aanzetten (left/right/top/bottom of 'all')")
    ap.add_argument("--test", action="store_true", help="volledige kantel- en LED-test")
    args = ap.parse_args()
    with open_rig(args.rig) as rig:
        if args.servo is not None:
            rig.servo_raw(args.servo)
        if args.tilt is not None:
            rig.tilt(args.tilt)
        if args.led:
            rig.diffuse() if args.led == "all" else rig.only(args.led)
        if args.test:
            _selftest(rig)
        if args.servo is not None or args.tilt is not None or args.led:
            input("Enter om te stoppen (LED's gaan uit en de servo wordt losgelaten)...")


if __name__ == "__main__":
    main()
