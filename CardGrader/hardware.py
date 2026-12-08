"""
Hardware: de rig (servo die de plaat kantelt + 4 LED's, via USB-serieel), de camera en de vensters op het scherm.

Seriele protocol met de firmware (firmware/rig_firmware.ino), regels tekst afgesloten met een newline:
  PING                -> PONG rig 1
  MOVE <servohoek>    -> OK <hoek>           (na de beweging; ERR range buiten de veiligheidsgrenzen)
  LEDS <a> <b> <c> <d>-> OK                  (vier niveaus 0-255, in de volgorde van LED_NAMES)
  OFF                 -> OK                  (alle LED's uit)
  DETACH              -> OK                  (servo-pulsen stoppen: geen getril/gezoem tijdens de opname)
  SPEED <ms_per_deg>  -> OK                  (snelheid van de rustige beweging)

Snelle test van de rig:
  python hardware.py --rig serial:COM9 --servo 90       servo naar 90 graden (zoek zo SERVO_FLAT_DEG)
  python hardware.py --rig serial:COM9 --test           kantelreeks en alle LED's na elkaar
"""
import argparse
import platform
import time

import cv2
import numpy as np


import config as C


# --------------------------------------------------------------------------------------------------------------
# Rig: servo + LED's
# --------------------------------------------------------------------------------------------------------------


class RigError(RuntimeError):
    pass


def tilt_to_servo(tilt_deg):
    """Kantelhoek van de plaat (graden t.o.v. vlak) -> servohoek. Controleert de veiligheidsgrenzen."""
    # TILT_OFFSET_DEG: plaat ligt bij de berekende vlakke stand nog niet waterpas -> alle hoeken mee verschuiven
    tilt_deg = tilt_deg + C.TILT_OFFSET_DEG
    servo = C.SERVO_FLAT_DEG + C.SERVO_SIGN * tilt_deg / C.SERVO_GEAR
    if not (C.SERVO_MIN_DEG <= servo <= C.SERVO_MAX_DEG):
        raise RigError(f"Kantelhoek {tilt_deg} graden -> servohoek {servo:.1f} valt buiten "
                       f"[{C.SERVO_MIN_DEG}, {C.SERVO_MAX_DEG}] (pas config.py aan als dat veilig is)")
    return servo


class Rig:
    """Rig via USB-serieel (ESP32/Arduino met firmware/rig_firmware.ino)."""

    def __init__(self, port, baud=C.RIG_BAUD, boot_wait=2.5):
        try:
            import serial
        except ImportError as e:
            raise RigError("pyserial ontbreekt: pip install pyserial") from e
        self._serial_mod = serial
        self.tilt_deg = None
        self.led_state = {n: 0 for n in C.LED_NAMES}
        self.ser = serial.Serial(port, baud, timeout=0.2)
        time.sleep(boot_wait)                # ESP32/Arduino resetten bij het openen van de poort
        self.ser.reset_input_buffer()
        reply = self._cmd("PING", timeout=2.0)
        if not reply.startswith("PONG"):
            raise RigError(f"Onverwacht antwoord op PING: {reply!r}")

    # --- publieke API ---
    def tilt(self, deg, settle=None):
        """Kantelt de plaat naar 'deg' graden t.o.v. vlak en wacht tot alles stilstaat."""
        servo = tilt_to_servo(deg)
        self._cmd(f"MOVE {servo:.1f}", timeout=8.0)
        self.tilt_deg = deg
        time.sleep(C.RIG_SETTLE_S if settle is None else settle)

    def servo_raw(self, servo_deg):
        """Ruwe servohoek (voor het zoeken van SERVO_FLAT_DEG); ook buiten TILT-berekening, wel binnen de grenzen."""
        if not (C.SERVO_MIN_DEG <= servo_deg <= C.SERVO_MAX_DEG):
            raise RigError(f"servohoek {servo_deg} buiten [{C.SERVO_MIN_DEG}, {C.SERVO_MAX_DEG}]")
        self._cmd(f"MOVE {servo_deg:.1f}", timeout=8.0)

    def leds(self, levels, settle=None):
        """levels: dict {naam: 0-255}. Niet genoemde LED's gaan uit."""
        unknown = set(levels) - set(C.LED_NAMES)
        if unknown:
            raise RigError(f"Onbekende LED(s): {sorted(unknown)}; bekend: {C.LED_NAMES}")
        vals = [int(max(0, min(255, round(levels.get(n, 0) * C.LED_GAIN.get(n, 1.0))))) for n in C.LED_NAMES]
        self._cmd("LEDS " + " ".join(str(v) for v in (vals + [0, 0, 0, 0])[:4]))   # firmware verwacht 4 waarden
        self.led_state = dict(zip(C.LED_NAMES, vals))
        time.sleep(C.LED_SETTLE_S if settle is None else settle)

    def leds_off(self, settle=0.0):
        self._cmd("OFF")
        self.led_state = {n: 0 for n in C.LED_NAMES}
        if settle:
            time.sleep(settle)

    def diffuse(self):
        self.leds({n: C.LED_DIFFUSE_LEVEL for n in C.LED_NAMES})

    def only(self, name):
        self.leds({name: C.LED_DIRECTIONAL_LEVEL})

    def release(self):
        """Servo ontspannen (geen pulsen meer): voorkomt getril tijdens het fotograferen."""
        self._cmd("DETACH")

    def close(self):
        try:
            self.leds_off()
            self.release()
        except Exception:
            pass
        try:
            self.ser.close()
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # --- seriele communicatie ---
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


def open_rig(spec):
    """'serial:COM9' of 'COM9' -> Rig"""
    port = (spec or "").strip()
    if port.lower().startswith("serial:"):
        port = port[7:]
    if not port:
        raise RigError("Geef de poort van de rig op, bv. --rig serial:COM9")
    return Rig(port)


# --------------------------------------------------------------------------------------------------------------
# Camera
# --------------------------------------------------------------------------------------------------------------


def open_camera(index, width=1920, height=1080, fps=30):
    """Opent de camera. MJPG is nodig voor 1080p30 over USB 2.0 (ruwe YUY2 haalt maar enkele fps).
    Op Windows is DirectShow het stabielst voor handmatige focus/belichting."""
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW if platform.system() == "Windows" else cv2.CAP_ANY)
    if not cap.isOpened():
        return None
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))     # VOOR resolutie instellen
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)                                   # geen oude frames in de wachtrij
    return cap


def apply_settings(cap, focus=None, exposure=None):
    """Probeert handmatige focus en belichting vast te zetten. Niet elke camera of driver
    ondersteunt dit via OpenCV; lees daarom altijd terug (print_camera_state)."""
    if focus is not None:
        cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
        cap.set(cv2.CAP_PROP_FOCUS, focus)
    if exposure is not None:
        for manual in (0.25, 1):                  # DirectShow gebruikt 0.25, V4L2 gebruikt 1 voor 'handmatig'
            cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, manual)
        cap.set(cv2.CAP_PROP_EXPOSURE, exposure)  # DirectShow: log2-waarde (bv. -6); V4L2: eenheden van 100 us


def print_camera_state(cap):
    fcc = int(cap.get(cv2.CAP_PROP_FOURCC))
    name = "".join(chr((fcc >> (8 * i)) & 0xFF) for i in range(4)) if fcc > 0 else "?"
    print(f"Camera: {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))} "
          f"@ {cap.get(cv2.CAP_PROP_FPS):.0f} fps, formaat {name}")
    def v(prop, unsupported=(-1.0,)):
        x = cap.get(prop)
        return "niet ondersteund" if x in unsupported else f"{x:g}"
    print(f"  autofocus={v(cv2.CAP_PROP_AUTOFOCUS)}  focus={v(cv2.CAP_PROP_FOCUS)}  "
          f"auto_exp={v(cv2.CAP_PROP_AUTO_EXPOSURE)}  exposure={cap.get(cv2.CAP_PROP_EXPOSURE):g}  "
          f"auto_wb={cap.get(cv2.CAP_PROP_AUTO_WB):g}  wb_temp={cap.get(cv2.CAP_PROP_WB_TEMPERATURE):g}")
    if cap.get(cv2.CAP_PROP_FOCUS) == -1.0:
        print("  -> De driver geeft focus niet door aan OpenCV: --focus werkt dan niet. Alleen Razer Synapse kan handmatig focussen.")


def sharpness(frame):
    """Scherpte: variantie van de Laplacian in het middengebied (60%) waar de kaart ligt.
    Een vlakke achtergrond zou de waarde anders omlaag trekken. Alleen relatief gebruiken (hoger = scherper)."""
    h, w = frame.shape[:2]
    roi = frame[int(0.2 * h):int(0.8 * h), int(0.2 * w):int(0.8 * w)]
    return float(cv2.Laplacian(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())


def settle_and_grab(read, max_wait=3.0, window=5, tol=0.08, discard=2):
    """Neemt een frame NA het stabiliseren van autofocus/belichting.
    read: functie die (ok, frame) geeft. Wacht tot de scherpte van de laatste `window` frames binnen `tol`
    (relatief) varieert, en retourneert dan het scherpste van die frames. Bij time-out het scherpste frame."""
    for _ in range(discard):
        read()                                           # verouderde frames uit de buffer
    recent, t0 = [], time.time()
    while time.time() - t0 < max_wait:
        ok, f = read()
        if not ok or f is None:
            continue
        recent.append((sharpness(f), f))
        recent = recent[-window:]
        if len(recent) == window:
            vals = np.array([v for v, _ in recent])
            if vals.mean() > 0 and (vals.max() - vals.min()) / vals.mean() < tol:
                break
    if not recent:
        return None
    return max(recent, key=lambda t: t[0])[1]


class Undistorter:
    """Past lenscorrectie toe (calibration.npz uit calibrateLens.py). De Kiyo heeft een brede lens (81,6 graden)
    met merkbare tonvormige vervorming; zonder correctie zijn de kaartranden licht gebogen."""

    def __init__(self, path):
        d = np.load(path)
        self.K, self.dist, self.size = d["K"], d["dist"], tuple(int(v) for v in d["size"])
        self._maps, self._shape = None, None

    def __call__(self, frame):
        h, w = frame.shape[:2]
        if self._shape != (w, h):
            sx, sy = w / self.size[0], h / self.size[1]
            K = self.K.copy(); K[0] *= sx; K[1] *= sy
            newK, _ = cv2.getOptimalNewCameraMatrix(K, self.dist, (w, h), 0)
            self._maps = cv2.initUndistortRectifyMap(K, self.dist, None, newK, (w, h), cv2.CV_16SC2)
            self._shape = (w, h)
        return cv2.remap(frame, self._maps[0], self._maps[1], cv2.INTER_LINEAR)


_ROT = {"cw": cv2.ROTATE_90_CLOCKWISE, "ccw": cv2.ROTATE_90_COUNTERCLOCKWISE, "180": cv2.ROTATE_180}


def rotate_frame(img, rot=None):
    """Camerabeeld rechtzetten volgens config.CAMERA_ROTATION ('none', 'cw', 'ccw' of '180')."""
    rot = C.CAMERA_ROTATION if rot is None else rot
    return cv2.rotate(img, _ROT[rot]) if rot in _ROT else img


# --------------------------------------------------------------------------------------------------------------
# Vensters
# --------------------------------------------------------------------------------------------------------------


_SCREEN = None


def screen_size():
    """Bruikbare schermgrootte in de pixels waarin OpenCV-vensters getekend worden."""
    global _SCREEN
    if _SCREEN is None:
        w, h = C.DISPLAY_MAX
        if not (w and h):
            try:
                import ctypes
                user32 = ctypes.windll.user32
                # zonder DPI-bewustzijn rapporteert Windows het geschaalde scherm, net zoals OpenCV-vensters
                # het gebruiken; zo past een venster dus echt op het scherm
                w, h = user32.GetSystemMetrics(0), user32.GetSystemMetrics(1)
            except Exception:
                w, h = 1600, 900
            h -= 120                              # taakbalk + titelbalk
            w -= 40
        _SCREEN = (int(w), int(h))
    return _SCREEN


def fit(img, frac=0.92):
    """Verkleint (nooit vergroot) zodat het beeld binnen frac van het scherm past."""
    sw, sh = screen_size()
    h, w = img.shape[:2]
    s = min(1.0, frac * sw / w, frac * sh / h)
    if s < 1.0:
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return img


def show_window(name, img, frac=0.92):
    """Toon een beeld passend op het scherm; het venster blijft met de muis vergrootbaar."""
    disp = fit(img, frac)
    cv2.namedWindow(name, cv2.WINDOW_NORMAL)
    cv2.imshow(name, disp)
    cv2.resizeWindow(name, disp.shape[1], disp.shape[0])


def draw_guide(view, rect, color=(0, 200, 255), t=4):
    """Hulpkader als hoekstukken (goed zichtbaar op licht en donker)."""
    x0, y0, x1, y1 = rect
    L = int(0.12 * (y1 - y0))
    for (x, y, dx, dy) in ((x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)):
        cv2.line(view, (x, y), (x + dx * L, y), color, t, cv2.LINE_AA)
        cv2.line(view, (x, y), (x, y + dy * L), color, t, cv2.LINE_AA)


def draw_hud(img, lines, bottom=False, scale=0.6):
    """Tekst op een donker, doorschijnend vlak met één lettertype (geen dubbele rand-/schaduwtekst)."""
    if not lines:
        return img
    font, th, pad = cv2.FONT_HERSHEY_SIMPLEX, 1, 8
    sizes = [cv2.getTextSize(t, font, scale, th)[0] for t in lines]
    lh = max(s[1] for s in sizes) + 10
    bw = max(s[0] for s in sizes) + 2 * pad
    bh = lh * len(lines) + pad
    h, w = img.shape[:2]
    y0 = h - bh if bottom else 0
    roi = img[y0:y0 + bh, 0:min(bw, w)]
    img[y0:y0 + bh, 0:min(bw, w)] = (roi * 0.35).astype(img.dtype)
    for i, t in enumerate(lines):
        cv2.putText(img, t, (pad, y0 + lh * (i + 1) - 2), font, scale, (255, 255, 255), th, cv2.LINE_AA)
    return img


def show_live(view, info, status=""):
    """Schaalt het beeld (x config.LIVE_SCALE, maar nooit groter dan het scherm) en tekent daarna pas de tekst
    (scherp, niet mee geschaald). De verhouding blijft altijd gelijk: geen uitgerekt beeld."""
    h, w = view.shape[:2]
    sw, sh = screen_size()
    base = min(1.0, 1280 / w, 0.75 * sw / w, 0.75 * sh / h)
    ds = min(base * C.LIVE_SCALE, 0.95 * sw / w, 0.95 * sh / h)
    if abs(ds - 1.0) > 1e-3:
        interp = cv2.INTER_AREA if ds < 1 else cv2.INTER_LINEAR
        disp = cv2.resize(view, None, fx=ds, fy=ds, interpolation=interp)
    else:
        disp = view.copy()
    draw_hud(disp, info)
    if status:
        draw_hud(disp, [status], bottom=True, scale=0.7)
    cv2.namedWindow("Card grader", cv2.WINDOW_AUTOSIZE)    # venster = exact de beeldgrootte (geen uitrekken)
    cv2.imshow("Card grader", disp)


# --------------------------------------------------------------------------------------------------------------
# Test van de rig vanaf de opdrachtregel
# --------------------------------------------------------------------------------------------------------------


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
    ap.add_argument("--rig", required=True, help="poort van de rig, bv. serial:COM9")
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
