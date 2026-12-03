"""
Live camera-test voor de card grader (laptopwebcam of externe camera).

Toetsen in het venster:
  SPATIE  foto nemen en analyseren (wacht tot autofocus/belichting stabiel is)
  m       handmatig 4 hoeken aanklikken op de laatste foto (als de automatische detectie faalt)
  f / F   handmatige focus - / + (alleen met --focus)
  q / Esc afsluiten

Voorbeelden (Razer Kiyo, Windows):
  python camera.py --list                     zoek welke camera-index de Kiyo is
  python camera.py --cam 1                    standaard: 1920x1080 @ 30 fps, MJPG
  python camera.py --cam 1 --focus 40 --exposure -6 --wb 4500
  python camera.py --cam 1 --calib calibration.npz     met lenscorrectie (zie calibrate_lens.py)
"""
import argparse
import os
import platform
import threading
import time
from datetime import datetime

import cv2
import numpy as np

import preprocessing as P
from config import CARD_W, CARD_H, FLATNESS_WARN
from main import analyze

CAPTURE_DIR = "captures"
LIVE_MAX_SIDE = 640           # live detectie op verkleind beeld (sneller)


def sharpness(frame):
    """Scherpte: variantie van de Laplacian in het middengebied (60%) waar de kaart ligt.
    Een vlakke achtergrond zou de waarde anders omlaag trekken. Alleen relatief gebruiken (hoger = scherper)."""
    h, w = frame.shape[:2]
    roi = frame[int(0.2 * h):int(0.8 * h), int(0.2 * w):int(0.8 * w)]
    return float(cv2.Laplacian(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())


def sharpest(frames):
    """Kies de scherpste van een paar opeenvolgende frames (webcams hebben bewegingsonscherpte/focus-jacht)."""
    return max(frames, key=sharpness)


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


def show(view, info, status=""):
    """Verkleint het beeld naar venstergrootte en tekent daarna pas de tekst (scherp, niet mee geschaald)."""
    h, w = view.shape[:2]
    try:
        import display
        sw, sh = display.screen_size()
        ds = min(1.0, 1280 / w, 0.75 * sw / w, 0.75 * sh / h)
    except Exception:
        ds = min(1.0, 1280 / w)
    disp = cv2.resize(view, None, fx=ds, fy=ds, interpolation=cv2.INTER_AREA) if ds < 1 else view.copy()
    draw_hud(disp, info)
    if status:
        draw_hud(disp, [status], bottom=True, scale=0.7)
    cv2.imshow("Card grader", disp)


def guide_rect(w, h, height_frac=0.8):
    """Hulpkader met kaartverhouding, midden in beeld."""
    ch = int(h * height_frac)
    cw = int(ch * CARD_W / CARD_H)
    x0, y0 = (w - cw) // 2, (h - ch) // 2
    return x0, y0, x0 + cw, y0 + ch


class LiveDetector(threading.Thread):
    """Draait de kaartdetectie op de achtergrond zodat het live beeld vloeiend blijft."""

    def __init__(self):
        super().__init__(daemon=True)
        self._frame = None
        self._lock = threading.Lock()
        self.result = None                      # (hoekpunten in oorspronkelijke frame-coördinaten, confidence, flatness)
        self._halt = threading.Event()

    def submit(self, frame):
        with self._lock:
            self._frame = frame

    def stop(self):
        self._halt.set()

    def run(self):
        while not self._halt.is_set():
            with self._lock:
                frame, self._frame = self._frame, None
            if frame is None:
                time.sleep(0.03)
                continue
            s = min(1.0, LIVE_MAX_SIDE / max(frame.shape[:2]))
            small = cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else frame
            try:
                pts, conf, _ = P.find_corners(small)
                self.result = (pts / s, float(conf), float(P.LAST_INFO.get("flatness", 0.0)))
            except Exception:
                self.result = None


# ---------------------------------------------------------------- camera-instellingen (Razer Kiyo e.d.)
def open_camera(index, width, height, fps=30, backend="auto", fourcc="MJPG"):
    """Opent de camera. MJPG is nodig voor 1080p30 over USB 2.0 (ruwe YUY2 haalt maar enkele fps).
    Op Windows is DirectShow meestal het stabielst voor handmatige focus/belichting."""
    apis = {"auto": cv2.CAP_DSHOW if platform.system() == "Windows" else cv2.CAP_ANY,
            "dshow": getattr(cv2, "CAP_DSHOW", cv2.CAP_ANY), "msmf": getattr(cv2, "CAP_MSMF", cv2.CAP_ANY),
            "v4l2": getattr(cv2, "CAP_V4L2", cv2.CAP_ANY), "any": cv2.CAP_ANY}
    cap = cv2.VideoCapture(index, apis[backend])
    if not cap.isOpened():
        return None
    if fourcc:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))     # VOOR resolutie instellen
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)                                   # geen oude frames in de wachtrij
    return cap


def apply_settings(cap, focus=None, exposure=None, wb=None):
    """Probeert handmatige focus / belichting / witbalans vast te zetten. Niet elke camera of driver
    ondersteunt dit via OpenCV; lees daarom altijd terug (print_camera_state)."""
    if focus is not None:
        cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
        cap.set(cv2.CAP_PROP_FOCUS, focus)
    if exposure is not None:
        for manual in (0.25, 1):                  # DirectShow gebruikt 0.25, V4L2 gebruikt 1 voor 'handmatig'
            cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, manual)
        cap.set(cv2.CAP_PROP_EXPOSURE, exposure)  # DirectShow: log2-waarde (bv. -6); V4L2: eenheden van 100 us
    if wb is not None:
        cap.set(cv2.CAP_PROP_AUTO_WB, 0)
        cap.set(cv2.CAP_PROP_WB_TEMPERATURE, wb)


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


def camera_names():
    """Camera-namen in DirectShow-volgorde (zelfde volgorde als OpenCV-indexen met --backend dshow).
    Vereist 'pip install pygrabber' (alleen Windows). Zonder pygrabber: lege lijst."""
    try:
        from pygrabber.dshow_graph import FilterGraph
        return list(FilterGraph().get_input_devices())
    except Exception:
        return []


def resolve_camera_index(name, names):
    """Zoekt de eerste camera waarvan de naam 'name' bevat (hoofdletterongevoelig). Retourneert index of None."""
    for i, n in enumerate(names):
        if name.lower() in n.lower():
            return i
    return None


def list_cameras(backend="auto", max_index=6, preview=True):
    """Toont welke camera-indexen werken, met naam (indien pygrabber) en een voorbeeldbeeld per camera,
    zodat je de Kiyo kunt herkennen (de ingebouwde laptopcamera is meestal index 0)."""
    names = camera_names()
    if names:
        print("Gevonden camera's:", ", ".join(f"{i}={n}" for i, n in enumerate(names)))
    else:
        print("(Geen namen beschikbaar; installeer 'pip install pygrabber' om namen te zien.)")
    for i in range(max_index):
        cap = open_camera(i, 1920, 1080, backend=backend)
        if cap is None:
            continue
        ok, frame = cap.read()
        for _ in range(5):                      # laat de belichting even opstarten
            ok, frame = cap.read()
        if ok:
            label = names[i] if i < len(names) else "?"
            print(f"index {i}: {frame.shape[1]}x{frame.shape[0]}  {label}")
            if preview:
                v = cv2.resize(frame, None, fx=0.4, fy=0.4)
                cv2.putText(v, f"--cam {i}  {label}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                cv2.imshow(f"camera {i}", v)
                cv2.waitKey(1500)
        cap.release()
    cv2.destroyAllWindows()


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
    """Past lenscorrectie toe (calibration.npz uit calibrate_lens.py). De Kiyo heeft een brede lens (81,6 graden)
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


def capture_and_analyze(frame, manual=False):
    """Slaat het frame op en draait de volledige analyse. Retourneert (report, pad)."""
    os.makedirs(CAPTURE_DIR, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(CAPTURE_DIR, f"card_{stamp}.jpg")
    cv2.imwrite(path, frame, [cv2.IMWRITE_JPEG_QUALITY, 98])
    return analyze(front_path=path, out_prefix=f"card_{stamp}"), path


def result_panel(report, summary_path):
    """Samenvattingsbeeld + scores naast elkaar."""
    summ = cv2.imread(summary_path)
    panel = np.full((summ.shape[0], 420, 3), 30, np.uint8)
    lines = [("Resultaat (schatting)", 0.8, (255, 255, 255))]
    sc = report["scores_0_10"]
    lines += [(f"Centrering   {sc['centering']}/10", 0.7, (200, 255, 200)),
              (f"  L/R {report['centering']['lr_ratio']} / {round(100 - report['centering']['lr_ratio'], 1)}"
               f"   T/B {report['centering']['tb_ratio']} / {round(100 - report['centering']['tb_ratio'], 1)}", 0.55, (200, 200, 200)),
              (f"Witte randen {sc['white_edges']}/10", 0.7, (200, 255, 200))]
    if report["white_edges"].get("reliable") is False:
        lines.append(("  ! lichte achtergrond: onbetrouwbaar", 0.55, (80, 160, 255)))
    if report.get("geometry") and not report["geometry"]["flat_ok"]:
        lines.append(("  ! kaart niet plat: minder betrouwbaar", 0.55, (80, 160, 255)))
    lines.append(("Krassen: geen glare-foto's", 0.6, (180, 180, 180)))
    lines.append((f"TOTAAL {report['overall_0_10']}/10", 0.9, (255, 255, 255)))
    y = 40
    for text, scale, color in lines:
        cv2.putText(panel, text, (15, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)
        y += int(46 * max(scale, 0.6))
    return np.hstack([summ, panel])


def main():
    ap = argparse.ArgumentParser(description="Live card grader met webcam (o.a. Razer Kiyo)")
    ap.add_argument("--cam", type=int, default=None, help="camera-index (zie --list); 0 is meestal de laptopcamera")
    ap.add_argument("--name", default=None, help="zoek de camera op naam, bv. --name kiyo (vereist pygrabber)")
    ap.add_argument("--list", action="store_true", help="toon werkende camera-indexen en stop")
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--backend", default="auto", choices=["auto", "dshow", "msmf", "v4l2", "any"])
    ap.add_argument("--fourcc", default="MJPG")
    ap.add_argument("--focus", type=float, default=None, help="handmatige focuswaarde (autofocus uit)")
    ap.add_argument("--exposure", type=float, default=None, help="handmatige belichting (Windows meestal -4..-8)")
    ap.add_argument("--wb", type=float, default=None, help="vaste witbalans in Kelvin, bv. 4500")
    ap.add_argument("--calib", default=None, help="calibration.npz voor lenscorrectie")
    args = ap.parse_args()

    if args.list:
        list_cameras(args.backend)
        return

    cam = args.cam
    if args.name:
        cam = resolve_camera_index(args.name, camera_names())
        if cam is None:
            raise SystemExit(f"Geen camera met '{args.name}' in de naam gevonden. Gevonden: {camera_names() or 'onbekend (pip install pygrabber)'}")
    if cam is None:
        cam = 0
        print("Let op: geen --cam of --name opgegeven; ik gebruik camera 0 (vaak de ingebouwde laptopcamera). "
              "Draai 'python camera.py --list' om de Kiyo te vinden.")
    cap = open_camera(cam, args.width, args.height, args.fps, args.backend, args.fourcc)
    if cap is None:
        raise SystemExit(f"Camera {cam} kon niet geopend worden (probeer --list of een andere --backend).")
    print(f"Gebruikte camera-index: {cam}" + (f" ({camera_names()[cam]})" if camera_names() and cam < len(camera_names()) else ""))
    apply_settings(cap, args.focus, args.exposure, args.wb)
    print_camera_state(cap)
    if args.focus is None:
        print("Let op: autofocus kan 'jagen'; de opname wacht daarom op een stabiel beeld (SPATIE).")

    calib_path = args.calib or ("calibration.npz" if os.path.exists("calibration.npz") else None)
    undist = Undistorter(calib_path) if calib_path else None
    print("Lenscorrectie:", calib_path if undist else "uit (voer calibrate_lens.py uit voor betere centrering)")
    focus = args.focus

    def read():
        ok, f = cap.read()
        return ok, (undist(f) if (ok and undist) else f)

    det = LiveDetector()
    det.start()
    last_frame, status = None, ""
    last_submit = 0.0
    t_fps, n_fps, fps, fps_printed = time.time(), 0, 0.0, False

    while True:
        ok, frame = read()
        if not ok:
            print("Geen beeld van de camera.")
            break
        last_frame = frame
        n_fps += 1
        if time.time() - t_fps >= 2.0:
            fps = n_fps / (time.time() - t_fps)
            if not fps_printed:
                fps_printed = True
                print(f"Gemeten framerate: {fps:.1f} fps" + ("  (laag: MJPG wordt waarschijnlijk niet gebruikt; probeer --backend msmf of --width 1280 --height 720)" if fps < 15 else ""))
            t_fps, n_fps = time.time(), 0
        if time.time() - last_submit > 0.5:
            det.submit(frame.copy())
            last_submit = time.time()

        view = frame.copy()
        h, w = view.shape[:2]
        x0, y0, x1, y1 = guide_rect(w, h)
        draw_guide(view, (x0, y0, x1, y1))

        info = [f"scherpte {sharpness(frame):.0f}   {fps:.0f} fps"]
        r = det.result
        if r is not None:
            pts, conf, flat = r
            good = conf >= P.MIN_CONFIDENCE
            cv2.polylines(view, [pts.astype(np.int32)], True, (0, 255, 0) if good else (0, 0, 255), 4, cv2.LINE_AA)
            info.append(f"detectie {conf:.2f} {'OK' if good else 'onzeker'}")
            if good and flat > FLATNESS_WARN:
                info.append("kaart niet plat?")
        info.append("SPATIE = analyseren | m = handmatig | q = stop")
        show(view, info, status)

        k = cv2.waitKey(1) & 0xFF
        if k in (27, ord("q")):
            break
        if k in (ord("f"), ord("F")) and focus is not None:
            focus += 5 if k == ord("F") else -5
            cap.set(cv2.CAP_PROP_FOCUS, focus)
            status = f"focus {focus:.0f} (uitgelezen: {cap.get(cv2.CAP_PROP_FOCUS):.0f})"
        if k == ord(" "):
            status = "Wachten op stabiel beeld..."
            show(view, info, status)
            cv2.waitKey(1)
            best = settle_and_grab(read)
            if best is None:
                status = "Geen frame ontvangen"
                continue
            last_frame = best
            report, path = capture_and_analyze(best)
            if report is None:
                status = "Kaart niet gevonden - probeer opnieuw of druk 'm'"
            else:
                summary = os.path.join("debug", os.path.splitext(os.path.basename(path))[0] + "_summary.jpg")
                import display
                display.show("Resultaat", result_panel(report, summary))
                status = f"Klaar: {report['overall_0_10']}/10  ({path})"
        elif k == ord("m") and last_frame is not None:
            corners = P.manual_corners(last_frame)
            if corners is not None:
                card = P.warp_card(last_frame, corners)
                os.makedirs(CAPTURE_DIR, exist_ok=True)
                p = os.path.join(CAPTURE_DIR, "manual_warp.jpg")
                cv2.imwrite(p, card)
                status = f"Handmatige warp opgeslagen: {p}"

    det.stop()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
