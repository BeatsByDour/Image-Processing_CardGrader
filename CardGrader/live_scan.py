"""
Live venster voor de rig: je ziet de camera, de gedetecteerde kaart, centrering en witte randen terwijl je de
kaart neerlegt. Met SPATIE start je de volledige scan (servo kantelt, foto's worden live getoond) en daarna
verschijnt het resultaat.

Toetsen:
  SPATIE   volledige scan met de servo (kantelreeks + eventueel LED's) en analyse
  a        snelle analyse van alleen het huidige beeld (centrering/randen, geen krassen)
  [ en ]   plaat 2 graden kantelen (voor afstellen);  0 = plaat vlak
  v        tijdens het resultaat: schakel tussen opnames van de laatste scan
  q / Esc  afsluiten

Voorbeelden:
  python live_scan.py --cam 2 --rig serial:COM6
  python live_scan.py --cam 2 --rig dummy        (alleen beeld, servo wordt niet aangestuurd)
  python live_scan.py --sim                      (zonder hardware, ter test)
"""
import argparse
import os
import threading
import time
from datetime import datetime

import cv2
import numpy as np

import config as C
import display
import preprocessing as P
from camera import (LiveDetector, draw_guide, guide_rect, sharpness, show, Undistorter, open_camera,
                    print_camera_state, apply_settings)
from centering import compute_centering, draw_centering
from edges import detect_white_edges, draw_white_edges
from rig import RigError, open_rig
from scan_card import capture_scan
from scan_analysis import analyze_scan

HEADLESS = os.environ.get("LIVE_HEADLESS") == "1"      # voor tests zonder scherm
_scripted_keys = []


def imshow(name, img):
    if HEADLESS:
        os.makedirs("/tmp/live", exist_ok=True)
        cv2.imwrite(f"/tmp/live/{name.replace(' ', '_')}.png", img)
    else:
        display.show(name, img, frac=0.92 if name != "Kaart live" else 0.6)


if HEADLESS:
    def show(view, info, status=""):        # noqa: F811  (test zonder scherm)
        imshow("Live", view)


def wait_key(ms=1):
    if HEADLESS:
        return _scripted_keys.pop(0) if _scripted_keys else 255
    return cv2.waitKey(ms) & 0xFF


class LiveAnalyzer(LiveDetector):
    """Achtergronddraad: kaart zoeken, rechtzetten en centrering + witte randen live berekenen."""

    def __init__(self):
        super().__init__()
        self.card_view = None           # klein beeld van de rechtgezette kaart met centrering/rand-overlay
        self.centering = None
        self.white = None

    def run(self):
        while not self._halt.is_set():
            with self._lock:
                frame, self._frame = self._frame, None
            if frame is None:
                time.sleep(0.03)
                continue
            s = min(1.0, 640 / max(frame.shape[:2]))
            small = cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else frame
            try:
                pts, conf, _ = P.find_corners(small)
                flat = float(P.LAST_INFO.get("flatness", 0.0))
                pts = pts / s
                self.result = (pts, float(conf), flat)
                if conf >= P.MIN_CONFIDENCE:
                    card = P.warp_card(frame, pts)
                    cen = compute_centering(card)
                    mask, per_side, boxes = detect_white_edges(card)
                    a = draw_centering(card, cen)
                    b = draw_white_edges(card, mask, boxes)
                    both = np.hstack([a, b])
                    k = 520.0 / both.shape[0]
                    self.card_view = cv2.resize(both, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
                    self.centering, self.white = cen, per_side
                else:
                    self.card_view = None
            except Exception:
                self.result = None
                self.card_view = None


def save_cam_settings(focus, exposure, path="config.py"):
    """Schrijft CAM_FOCUS en CAM_EXPOSURE terug naar config.py (rest van het bestand blijft ongewijzigd)."""
    import re
    with open(path, encoding="utf-8") as f:
        txt = f.read()
    for name, val in (("CAM_FOCUS", focus), ("CAM_EXPOSURE", exposure)):
        v = "None" if val is None else f"{val:g}"
        if re.search(rf"^{name}\s*=", txt, flags=re.M):
            txt = re.sub(rf"^{name}\s*=\s*[^#\n]*", f"{name} = {v}    ", txt, flags=re.M)
        else:
            txt += f"\n{name} = {v}\n"
    with open(path, "w", encoding="utf-8") as f:
        f.write(txt)


def text_panel(h, lines, w=460):
    panel = np.full((h, w, 3), 30, np.uint8)
    y = 36
    for text, scale, color in lines:
        cv2.putText(panel, text, (14, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)
        y += int(44 * max(scale, 0.6))
    return panel


def result_window(report, prefix):
    summ = cv2.imread(f"debug/{prefix}_summary.jpg")
    if summ is None:
        return None
    sc = report["scores_0_10"]
    cen = report["centering"]
    L = [("Scanresultaat (schatting)", 0.8, (255, 255, 255)),
         (f"Centrering   {sc['centering']}/10", 0.7, (200, 255, 200)),
         (f"  L/R {cen['lr_ratio']} / {round(100 - cen['lr_ratio'], 1)}   T/B {cen['tb_ratio']} / {round(100 - cen['tb_ratio'], 1)}", 0.55, (200, 200, 200)),
         (f"Witte randen {sc['white_edges']}/10", 0.7, (200, 255, 200)),
         (f"Krassen      {sc['scratches']}/10  ({report['scratches'].get('count', '-')} gevonden)", 0.7, (200, 255, 200))]
    d = report.get("dents", {})
    L.append((f"Deuken       {sc['dents']}/10  ({d['count']} gevonden)" if "count" in d else "Deuken       niet gemeten (geen LED's)",
              0.7, (200, 255, 200) if "count" in d else (180, 180, 180)))
    L.append((f"TOTAAL {report['overall_0_10']}/10", 0.9, (255, 255, 255)))
    for w in report.get("scan", {}).get("warnings", [])[:6]:
        L.append(("! " + w[:48], 0.5, (80, 160, 255)))
    L.append(("Rood = krassen, blauw = deuken", 0.5, (180, 180, 180)))
    return np.hstack([summ, text_panel(summ.shape[0], L)])


def main():
    ap = argparse.ArgumentParser(description="Live beeld + servo-scan")
    ap.add_argument("--rig", default="dummy", help="dummy | serial:COM6 | gpio:18")
    ap.add_argument("--cam", type=int, default=None)
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--backend", default="auto", choices=["auto", "dshow", "msmf", "v4l2", "any"])
    ap.add_argument("--fourcc", default="MJPG")
    ap.add_argument("--calib", default=None)
    ap.add_argument("--focus", type=float, default=None, help="vaste focus (overschrijft config.CAM_FOCUS)")
    ap.add_argument("--exposure", type=float, default=None, help="vaste belichting (overschrijft config.CAM_EXPOSURE)")
    ap.add_argument("--out", default="scans")
    ap.add_argument("--sim", action="store_true")
    ap.add_argument("--sim-card", default="samples/Kaart_1_Front.jpg")
    ap.add_argument("--keys", default="", help="(test) toetsreeks voor LIVE_HEADLESS")
    args = ap.parse_args()
    _scripted_keys.extend(ord(c) for c in args.keys)

    cap = None
    cam_ctl = {"focus": None, "exposure": None, "cap": None}
    if args.sim:
        import sim_rig
        albedo, _ = P.normalize_card(args.sim_card)
        rig, camera, _ = sim_rig.make_sim(albedo, defects="default")
        read = camera.read
    else:
        if args.cam is None:
            raise SystemExit("Geef --cam <index> op (bij jou meestal 2)")
        cap = open_camera(args.cam, args.width, args.height, args.fps, args.backend, args.fourcc)
        if cap is None:
            raise SystemExit(f"Camera {args.cam} kon niet geopend worden")
        focus = args.focus if args.focus is not None else C.CAM_FOCUS
        exposure = args.exposure if args.exposure is not None else C.CAM_EXPOSURE
        apply_settings(cap, focus, exposure)
        print_camera_state(cap)
        cam_ctl["focus"], cam_ctl["exposure"], cam_ctl["cap"] = focus, exposure, cap
        calib = args.calib or ("calibration.npz" if os.path.exists("calibration.npz") else None)
        undist = Undistorter(calib) if calib else None

        rot_state = {"rot": None}

        def read():
            ok, f = cap.read()
            if ok and undist:
                f = undist(f)
            if ok:
                if rot_state["rot"] is None:
                    rot_state["rot"] = P.camera_rotation_for(f)
                    print("Camerabeeld draaien:", rot_state["rot"])
                f = P.rotate_frame(f, rot_state["rot"])
            return ok, f
        try:
            rig = open_rig(args.rig)
        except RigError as e:
            raise SystemExit(f"Rig-fout: {e}")

    status = {"text": ""}
    pending = {"job": None}
    last_result = {"frames": [], "idx": 0, "files": []}
    det = LiveAnalyzer()
    det.start()

    def draw_live(frame, extra=None):
        view = frame.copy()
        h, w = view.shape[:2]
        draw_guide(view, guide_rect(w, h))
        fo = "auto" if cam_ctl["focus"] is None else f"{cam_ctl['focus']:.0f}"
        ex = "auto" if cam_ctl["exposure"] is None else f"{cam_ctl['exposure']:.0f}"
        info = [f"scherpte {sharpness(frame):.0f}   focus {fo}   belichting {ex}   plaat {rig_tilt[0]:+.0f} graden"]
        r = det.result
        if r is not None:
            pts, conf, flat = r
            good = conf >= P.MIN_CONFIDENCE
            cv2.polylines(view, [pts.astype(np.int32)], True, (0, 255, 0) if good else (0, 0, 255), 4, cv2.LINE_AA)
            info.append(f"detectie {conf:.2f} {'OK' if good else 'onzeker'}")
            if det.centering and good:
                c = det.centering
                info.append(f"centrering L/R {c['lr_ratio']:.0f}/{100 - c['lr_ratio']:.0f}  T/B {c['tb_ratio']:.0f}/{100 - c['tb_ratio']:.0f}")
            if good and flat > C.FLATNESS_WARN:
                info.append("kaart niet plat?")
        info += extra or ["SPATIE = scan | a = analyse | [ ] kantel | l = licht | f/F focus | e/E belichting | s = opslaan | q = stop"]
        show(view, info, status["text"])
        if det.card_view is not None:
            imshow("Kaart live", det.card_view)

    rig_tilt = [0.0]

    def scan_read():
        """read() voor de scan: elke keer ook het live venster verversen met de scanstatus."""
        ok, f = read()
        if ok:
            draw_live(f, [status["text"] or "scan bezig..."])
            wait_key(1)
        return ok, f

    class ScanRig:
        """Omhult de rig zodat de scan de status toont."""
        def __init__(self, r): self._r = r
        def __getattr__(self, n): return getattr(self._r, n)
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def tilt(self, deg):
            status["text"] = f"Scan: plaat naar {deg:+.0f} graden"
            rig_tilt[0] = deg
            return self._r.tilt(deg)
        def only(self, name):
            status["text"] = f"Scan: LED {name}"
            return self._r.only(name)

    last_submit, frame = 0.0, None
    try:
        with rig:
            rig.leds_off()
            light = {"mode": "diffuse" if (C.LEDS_PRESENT and getattr(C, "LED_LIVE_ON", True)) else "off"}

            def apply_light():
                if not C.LEDS_PRESENT or light["mode"] == "off":
                    rig.leds_off()
                elif light["mode"] == "diffuse":
                    rig.diffuse()
                else:
                    rig.only(light["mode"])
            apply_light()
            rig.tilt(0)
            while True:
                ok, frame = read()
                if not ok:
                    print("Geen beeld van de camera.")
                    break
                if time.time() - last_submit > 0.5:
                    det.submit(frame.copy())
                    last_submit = time.time()
                draw_live(frame)
                k = wait_key(1)
                if k in (27, ord("q")):
                    break
                if k == ord("[") or k == ord("]"):
                    rig_tilt[0] += 2 if k == ord("]") else -2
                    rig.tilt(rig_tilt[0])
                elif k in (ord("f"), ord("F")) and cam_ctl["cap"] is not None:
                    if cam_ctl["focus"] is None:
                        cam_ctl["focus"] = cam_ctl["cap"].get(cv2.CAP_PROP_FOCUS)
                    cam_ctl["focus"] = max(0, cam_ctl["focus"] + (5 if k == ord("F") else -5))
                    apply_settings(cam_ctl["cap"], focus=cam_ctl["focus"])
                    got = cam_ctl["cap"].get(cv2.CAP_PROP_FOCUS)
                    status["text"] = f"focus {cam_ctl['focus']:.0f} (camera meldt {got:.0f})"
                elif k in (ord("e"), ord("E")) and cam_ctl["cap"] is not None:
                    if cam_ctl["exposure"] is None:
                        cam_ctl["exposure"] = round(cam_ctl["cap"].get(cv2.CAP_PROP_EXPOSURE))
                    cam_ctl["exposure"] += 1 if k == ord("E") else -1
                    apply_settings(cam_ctl["cap"], exposure=cam_ctl["exposure"])
                    status["text"] = f"belichting {cam_ctl['exposure']:.0f} (camera meldt {cam_ctl['cap'].get(cv2.CAP_PROP_EXPOSURE):.0f})"
                elif k == ord("s"):
                    save_cam_settings(cam_ctl["focus"], cam_ctl["exposure"])
                    status["text"] = f"opgeslagen in config.py: CAM_FOCUS={cam_ctl['focus']}, CAM_EXPOSURE={cam_ctl['exposure']}"
                elif k == ord("l") and C.LEDS_PRESENT:
                    modes = ["diffuse"] + list(C.LED_NAMES) + ["off"]
                    light["mode"] = modes[(modes.index(light["mode"]) + 1) % len(modes)]
                    apply_light()
                    status["text"] = f"licht: {light['mode']}"
                elif k == ord("0"):
                    rig_tilt[0] = 0
                    rig.tilt(0)
                elif k == ord("v") and last_result["files"]:
                    last_result["idx"] = (last_result["idx"] + 1) % len(last_result["files"])
                    img = cv2.imread(last_result["files"][last_result["idx"]])
                    if img is not None:
                        s = 960.0 / max(img.shape[:2])
                        imshow("Opname scan", cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA))
                elif k == ord("a"):
                    status["text"] = "Snelle analyse..."
                    draw_live(frame)
                    wait_key(1)
                    from camera import settle_and_grab, capture_and_analyze
                    best = settle_and_grab(read) or frame
                    report, path = capture_and_analyze(best)
                    if report is None:
                        status["text"] = "Kaart niet gevonden"
                    else:
                        status["text"] = f"Snelle analyse: {report['overall_0_10']}/10 (zonder krassen/deuken)"
                elif k == ord(" ") and pending.get("job") is not None:
                    status["text"] = "Even wachten: vorige analyse loopt nog"
                elif k == ord(" "):
                    out_dir = os.path.join(args.out, datetime.now().strftime("%Y%m%d_%H%M%S"))
                    status["text"] = "Scan gestart..."
                    try:
                        capture_scan(scan_read, ScanRig(rig), out_dir, log=lambda *a: None)
                    except RigError as e:
                        status["text"] = f"Rig-fout: {e}"
                        apply_light()
                        continue
                    rig_tilt[0] = 0
                    apply_light()                      # scan zet de LED's uit: live verlichting terug aan
                    status["text"] = "Analyseren op de achtergrond... (beeld blijft live)"
                    job = {"out_dir": out_dir, "report": None, "error": None, "done": False}

                    def _run(j=job):
                        try:
                            j["report"] = analyze_scan(j["out_dir"], verbose=False)
                        except Exception as e:  # noqa: BLE001
                            j["error"] = str(e)
                        j["done"] = True
                    threading.Thread(target=_run, daemon=True).start()
                    pending["job"] = job
                # ---- resultaat tonen zodra de analyse op de achtergrond klaar is ----
                job = pending.get("job")
                if job is not None and job["done"]:
                    pending["job"] = None
                    if job["error"]:
                        status["text"] = f"Analyse mislukt: {job['error'][:60]}"
                    else:
                        report, out_dir = job["report"], job["out_dir"]
                        prefix = os.path.basename(out_dir)
                        win = result_window(report, prefix)
                        if win is not None:
                            imshow("Scanresultaat", win)
                        sc = f"debug/{prefix}_scratch_score.png"
                        if os.path.exists(sc):
                            imshow("Krasbeeld (variatie per hoek)", cv2.imread(sc))
                        dn = f"debug/{prefix}_dent_score.png"
                        if os.path.exists(dn):
                            imshow("Deukbeeld (helling L/R)", cv2.imread(dn))
                        last_result["files"] = [os.path.join(out_dir, f) for f in sorted(os.listdir(out_dir)) if f.endswith(".png")]
                        last_result["idx"] = -1
                        status["text"] = f"Klaar: {report['overall_0_10']}/10  ('v' = opnames bekijken)"
                    if HEADLESS and not _scripted_keys:
                        break
                elif job is not None:
                    dots = "." * (int(time.time() * 2) % 4)
                    status["text"] = f"Analyseren op de achtergrond{dots}"
                    if HEADLESS:
                        time.sleep(0.2)
                    continue
                if HEADLESS and not _scripted_keys:
                    break
    finally:
        det.stop()
        if cap is not None:
            cap.release()
        if not HEADLESS:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
