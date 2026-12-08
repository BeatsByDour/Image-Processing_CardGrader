"""
Card grader met de rig: live beeld, volledige scan (servo kantelt, LED's schakelen) en analyse.

Starten:
  python main.py --cam 1 --rig serial:COM9                 live beeld + scannen
  python main.py --analyse scans/20261206_134400            bestaande scan opnieuw analyseren (andere drempels)

Toetsen in het live venster:
  SPATIE   volledige scan (kantelreeks + LED's) en analyse op de achtergrond
  [ en ]   plaat 2 graden kantelen (voor afstellen);  0 = plaat vlak
  l        licht wisselen (alle LED's, elke LED apart, uit): controle of de LED-namen kloppen
  f / F    focus - / +          e / E   belichting - / +          s   focus en belichting opslaan in config.py
  v        na een scan: door de opnames bladeren
  q / Esc  afsluiten

Volgorde van opnames: (1) referentie: plaat vlak, alle LED's zacht (centrering/randen); (2) kantelreeks onder
TILT_LIGHT; (3) elke LED apart bij elke kanteling en bij vlakke plaat. Alles wordt als PNG opgeslagen in
scans/<tijdstempel>/ met meta.json.
"""
import argparse
import json
import os
import re
import threading
import time
from datetime import datetime

import cv2
import numpy as np

import config as C
import databank as DB
import hardware as HW
import kaart as K
from analyse import analyze_scan
from randen import compute_centering, detect_white_edges, draw_centering, draw_white_edges


# ---------------------------------------------------------------------------------------------------------------
# Scan opnemen
# ---------------------------------------------------------------------------------------------------------------
def _grab(read, rig):
    """Scherp, stabiel frame: wacht tot de belichting rustig is (hardware.settle_and_grab)."""
    if C.SCAN_RELEASE_SERVO:
        rig.release()
        time.sleep(0.2)
    frame = HW.settle_and_grab(read)
    if frame is None:
        raise RuntimeError("Geen frame van de camera")
    return frame


def _light_for_tilt(rig):
    if C.TILT_LIGHT == "diffuse":
        rig.diffuse()
    else:
        rig.only(C.TILT_LIGHT)


def capture_scan(read, rig, out_dir, tilts=C.TILT_ANGLES, log=print):
    """Maakt alle opnames en schrijft meta.json. read(): (ok, frame). Retourneert out_dir."""
    os.makedirs(out_dir, exist_ok=True)
    frames = []

    def save(name, frame, **kw):
        cv2.imwrite(os.path.join(out_dir, name), frame, [cv2.IMWRITE_PNG_COMPRESSION, 3])
        frames.append({"file": name, **kw})
        log(f"  opgeslagen: {name}")

    rig.leds_off()
    rig.tilt(0)
    rig.diffuse()
    save("ref.png", _grab(read, rig), kind="ref", tilt=0.0, led=None)

    order = sorted(tilts, key=lambda t: (abs(t), t))
    for t in order:
        if abs(t) < 1e-6 and C.TILT_LIGHT == "diffuse":
            continue                                   # de referentieopname is al de vlakke opname onder diffuus licht
        rig.tilt(t)
        _light_for_tilt(rig)
        save(f"tilt_{t:+.0f}.png", _grab(read, rig), kind="tilt", tilt=float(t), led=None)

    # elke LED ook apart bij elke kanteling: meer lichtrichtingen -> krassen over hun volle lengte zichtbaar
    for t in order:
        if abs(t) < 1e-6:
            continue
        rig.tilt(t)
        for name in C.LED_NAMES:
            rig.leds_off()
            rig.only(name)
            save(f"led_{name}_tilt_{t:+.0f}.png", _grab(read, rig), kind="led", tilt=float(t), led=name)
    rig.tilt(0)
    for name in C.LED_NAMES:
        rig.leds_off()
        rig.only(name)
        save(f"led_{name}.png", _grab(read, rig), kind="led", tilt=0.0, led=name)

    rig.leds_off()
    rig.tilt(0)
    rig.release()
    meta = {"created": datetime.now().isoformat(timespec="seconds"), "tilt_angles": list(tilts),
            "rotation_applied": True, "led_names": list(C.LED_NAMES), "tilt_light": C.TILT_LIGHT, "frames": frames}
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return out_dir


# ---------------------------------------------------------------------------------------------------------------
# Achtergronddraden voor het live beeld
# ---------------------------------------------------------------------------------------------------------------
class CardIdentifier(threading.Thread):
    """Achtergronddraad: herkent de kaart in de databank (naam, set, nummer) zodra er een (nieuwe) kaart ligt.
    Dezelfde kaart wordt niet steeds opnieuw opgezocht; een kaart die niet gevonden werd, wordt om de paar
    seconden opnieuw geprobeerd (kaart lag misschien nog niet stil)."""

    def __init__(self):
        super().__init__(daemon=True)
        self._lock = threading.Lock()
        self._card = None
        self._halt = threading.Event()
        self.text, self.color, self.card_ident = "", (255, 255, 255), None
        self._last_tg, self._last_t = None, 0.0
        self.ref_view = None            # databankkaart (voor het venster "Kaart live")
        self._corr = None               # (gecorrigeerde hoekpunten, tijdstip)

    def submit(self, card, frame=None, pts=None):
        with self._lock:
            self._card = (card, frame, pts)

    def clear(self):
        with self._lock:
            self._card = None
        self.text, self.card_ident, self._last_tg, self.ref_view, self._corr = "", None, None, None, None

    def corrected_for(self, pts, max_age=3.0):
        """Kaarthoeken bijgesteld met de databankkaart, als die recent zijn en bij deze detectie horen."""
        c = self._corr
        if c is None or time.time() - c[1] > max_age:
            return None
        h = float(np.linalg.norm(pts[3] - pts[0]))
        return c[0] if np.abs(c[0] - pts).max() <= 0.07 * h else None

    def _correct(self, card, frame, pts):
        """Kaartrand bijstellen met de (al herkende) databankkaart: de randzoeker pakt soms de plaatrand."""
        ident = self.card_ident
        if frame is None or pts is None or not ident or not ident.get("found"):
            return
        n, cov, H = DB.match_reference(card, ident["path"])
        if H is None or n < C.ID_MIN_INLIERS:
            return
        fix = DB.correct_corners(frame, pts, dict(ident, H=H))
        self._corr = ((fix[0] if fix is not None else pts), time.time())

    def stop(self):
        self._halt.set()

    def run(self):
        while not self._halt.is_set():
            with self._lock:
                item, self._card = self._card, None
            if item is None:
                time.sleep(0.1)
                continue
            card, frame, pts = item
            try:
                tg, _ = DB._thumbs(card)
                same = self._last_tg is not None and float(tg @ self._last_tg) > 0.93
                if same and self.card_ident is not None and (self.card_ident.get("found") or time.time() - self._last_t < 4.0):
                    self._correct(card, frame, pts)
                    continue
                if not same:
                    self.text, self.color = "kaart: herkennen...", (200, 200, 200)
                ident = DB.identify(card, log=lambda *a: None)
                self.card_ident, self._last_tg, self._last_t = ident, tg, time.time()
                self.text, self.color = live_card_text(ident)
                self.ref_view = DB.reference_card(ident["path"]) if ident.get("found") else None
                self._correct(card, frame, pts)
            except Exception as e:  # noqa: BLE001
                self.text, self.color = f"kaartherkenning mislukt: {str(e)[:40]}", (80, 160, 255)


def live_card_text(ident):
    """Eén regel voor het live beeld + kleur (BGR)."""
    if ident.get("error"):
        return "databank niet gevonden (zie terminal)", (80, 160, 255)
    if ident.get("found"):
        twijfel = "  (twijfel)" if ident.get("confidence") == "laag" else ""
        return (f"kaart: {ident['name'].title()}  {ident['set']} {ident['number']}  - in databank{twijfel}",
                (150, 255, 150))
    o = ident.get("ocr") or {}
    num = f"{o['number']}/{o['total']}" if o.get("number") and o.get("total") else (o.get("number") or "")
    read = " ".join(x for x in (o.get("name"), num) if x)
    return "kaart: NIET in databank" + (f"  (gelezen: {read})" if read else ""), (80, 160, 255)


class LiveAnalyzer(threading.Thread):
    """Achtergronddraad: kaart zoeken, rechtzetten en centrering + witte randen live berekenen, zodat het live
    beeld vloeiend blijft."""

    def __init__(self, identifier=None):
        super().__init__(daemon=True)
        self._frame = None
        self._lock = threading.Lock()
        self._halt = threading.Event()
        self.result = None              # (hoekpunten in frame-coördinaten, confidence, flatness)
        self.card_view = None           # beeld van de rechtgezette kaart met centrering/rand-overlay
        self.centering = None
        self.white = None
        self.identifier = identifier    # CardIdentifier (optioneel): krijgt elke rechtgezette kaart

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
            s = min(1.0, C.LIVE_DETECT_SIDE / max(frame.shape[:2]))
            small = cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else frame
            try:
                pts, conf, _ = K.find_corners(small)
                flat = float(K.LAST_INFO.get("flatness", 0.0))
                pts = pts / s
                self.result = (pts, float(conf), flat)
                if conf >= K.MIN_CONFIDENCE:
                    pts = K.order_corners(pts)
                    card = K.warp_card(frame, pts)
                    if self.identifier is not None:
                        self.identifier.submit(card, frame, pts)
                        fixed = self.identifier.corrected_for(pts)
                        if fixed is not None:                       # kaartrand volgens de databankkaart
                            pts = fixed
                            card = K.warp_card(frame, pts)
                            self.result = (pts, float(conf), flat)
                    cen = compute_centering(card)
                    mask, per_side, boxes = detect_white_edges(card)
                    panels = [draw_centering(card, cen), draw_white_edges(card, mask, boxes)]
                    ref = self.identifier.ref_view if self.identifier is not None else None
                    if ref is not None:
                        r = ref.copy()
                        cv2.putText(r, "databank", (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 4, cv2.LINE_AA)
                        cv2.putText(r, "databank", (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (150, 255, 150), 2, cv2.LINE_AA)
                        panels.append(r)
                    both = np.hstack(panels)
                    k = 1040.0 / both.shape[0]
                    self.card_view = cv2.resize(both, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
                    self.centering, self.white = cen, per_side
                else:
                    self.card_view = None
                    if self.identifier is not None:
                        self.identifier.clear()
            except Exception:
                self.result = None
                self.card_view = None


# ---------------------------------------------------------------------------------------------------------------
# Vensters en instellingen
# ---------------------------------------------------------------------------------------------------------------
def save_cam_settings(focus, exposure, path="config.py"):
    """Schrijft CAM_FOCUS en CAM_EXPOSURE terug naar config.py (rest van het bestand blijft ongewijzigd)."""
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
    L = [("Scanresultaat (schatting)", 0.8, (255, 255, 255))]
    k = report.get("kaart")
    if k:
        L.append(((f"{k['naam']}  ({k['set']} {k['nummer']})" if k.get("gevonden") else "kaart niet herkend")[:40],
                  0.65, (255, 230, 150) if k.get("gevonden") else (80, 160, 255)))
        v = report.get("databank_validatie") or {}
        n = sum((v.get("weggefilterd") or {}).values())
        if v.get("ok"):
            L.append((f"  databank: {n} print-fout(en) weggefilterd" if n else "  databank: fouten bevestigd", 0.5, (180, 180, 180)))
    L += [
         (f"Centrering   {sc['centering']}/10", 0.7, (200, 255, 200)),
         (f"  L/R {cen['lr_ratio']} / {round(100 - cen['lr_ratio'], 1)}   T/B {cen['tb_ratio']} / {round(100 - cen['tb_ratio'], 1)}", 0.55, (200, 200, 200)),
         (f"Witte randen {sc['white_edges']}/10", 0.7, (200, 255, 200))]
    if "scratches" in sc:
        L.append((f"Krassen      {sc['scratches']}/10  ({report['scratches'].get('count', '-')} gevonden)", 0.7, (200, 255, 200)))
    d = report.get("dents", {})
    L.append((f"Deuken       {sc['dents']}/10  ({d['count']} gevonden)" if "count" in d else "Deuken       niet gemeten",
              0.7, (200, 255, 200) if "count" in d else (180, 180, 180)))
    L.append((f"TOTAAL {report['overall_0_10']}/10", 0.9, (255, 255, 255)))
    for w in report.get("scan", {}).get("warnings", [])[:6]:
        L.append(("! " + w[:48], 0.5, (80, 160, 255)))
    L.append(("Rood = krassen, blauw = deuken", 0.5, (180, 180, 180)))
    return np.hstack([summ, text_panel(summ.shape[0], L)])


# ---------------------------------------------------------------------------------------------------------------
# Hoofdprogramma
# ---------------------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Card grader: live beeld + servo-scan")
    ap.add_argument("--cam", type=int, default=None, help="camera-index (bij jou meestal 1)")
    ap.add_argument("--rig", default=None, help="poort van de rig, bv. serial:COM9")
    ap.add_argument("--focus", type=float, default=None, help="vaste focus (overschrijft config.CAM_FOCUS)")
    ap.add_argument("--exposure", type=float, default=None, help="vaste belichting (overschrijft config.CAM_EXPOSURE)")
    ap.add_argument("--calib", default=None, help="lenscorrectie (standaard calibration.npz als die bestaat)")
    ap.add_argument("--out", default="scans")
    ap.add_argument("--analyse", metavar="MAP", help="bestaande scan opnieuw analyseren (zonder camera/rig)")
    args = ap.parse_args()

    if args.analyse:
        analyze_scan(args.analyse)
        return
    if args.cam is None or not args.rig:
        raise SystemExit("Geef --cam <index> en --rig serial:<poort> op, bv. python main.py --cam 1 --rig serial:COM9")

    cap = HW.open_camera(args.cam)
    if cap is None:
        raise SystemExit(f"Camera {args.cam} kon niet geopend worden")
    focus = args.focus if args.focus is not None else C.CAM_FOCUS
    exposure = args.exposure if args.exposure is not None else C.CAM_EXPOSURE
    HW.apply_settings(cap, focus, exposure)
    HW.print_camera_state(cap)
    cam_ctl = {"focus": focus, "exposure": exposure}
    calib = args.calib or ("calibration.npz" if os.path.exists("calibration.npz") else None)
    undist = HW.Undistorter(calib) if calib else None
    print("Lenscorrectie:", calib if undist else "uit")
    print("Camerabeeld draaien:", C.CAMERA_ROTATION)

    def read():
        ok, f = cap.read()
        if ok and undist:
            f = undist(f)
        if ok:
            f = HW.rotate_frame(f)
        return ok, f

    try:
        rig = HW.open_rig(args.rig)
    except HW.RigError as e:
        cap.release()
        raise SystemExit(f"Rig-fout: {e}")

    status = {"text": ""}
    pending = {"job": None}
    last_result = {"idx": 0, "files": []}
    rig_tilt = [0.0]
    ident_worker = None
    if C.USE_DATABANK:
        print(DB.databank_status())
        ident_worker = CardIdentifier()
        ident_worker.start()
    det = LiveAnalyzer(ident_worker)
    det.start()

    def draw_live(frame, extra=None):
        view = frame.copy()
        h, w = view.shape[:2]
        HW.draw_guide(view, K.roi_rect(w, h))                # geel kader = zoekgebied van de kaart
        fo = "auto" if cam_ctl["focus"] is None else f"{cam_ctl['focus']:.0f}"
        ex = "auto" if cam_ctl["exposure"] is None else f"{cam_ctl['exposure']:.0f}"
        info = [f"scherpte {HW.sharpness(frame):.0f}   focus {fo}   belichting {ex}   plaat {rig_tilt[0]:+.0f} graden"]
        r = det.result
        if r is not None:
            pts, conf, flat = r
            good = conf >= K.MIN_CONFIDENCE
            cv2.polylines(view, [pts.astype(np.int32)], True, (0, 255, 0) if good else (0, 0, 255), 4, cv2.LINE_AA)
            info.append(f"detectie {conf:.2f} {'OK' if good else 'onzeker'}")
            if det.centering and good:
                c = det.centering
                info.append(f"centrering L/R {c['lr_ratio']:.0f}/{100 - c['lr_ratio']:.0f}  T/B {c['tb_ratio']:.0f}/{100 - c['tb_ratio']:.0f}")
            if good and ident_worker is not None and ident_worker.text:
                info.append(ident_worker.text)
            if good and flat > C.FLATNESS_WARN:
                info.append("kaart niet plat?")
        info += extra or ["SPATIE = scan | [ ] kantel | l = licht | f/F focus | e/E belichting | s = opslaan | q = stop"]
        HW.show_live(view, info, status["text"])
        if det.card_view is not None:
            HW.show_window("Kaart live", det.card_view)

    def scan_read():
        """read() voor de scan: elke keer ook het live venster verversen met de scanstatus."""
        ok, f = read()
        if ok:
            draw_live(f, [status["text"] or "scan bezig..."])
            cv2.waitKey(1)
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

    last_submit = 0.0
    try:
        with rig:
            rig.leds_off()
            light = {"mode": "diffuse" if C.LED_LIVE_ON else "off"}

            def apply_light():
                if light["mode"] == "off":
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
                k = cv2.waitKey(1) & 0xFF
                if k in (27, ord("q")):
                    break
                if k == ord("[") or k == ord("]"):
                    rig_tilt[0] += 2 if k == ord("]") else -2
                    rig.tilt(rig_tilt[0])
                elif k in (ord("f"), ord("F")):
                    if cam_ctl["focus"] is None:
                        cam_ctl["focus"] = cap.get(cv2.CAP_PROP_FOCUS)
                    cam_ctl["focus"] = max(0, cam_ctl["focus"] + (5 if k == ord("F") else -5))
                    HW.apply_settings(cap, focus=cam_ctl["focus"])
                    status["text"] = f"focus {cam_ctl['focus']:.0f} (camera meldt {cap.get(cv2.CAP_PROP_FOCUS):.0f})"
                elif k in (ord("e"), ord("E")):
                    if cam_ctl["exposure"] is None:
                        cam_ctl["exposure"] = round(cap.get(cv2.CAP_PROP_EXPOSURE))
                    cam_ctl["exposure"] += 1 if k == ord("E") else -1
                    HW.apply_settings(cap, exposure=cam_ctl["exposure"])
                    status["text"] = f"belichting {cam_ctl['exposure']:.0f} (camera meldt {cap.get(cv2.CAP_PROP_EXPOSURE):.0f})"
                elif k == ord("s"):
                    save_cam_settings(cam_ctl["focus"], cam_ctl["exposure"])
                    status["text"] = f"opgeslagen in config.py: CAM_FOCUS={cam_ctl['focus']}, CAM_EXPOSURE={cam_ctl['exposure']}"
                elif k == ord("l"):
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
                        HW.show_window("Opname scan", cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA))
                elif k == ord(" ") and pending.get("job") is not None:
                    status["text"] = "Even wachten: vorige analyse loopt nog"
                elif k == ord(" "):
                    out_dir = os.path.join(args.out, datetime.now().strftime("%Y%m%d_%H%M%S"))
                    status["text"] = "Scan gestart..."
                    try:
                        capture_scan(scan_read, ScanRig(rig), out_dir, log=lambda *a: None)
                    except HW.RigError as e:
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
                            HW.show_window("Scanresultaat", win)
                        sc = f"debug/{prefix}_scratch_score.png"
                        if os.path.exists(sc):
                            HW.show_window("Krasbeeld (variatie per hoek)", cv2.imread(sc))
                        dn = f"debug/{prefix}_dent_score.png"
                        if os.path.exists(dn):
                            HW.show_window("Deukbeeld", cv2.imread(dn))
                        last_result["files"] = [os.path.join(out_dir, f) for f in sorted(os.listdir(out_dir)) if f.endswith(".png")]
                        last_result["idx"] = -1
                        status["text"] = f"Klaar: {report['overall_0_10']}/10  ('v' = opnames bekijken)"
                elif job is not None:
                    dots = "." * (int(time.time() * 2) % 4)
                    status["text"] = f"Analyseren op de achtergrond{dots}"
    finally:
        det.stop()
        if ident_worker is not None:
            ident_worker.stop()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
