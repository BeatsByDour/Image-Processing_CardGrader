"""
Volledige kaartscan met de rig: kantelen (servo), LED's schakelen, foto's maken en analyseren.

Voorbeelden:
  python scan_card.py --sim                                   # zonder hardware (gesimuleerde rig en camera)
  python scan_card.py --sim --holo border --clean             # schone kaart met nep-holo (test op nepdetecties)
  python scan_card.py --name kiyo --rig serial:COM5           # echte rig + Razer Kiyo
  python scan_card.py --cam 1 --rig dummy                     # alleen camera, servo/LED's worden niet aangestuurd
  python scan_card.py --analyze-only scans/20261201_193000    # bestaande scan opnieuw analyseren (andere drempels)

Volgorde van opnames: (1) referentie: plaat vlak, alle LED's zacht (centrering/randen); (2) kantelreeks onder
TILT_LIGHT; (3) elke LED apart bij vlakke plaat (deuken, extra kraszicht). Alles wordt als PNG opgeslagen in
scans/<tijdstempel>/ met meta.json.
"""
import argparse
import json
import os
import time
from datetime import datetime

import cv2

import config as C
import preprocessing as P
from rig import RigError, open_rig


def _grab(read, rig):
    """Scherp, stabiel frame: wacht tot autofocus/belichting rustig is (camera.settle_and_grab)."""
    from camera import settle_and_grab
    if C.SCAN_RELEASE_SERVO:
        rig.release()
        time.sleep(0.2)
    frame = settle_and_grab(read)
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
    ref = _grab(read, rig)
    save("ref.png", ref, kind="ref", tilt=0.0, led=None)

    order = sorted(tilts, key=lambda t: (abs(t), t))
    for t in order:
        if abs(t) < 1e-6 and C.TILT_LIGHT == "diffuse":
            continue                                   # de referentieopname is al de vlakke opname onder diffuus licht
        rig.tilt(t)
        _light_for_tilt(rig)
        save(f"tilt_{t:+.0f}.png", _grab(read, rig), kind="tilt", tilt=float(t), led=None)

    if C.LEDS_PRESENT and getattr(C, "LED_AT_TILTS", False):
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
    for name in (C.LED_NAMES if C.LEDS_PRESENT else ()):
        rig.leds_off()
        rig.only(name)
        save(f"led_{name}.png", _grab(read, rig), kind="led", tilt=0.0, led=name)

    rig.leds_off()
    rig.tilt(0)
    rig.release()
    meta = {"created": datetime.now().isoformat(timespec="seconds"), "tilt_angles": list(tilts),
            "rotation_applied": True,      # opnames zijn al rechtgezet (CAMERA_ROTATION) bij het inlezen
            "led_names": list(C.LED_NAMES) if C.LEDS_PRESENT else [], "tilt_light": C.TILT_LIGHT, "frames": frames}
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return out_dir


def _open_real_camera(args):
    import camera as CAM
    cam = args.cam
    if args.name:
        cam = CAM.resolve_camera_index(args.name, CAM.camera_names())
        if cam is None:
            raise SystemExit(f"Geen camera met '{args.name}' gevonden. Gevonden: {CAM.camera_names() or 'onbekend (pip install pygrabber)'}")
    if cam is None:
        raise SystemExit("Geef --cam <index> of --name <naam> op (zie: python camera.py --list)")
    cap = CAM.open_camera(cam, args.width, args.height, args.fps, args.backend, args.fourcc)
    if cap is None:
        raise SystemExit(f"Camera {cam} kon niet geopend worden")
    CAM.apply_settings(cap, args.focus if args.focus is not None else C.CAM_FOCUS,
                       args.exposure if args.exposure is not None else C.CAM_EXPOSURE)
    CAM.print_camera_state(cap)
    calib = args.calib or ("calibration.npz" if os.path.exists("calibration.npz") else None)
    undist = CAM.Undistorter(calib) if calib else None
    print("Lenscorrectie:", calib if undist else "uit")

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
    return read, cap


def main():
    ap = argparse.ArgumentParser(description="Kaartscan met kantelende plaat en LED's")
    ap.add_argument("--rig", default="dummy", help="dummy | serial:COM5 | gpio:18")
    ap.add_argument("--cam", type=int, default=None)
    ap.add_argument("--name", default=None, help="camera op naam zoeken, bv. kiyo (pygrabber)")
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--backend", default="auto", choices=["auto", "dshow", "msmf", "v4l2", "any"])
    ap.add_argument("--fourcc", default="MJPG")
    ap.add_argument("--calib", default=None)
    ap.add_argument("--focus", type=float, default=None, help="vaste focus (overschrijft config.CAM_FOCUS)")
    ap.add_argument("--exposure", type=float, default=None, help="vaste belichting (overschrijft config.CAM_EXPOSURE)")
    ap.add_argument("--out", default="scans")
    ap.add_argument("--tilts", default=None, help="kommalijst, bv. -10,-5,0,5,10 (standaard: config.TILT_ANGLES)")
    ap.add_argument("--no-analyze", action="store_true")
    ap.add_argument("--analyze-only", metavar="MAP")
    ap.add_argument("--show", action="store_true", help="samenvattingsbeeld tonen na de analyse")
    ap.add_argument("--sim", action="store_true", help="gesimuleerde rig en camera (geen hardware nodig)")
    ap.add_argument("--sim-card", default="samples/Kaart_1_Front.jpg")
    ap.add_argument("--holo", choices=["border", "full"], default=None, help="(sim) nep-holo textuur")
    ap.add_argument("--clean", action="store_true", help="(sim) kaart zonder krassen/deuken")
    args = ap.parse_args()

    from scan_analysis import analyze_scan

    if args.analyze_only:
        report = analyze_scan(args.analyze_only)
        scan_dir = args.analyze_only
    else:
        tilts = tuple(float(x) for x in args.tilts.split(",")) if args.tilts else C.TILT_ANGLES
        out_dir = os.path.join(args.out, datetime.now().strftime("%Y%m%d_%H%M%S"))
        cap = None
        try:
            if args.sim:
                import sim_rig
                from preprocessing import normalize_card
                albedo, _ = normalize_card(args.sim_card)
                rig, camera, _ = sim_rig.make_sim(albedo, defects=None if args.clean else "default", holo=args.holo)
                read = camera.read
                print("SIMULATIE: gesimuleerde rig en camera (geen echte metingen).")
            else:
                rig = open_rig(args.rig)
                read, cap = _open_real_camera(args)
            print(f"Scan starten -> {out_dir}")
            with rig:
                capture_scan(read, rig, out_dir, tilts)
        except RigError as e:
            raise SystemExit(f"Rig-fout: {e}")
        finally:
            if cap is not None:
                cap.release()
        scan_dir = out_dir
        if args.no_analyze:
            print("Klaar (zonder analyse).")
            return
        report = analyze_scan(out_dir)

    if args.show:
        prefix = os.path.basename(os.path.normpath(scan_dir))
        img = cv2.imread(f"debug/{prefix}_summary.jpg")
        if img is not None:
            import display
            display.show("Scanresultaat", img)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
    return report


if __name__ == "__main__":
    main()
