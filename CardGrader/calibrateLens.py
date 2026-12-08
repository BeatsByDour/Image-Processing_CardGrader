"""
Lenskalibratie (schaakbord) voor de brede lens van de Razer Kiyo.
Print een schaakbord (standaard 9x6 BINNENHOEKEN = 10x7 vakjes), plak het plat op karton en maak 15-25 foto's
vanuit verschillende hoeken en afstanden, ook met het bord dicht bij de beeldranden.

  python calibrateLens.py --live --cam 1            (spatie = foto, Enter/Esc = klaar)
  python calibrateLens.py --folder kalibratiefotos  (bestaande foto's)

Uitvoer: calibration.npz (gebruikt door main.py als lenscorrectie). Goede kalibratie: RMS-fout < 0,5 px.
"""
import argparse
import glob
import os

import cv2
import numpy as np

CRITERIA = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.001)


def board_points(cols, rows, square_mm=1.0):
    p = np.zeros((rows * cols, 3), np.float32)
    p[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square_mm
    return p


def find_corners(gray, cols, rows):
    ok, c = cv2.findChessboardCorners(gray, (cols, rows),
                                      cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
    if not ok:
        return None
    return cv2.cornerSubPix(gray, c, (11, 11), (-1, -1), CRITERIA)


def calibrate(obj_pts, img_pts, size):
    """Retourneert (rms, K, dist, per-beeld-fout). Gebruikt k1,k2,p1,p2 (+k3 vast op 0: stabieler bij weinig foto's)."""
    flags = cv2.CALIB_FIX_K3
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(obj_pts, img_pts, size, None, None, flags=flags)
    errs = []
    for o, i, r, t in zip(obj_pts, img_pts, rvecs, tvecs):
        proj, _ = cv2.projectPoints(o, r, t, K, dist)
        errs.append(float(np.sqrt(np.mean(np.sum((i.reshape(-1, 2) - proj.reshape(-1, 2)) ** 2, axis=1)))))
    return float(rms), K, dist, errs


def save(path, K, dist, size, rms):
    np.savez(path, K=K, dist=dist, size=np.array(size), rms=rms)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder")
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--cam", type=int, default=0)
    ap.add_argument("--cols", type=int, default=9, help="binnenhoeken horizontaal")
    ap.add_argument("--rows", type=int, default=6, help="binnenhoeken verticaal")
    ap.add_argument("--out", default="calibration.npz")
    args = ap.parse_args()

    obj, imgs, size = [], [], None
    objp = board_points(args.cols, args.rows)

    if args.folder:
        for p in sorted(glob.glob(os.path.join(args.folder, "*"))):
            im = cv2.imread(p)
            if im is None:
                continue
            g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
            size = g.shape[::-1]
            c = find_corners(g, args.cols, args.rows)
            print(os.path.basename(p), "OK" if c is not None else "geen bord gevonden")
            if c is not None:
                obj.append(objp); imgs.append(c)
    elif args.live:
        from hardware import open_camera, apply_settings
        cap = open_camera(args.cam, 1920, 1080)
        if cap is None:
            raise SystemExit("Camera niet geopend")
        while True:
            ok, f = cap.read()
            if not ok:
                break
            g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY); size = g.shape[::-1]
            view = f.copy()
            c = find_corners(g, args.cols, args.rows)
            if c is not None:
                cv2.drawChessboardCorners(view, (args.cols, args.rows), c, True)
            cv2.putText(view, f"foto's: {len(imgs)}  spatie=foto  Enter=klaar", (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
            cv2.imshow("Kalibratie", cv2.resize(view, None, fx=0.6, fy=0.6))
            k = cv2.waitKey(1) & 0xFF
            if k == ord(" ") and c is not None:
                obj.append(objp); imgs.append(c)
            elif k in (13, 27):
                break
        cap.release(); cv2.destroyAllWindows()
    else:
        raise SystemExit("Gebruik --live of --folder")

    if len(imgs) < 8:
        raise SystemExit(f"Te weinig bruikbare foto's ({len(imgs)}); minimaal 8, liever 15-25.")
    rms, K, dist, errs = calibrate(obj, imgs, size)
    print(f"\nRMS-fout: {rms:.3f} px   (goed: < 0.5)")
    print("Slechtste foto's:", sorted(((round(e, 2), i) for i, e in enumerate(errs)), reverse=True)[:3])
    print("K =\n", K, "\ndist (k1,k2,p1,p2,k3) =", dist.ravel())
    save(args.out, K, dist, size, rms)
    print("Opgeslagen:", args.out)


if __name__ == "__main__":
    main()