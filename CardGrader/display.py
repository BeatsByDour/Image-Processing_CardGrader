"""Vensters die altijd op het scherm passen (ook bij Windows-schaalinstellingen zoals 150%)."""
import cv2

import config as C

_SCREEN = None


def screen_size():
    """Bruikbare schermgrootte in de pixels waarin OpenCV-vensters getekend worden."""
    global _SCREEN
    if _SCREEN is None:
        w, h = getattr(C, "DISPLAY_MAX", (0, 0))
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


def show(name, img, frac=0.92):
    """Toon een beeld passend op het scherm; het venster blijft met de muis vergrootbaar."""
    disp = fit(img, frac)
    cv2.namedWindow(name, cv2.WINDOW_NORMAL)
    cv2.imshow(name, disp)
    cv2.resizeWindow(name, disp.shape[1], disp.shape[0])
