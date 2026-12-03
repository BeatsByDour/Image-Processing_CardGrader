"""Onderlinge uitlijning van genormaliseerde kaartbeelden (subpixel) met ECC op randsterkte."""
import cv2
import numpy as np

from config import STACK_ALIGN_HOMOGRAPHY, STACK_ALIGN_ITERS


def _feature_image(card_bgr, scale=1.0):
    """Randsterkte van de lichtgenormaliseerde grijswaarden: onafhankelijk van helderheid en belichtingsrichting."""
    g = cv2.cvtColor(card_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    if scale != 1.0:
        g = cv2.resize(g, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    g = g / (cv2.GaussianBlur(g, (0, 0), 25 * scale) + 0.05)
    g = cv2.GaussianBlur(g, (0, 0), 1.5 * scale)
    m = cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3))
    return m / (float(m.mean()) + 1e-6)


def _ecc(ref_f, mov_f, warp, iters, motion=cv2.MOTION_AFFINE):
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, iters, 1e-5)
    return cv2.findTransformECC(ref_f, mov_f, warp, motion, crit, None, 5)


def align_to_reference(ref_card, card, max_shift=30.0, iters=STACK_ALIGN_ITERS):
    """
    Lijnt 'card' uit op 'ref_card' (beide genormaliseerde BGR-beelden van dezelfde grootte).
    Retourneert (uitgelijnd beeld, info). Bij mislukking of een onwaarschijnlijk grote correctie wordt het
    beeld ONGEWIJZIGD teruggegeven met info['ok'] = False.
    """
    h, w = ref_card.shape[:2]
    info = {"ok": False, "dx": 0.0, "dy": 0.0, "rot_deg": 0.0, "scale": 1.0, "cc": 0.0}
    try:
        # grof op halve resolutie, daarna fijn op volle resolutie
        warp = np.eye(2, 3, dtype=np.float32)
        _, warp = _ecc(_feature_image(ref_card, 0.5), _feature_image(card, 0.5), warp, iters)
        warp[:, 2] *= 2.0
        cc, warp = _ecc(_feature_image(ref_card), _feature_image(card), warp, iters)
    except cv2.error:
        return card, info
    a, b, tx = warp[0]
    c, d, ty = warp[1]
    # verschuiving en rotatie rond het kaartmidden (niet de hoek) rapporteren
    cx, cy = w / 2, h / 2
    dx = a * cx + b * cy + tx - cx
    dy = c * cx + d * cy + ty - cy
    rot = float(np.degrees(np.arctan2(c, a)))
    scale = float(np.sqrt(abs(a * d - b * c)))
    info.update(dx=float(dx), dy=float(dy), rot_deg=rot, scale=scale, cc=float(cc))
    if cc < 0.2 or abs(dx) > max_shift or abs(dy) > max_shift or abs(rot) > 3.0 or abs(scale - 1) > 0.05:
        return card, info
    aligned = cv2.warpAffine(card, warp, (w, h), flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP,
                             borderMode=cv2.BORDER_REPLICATE)
    if STACK_ALIGN_HOMOGRAPHY:
        # laatste verfijning met perspectief: hoekfouten in de kaartdetectie geven anders een restverschuiving
        # die naar de randen toe toeneemt
        try:
            H0 = np.eye(3, dtype=np.float32)
            cc2, H = _ecc(_feature_image(ref_card), _feature_image(aligned), H0, iters, cv2.MOTION_HOMOGRAPHY)
            corner_shift = np.abs(cv2.perspectiveTransform(
                np.float32([[[0, 0], [w, 0], [w, h], [0, h]]]), H) - np.float32([[0, 0], [w, 0], [w, h], [0, h]])).max()
            if cc2 >= cc - 0.01 and corner_shift < 12.0:
                aligned = cv2.warpPerspective(aligned, H, (w, h), flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP,
                                              borderMode=cv2.BORDER_REPLICATE)
                info["cc"] = float(cc2)
        except cv2.error:
            pass
    info["ok"] = True
    return aligned, info
