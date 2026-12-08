"""
Kaart vinden in het camerabeeld, rechtzetten (perspective transform) en opnames onderling uitlijnen.

Werkwijze voor de rig (kaart op de zwarte plaat, camera erboven):
 1. Alleen binnen het zoekgebied config.DETECT_ROI kijken (het gele kader in het live beeld).
 2. Startrechthoeken met kaartverhouding 63:88 midden in dat gebied; lukt dat niet, dan de kaart zoeken als
    licht vlak op de zwarte plaat.
 3. Per zijde verfijnen: meetpunten stemmen op een randlijn; de BUITENSTE goed ondersteunde lijn wint (kaartrand,
    niet de binnenrand van een holo/gekleurde rand). Glimmende plaatrand en grijze kaartrand worden gecorrigeerd.
 4. Vier lijnen snijden -> vier hoekpunten -> perspective transform naar CARD_W x CARD_H.
"""
import threading as _threading

import cv2
import numpy as np


import config as C
from config import (
    CARD_H,
    CARD_W,
    STACK_ALIGN_ITERS,
)


CARD_ASPECT = 63 / 88          # breedte / hoogte van een TCG-kaart
LAST_INFO = {}                  # info over de laatste detectie: confidence, flatness (afwijking/kaartbreedte)
MIN_CONFIDENCE = 0.75           # onder deze randondersteuning beschouwen we de detectie als mislukt
MIN_EDGE = 30.0
EDGE_SPAN = 3
CORNER_SKIP = 0.14              # negeer afgeronde hoeken (fractie van zijdelengte)
_BLUR_CACHE = _threading.local()      # per draad: live-detectie en analyse lopen tegelijk


# --------------------------------------------------------------------------------------------------------------
# Randen verfijnen
# --------------------------------------------------------------------------------------------------------------


def _blur_cached(img):
    key = (id(img), img.shape, int(img[::97, ::89].sum()))
    if getattr(_BLUR_CACHE, "key", None) != key:
        _BLUR_CACHE.key = key
        _BLUR_CACHE.val = cv2.GaussianBlur(img, (0, 0), 1.5).astype(np.float32)
    return _BLUR_CACHE.val


def _refine_side_lines(img, rect, band_frac=0.03):
    """Verfijnt elke zijde: 80 meetpunten stemmen op de positie van een randlijn; kies de
    BUITENSTE goed ondersteunde lijn (kaartrand i.p.v. holo-binnenrand) en fit daarop."""
    cx, cy, W, H, th = rect
    blur = _blur_cached(img)
    c, s = np.cos(th), np.sin(th)
    u = np.array([c, s]); v = np.array([-s, c])
    center = np.array([cx, cy])
    band_out = band_frac * max(W, H)
    band_in = 1.5 * band_out
    offs = np.arange(-band_in, band_in + band_out + 1, 1.0)        # sampled relative aan voorspelling, in 'buitenwaartse' richting
    nS = 80
    lines = []
    supports = []
    devs = []
    for axis_dir, normal, length, half_off in ((u, v, W, H / 2), (u, v, W, -H / 2),
                                               (v, u, H, W / 2), (v, u, H, -W / 2)):
        sgn = 1.0 if half_off > 0 else -1.0
        out_dir = normal * sgn
        samples = []     # per meetpunt: lijst van (t_pos, offset) pieken
        o = offs - band_in                                            # van -band_in (binnen) tot +band_out (buiten)
        ts = np.linspace(-0.5 + CORNER_SKIP, 0.5 - CORNER_SKIP, nS)
        # alle meetpunten van deze zijde in een keer bemonsteren (een remap i.p.v. 240)
        bases = center[None, :] + np.outer(ts * length, axis_dir) + normal[None, :] * half_off      # (nS, 2)
        samp = bases[:, None, :] + o[None, :, None] * out_dir[None, None, :]                     # (nS, L, 2)
        mx = np.clip(samp[..., 0], 0, img.shape[1] - 1.001).astype(np.float32)
        my = np.clip(samp[..., 1], 0, img.shape[0] - 1.001).astype(np.float32)
        allvals = cv2.remap(blur, mx, my, cv2.INTER_LINEAR)                                     # (nS, L, 3)
        for ti, t in enumerate(ts):
            vals = allvals[ti].reshape(len(o), -1)
            K = EDGE_SPAN
            d = np.zeros(len(vals))
            d[K:-K] = np.abs(vals[2 * K:] - vals[:-2 * K]).max(axis=1)   # verschil over 2K px: ook zachte randen
            pos = o + 0.0
            thr = max(MIN_EDGE, 0.3 * d.max())
            pk = [i for i in range(1, len(d) - 1) if d[i] >= thr and d[i] >= d[i - 1] and d[i] >= d[i + 1]]
            samples.append([(t, pos[i]) for i in pk])
        # mini-Hough per zijde: stem over (hoek, positie); kies hoek met sterkste lijn, dan de buitenste goed ondersteunde piek
        edges_ = np.arange(-band_in - 1, band_out + 3, 2.0)
        flat = [(t * length, p) for sm, t in zip(samples, np.linspace(-0.5 + CORNER_SKIP, 0.5 - CORNER_SKIP, nS)) for (_, p) in sm]
        if len(flat) < 10:
            return None
        xs_ = np.array([f[0] for f in flat]); ps_ = np.array([f[1] for f in flat])
        best = None
        for dd in np.radians(np.arange(-2.0, 2.01, 0.25)):
            hist, _ = np.histogram(ps_ - xs_ * np.tan(dd) * sgn, edges_)
            hs = np.convolve(hist, [1, 1, 1], 'same')
            if best is None or hs.max() > best[0]:
                best = (hs.max(), dd, hs)
        _, dd, hs = best
        need = max(0.25 * nS, 0.35 * hs.max())
        cands = [i for i in range(len(hs)) if hs[i] >= need and hs[i] >= hs[max(i - 1, 0)] and hs[i] >= hs[min(i + 1, len(hs) - 1)]]
        if not cands:
            return None
        k = max(cands)                                                # buitenste
        centre_pos = (edges_[k] + edges_[k + 1]) / 2
        pts = []
        for sm, t in zip(samples, np.linspace(-0.5 + CORNER_SKIP, 0.5 - CORNER_SKIP, nS)):
            x = t * length
            near = [p for (_, p) in sm if abs(p - x * np.tan(dd) * sgn - centre_pos) <= 3.5]
            if near:
                p = min(near, key=lambda q: abs(q - x * np.tan(dd) * sgn - centre_pos))
                pts.append(center + axis_dir * x + normal * half_off + out_dir * p)
        if len(pts) < 12:
            return None
        vx, vy, x0, y0 = cv2.fitLine(np.array(pts, np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        lines.append((np.array([x0, y0]), np.array([vx, vy])))
        supports.append(len(pts) / nS)
        # vlakheid: hoe ver wijkt de randpositie per meetpunt af van de rechte lijn? (ruime tolerantie, 12 px)
        dev = []
        for sm, t in zip(samples, np.linspace(-0.5 + CORNER_SKIP, 0.5 - CORNER_SKIP, nS)):
            x = t * length
            expected = centre_pos + x * np.tan(dd) * sgn
            cand = [q_ - expected for (_, q_) in sm if abs(q_ - expected) <= 12]
            if cand:
                dev.append(min(cand, key=abs))
        devs.append(float(np.percentile(np.abs(dev), 90)) if len(dev) >= 10 else 12.0)
    return lines, float(np.mean(supports)), float(max(devs))


def _intersect(l1, l2):
    p1, d1 = l1; p2, d2 = l2
    A = np.array([d1, -d2]).T
    t = np.linalg.solve(A, p2 - p1)
    return p1 + t[0] * d1


def _refine_rect(img, rect, bands=(0.05, 0.025, 0.012, 0.006)):
    """Verfijningsrondes (smaller wordende band). Retourneert (hoekpunten, ondersteuning 0..1) of None."""
    pts, support, flat = None, 0.0, 0.0
    for _i, band in enumerate(bands):
        out = _refine_side_lines(img, rect, band)
        if out is None:
            return None if pts is None else (pts, support, flat)
        lines, support, dev = out
        bot, top, rig, lef = lines
        pts = np.array([_intersect(top, lef), _intersect(top, rig), _intersect(bot, rig), _intersect(bot, lef)], np.float32)
        c_ = pts.mean(0)
        W = (np.linalg.norm(pts[1] - pts[0]) + np.linalg.norm(pts[2] - pts[3])) / 2
        H = (np.linalg.norm(pts[3] - pts[0]) + np.linalg.norm(pts[2] - pts[1])) / 2
        th = np.arctan2(*(pts[1] - pts[0])[::-1])
        rect = (c_[0], c_[1], W, H, th)
    # Vlakheid: een aparte meting rond de EINDrechthoek (rechthoek zit nu goed), met ruime band (2%)
    if pts is not None:
        out = _refine_side_lines(img, rect, 0.02)
        if out is not None:
            flat = out[2]
    return pts, support, flat


# --------------------------------------------------------------------------------------------------------------
# Reserve: kaart als licht vlak op de zwarte plaat
# --------------------------------------------------------------------------------------------------------------


def _plate_hole_rect(dark, s):
    H, W = dark.shape
    d8 = cv2.morphologyEx(dark.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(d8, connectivity=8)
    best = None
    for i in range(1, n):
        x, y, w_, h_, a = st[i]
        if a < 0.05 * H * W or not (x < W / 2 < x + w_ and y < H / 2 < y + h_):
            continue
        comp = (lab == i).astype(np.uint8) * 255
        cnts, hier = cv2.findContours(comp, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if hier is None:
            continue
        for c, hh in zip(cnts, hier[0]):
            if hh[3] < 0:                       # alleen gaten (binnencontouren)
                continue
            area = cv2.contourArea(c)
            if area < 0.04 * H * W:
                continue
            (cx, cy), (w, h), ang = cv2.minAreaRect(c)
            if w > h:
                w, h, ang = h, w, ang + 90
            if h <= 0 or abs(w / h - CARD_ASPECT) > 0.08 or area < 0.85 * w * h:
                continue
            if best is None or area > best[0]:
                best = (area, (cx / s, cy / s, w / s, h / s, float(np.deg2rad(ang))))
    if best is None:
        return None
    return best[1]


def _eroded_light_rect(dark, s, k=7):
    """Lichte vlakken met smalle 'bruggen' naar de omgeving (spleet naast de plaat, ribbels in de plaat):
    licht eroderen zodat de bruggen breken, dan het component met kaartvorm (convex omhulsel)."""
    H, W = dark.shape
    light = (~dark).astype(np.uint8) * 255
    er = cv2.erode(light, np.ones((k, k), np.uint8))
    n, lab, st, cent = cv2.connectedComponentsWithStats(er, connectivity=4)
    best = None
    for i in range(1, n):
        a = st[i, cv2.CC_STAT_AREA]
        if a < 0.02 * H * W:
            continue
        x, y, w_, h_ = st[i, :4]
        if x <= 1 or y <= 1 or x + w_ >= W - 1 or y + h_ >= H - 1:
            continue                               # raakt de beeldrand: achtergrond, geen kaart
        pts = cv2.findNonZero((lab == i).astype(np.uint8))
        hull = cv2.convexHull(pts)
        ha = cv2.contourArea(hull)
        (cx, cy), (w, h), ang = cv2.minAreaRect(hull)
        if w > h:
            w, h, ang = h, w, ang + 90
        w, h = w + k - 1, h + k - 1                 # erosie terugdraaien
        if h <= 0 or abs(w / h - CARD_ASPECT) > 0.08 or ha < 0.85 * (w - k) * (h - k) or a < 0.25 * w * h:
            continue
        if best is None or ha > best[0]:
            best = (ha, (cx / s, cy / s, w / s, h / s, float(np.deg2rad(ang))))
    if best is None:
        return None
    return best[1]


_DARK_CAP = [None]      # tijdelijke hogere bovengrens bij een fel verlichte (glanzende) plaat


def _dark_threshold(v):
    """Drempel 'plaat = donker', aangepast aan de belichting: net boven het donkerste niveau in het midden
    van het beeld (de plaat), begrensd door config.DARK_V_MAX."""
    H, W = v.shape
    c = v[int(0.15 * H):int(0.85 * H), int(0.25 * W):int(0.75 * W)]
    p10 = float(np.percentile(c, 10))
    return float(np.clip(2.2 * p10 + 15, 28, _DARK_CAP[0] or C.DARK_V_MAX))


def _dark_plate_rect(img):
    r = _dark_plate_rect_once(img)
    if r is None:
        # plaat glanst (kap open / fel omgevingslicht): plaat is dan grijs i.p.v. zwart -> hogere drempels proberen
        for cap in (95, 120, 145):
            _DARK_CAP[0] = cap
            try:
                r = _dark_plate_rect_once(img)
            finally:
                _DARK_CAP[0] = None
            if r is not None:
                break
    return r


def _dark_plate_rect_once(img):
    """
    Rig: de kaart ligt op een zwarte plaat. Zoek een licht, rechthoekig vlak met kaartverhouding dat rondom
    door donker (de plaat) omgeven is. Donkere delen IN de kaart (holo, zwarte illustratie) tellen mee zolang
    de kaartrand licht is (gaten worden opgevuld). Retourneert (cx, cy, W, H, theta) of None.
    """
    s = min(1.0, 640.0 / max(img.shape[:2]))
    small = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img
    v = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2HSV)[..., 2], (0, 0), 1.5)
    dark = v < _dark_threshold(v)
    H, W = dark.shape
    # 0) Gat-methode: de plaat is een donkere ring rond de kaart (mag de beeldrand raken als de camera dichtbij
    #    staat). Het grootste gat in de grootste donkere component rond het beeldmidden = de kaart.
    rect0 = _plate_hole_rect(dark, s)
    if rect0 is None:
        rect0 = _eroded_light_rect(dark, s)
    if rect0 is not None:
        return rect0
    # De plaat: grote donkere stukken in het midden van het beeld (kan door vingergrepen/LED-glans in stukken
    # uiteenvallen). Alles buiten hun convex omhulsel telt niet mee, zodat de kaart niet via de vingergrepen
    # met de lichte achtergrond verbonden raakt.
    n, lab, stats, cent = cv2.connectedComponentsWithStats(dark.astype(np.uint8), connectivity=8)
    def _touches(i):
        x, y, w_, h_ = stats[i, :4]
        return int(x <= 1) + int(y <= 1) + int(x + w_ >= W - 1) + int(y + h_ >= H - 1)
    sel = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= 0.01 * H * W and 0.2 * W < cent[i][0] < 0.8 * W
           and 0.1 * H < cent[i][1] < 0.9 * H and _touches(i) < 2]     # kabels/schaduw langs de beeldrand niet
    if sel:
        # alleen de stukken van de plaat zelf: even breed als het grootste stuk en er horizontaal mee overlappend
        # (servo, kabels en schaduwen hebben een andere breedte/positie)
        big = max(sel, key=lambda i: stats[i, cv2.CC_STAT_AREA])
        bx0 = stats[big, cv2.CC_STAT_LEFT]
        bw = stats[big, cv2.CC_STAT_WIDTH]
        def _same_plate(i):
            x0, w_ = stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_WIDTH]
            ov = min(bx0 + bw, x0 + w_) - max(bx0, x0)
            return w_ >= 0.8 * bw and ov >= 0.8 * min(bw, w_)
        sel = [i for i in sel if _same_plate(i)]
    light = (~dark).astype(np.uint8) * 255
    if sel:
        hull = np.zeros(dark.shape, np.uint8)
        cv2.fillConvexPoly(hull, cv2.convexHull(cv2.findNonZero(np.isin(lab, sel).astype(np.uint8))), 255)
        hull = cv2.erode(hull, np.ones((7, 7), np.uint8))
        light = cv2.bitwise_and(light, hull)
    light = cv2.morphologyEx(light, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    # 1) Projectiemethode (de kaart ligt in de rig vrijwel recht): kolommen/rijen met veel licht = de kaart.
    #    Vingergrepen en glans zijn kleine lichte vlekjes en halen de drempel niet.
    lb = light > 0
    colc = lb.sum(0).astype(np.float32)
    rowc = lb.sum(1).astype(np.float32)
    if colc.max() > 0 and rowc.max() > 0:
        xs = np.where(colc > 0.30 * colc.max())[0]
        ys = np.where(rowc > 0.45 * rowc.max())[0]
        if len(xs) > 10:
            parts = np.split(xs, np.where(np.diff(xs) > 3)[0] + 1)
            r_ = max(parts, key=len)
            xa, xb = int(r_[0]), int(r_[-1])
            # rijen in een donkere illustratie (holo): alleen de linker- en rechterkaartrand zijn licht
            e = max(3, int(0.04 * (xb - xa)))
            both = lb[:, xa:xa + e].any(1) & lb[:, xb - e + 1:xb + 1].any(1)
            ys = np.where((rowc > 0.45 * rowc.max()) | both)[0]
            if len(ys) > 10:
                # tweede ronde voor de kolommen: kolommen waar de boven- en onderrand licht zijn
                parts = np.split(ys, np.where(np.diff(ys) > 3)[0] + 1)
                r_ = max(parts, key=len)
                ya, yb = int(r_[0]), int(r_[-1])
                e = max(3, int(0.04 * (yb - ya)))
                bothc = lb[ya:ya + e, :].any(0) & lb[yb - e + 1:yb + 1, :].any(0)
                xs = np.where((colc > 0.30 * colc.max()) | bothc)[0]
        if len(xs) > 10 and len(ys) > 10:
            # langste aaneengesloten stuk
            def run(idx):
                parts = np.split(idx, np.where(np.diff(idx) > 3)[0] + 1)
                r = max(parts, key=len)
                return r[0], r[-1]
            x0, x1 = run(xs)
            y0, y1 = run(ys)
            w, h = float(x1 - x0 + 1), float(y1 - y0 + 1)
            if h > 0 and abs(w / h - CARD_ASPECT) <= 0.08 and w * h > 0.03 * H * W:
                box = lb[y0:y1 + 1, x0:x1 + 1]
                if box.mean() > 0.35:
                    return ((x0 + x1) / 2 / s, (y0 + y1) / 2 / s, w / s, h / s, 0.0)
    # 2) Contourmethode
    cnts, _ = cv2.findContours(light, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best, best_area = None, 0.0
    for c in cnts:
        area = cv2.contourArea(c)
        if area < 0.03 * H * W or area < best_area:
            continue
        (cx, cy), (w, h), ang = cv2.minAreaRect(c)
        if w > h:
            w, h, ang = h, w, ang + 90
        if h <= 0 or abs(w / h - CARD_ASPECT) > 0.10 or area < 0.80 * w * h:
            continue
        F = np.zeros(dark.shape, np.uint8)
        cv2.drawContours(F, [c], -1, 255, -1)
        ring = cv2.subtract(cv2.dilate(F, np.ones((15, 15), np.uint8)), F) > 0
        if not ring.any() or dark[ring].mean() < 0.6:   # moet (grotendeels) door de zwarte plaat omringd zijn
            continue
        best, best_area = (cx / s, cy / s, w / s, h / s, float(np.deg2rad(ang))), area
    return best


def _plate_corners(img):
    """Reserve als de kaart niet waar verwacht ligt: de kaart als licht vlak op de zwarte plaat zoeken en op de
    echte rand leggen. Retourneert hoekpunten of None."""
    rect = _dark_plate_rect(img)
    if rect is None:
        return None
    try:
        # smalle zoekband: de plaatrand/schaduw vlak naast de kaart mag niet als kaartrand gekozen worden
        out = _refine_rect(img, rect, bands=(0.015, 0.008, 0.005))
    except (cv2.error, np.linalg.LinAlgError):
        out = None
    if out is not None:
        # verfijning mag niet ver van het (betrouwbare) plaatgat afwijken
        box = order_corners(cv2.boxPoints(((rect[0], rect[1]), (rect[2], rect[3]), np.rad2deg(rect[4]))).astype(np.float32))
        if np.abs(order_corners(out[0]) - box).max() > 0.03 * rect[3]:
            # misschien perspectief (gekantelde plaat): ruimere verfijning proberen, anders het plaatgat
            try:
                out2 = _refine_rect(img, rect)
            except (cv2.error, np.linalg.LinAlgError):
                out2 = None
            if (out2 is not None and out2[1] >= MIN_CONFIDENCE
                    and np.abs(order_corners(out2[0]) - box).max() <= 0.06 * rect[3]):
                out = out2
            else:
                out = (box, max(out[1], MIN_CONFIDENCE), out[2])
    if out is not None and out[1] >= MIN_CONFIDENCE:
        return out[0]
    return None


# --------------------------------------------------------------------------------------------------------------
# Kaart zoeken binnen het zoekgebied van de rig
# --------------------------------------------------------------------------------------------------------------


def roi_rect(w, h):
    """Zoekgebied (x0, y0, x1, y1) in pixels voor een beeld van w x h (config.DETECT_ROI; None = hele beeld)."""
    roi = C.DETECT_ROI
    if not roi:
        return 0, 0, w, h
    fx0, fy0, fx1, fy1 = roi
    x0, y0 = int(max(0.0, fx0) * w), int(max(0.0, fy0) * h)
    x1, y1 = int(min(1.0, fx1) * w), int(min(1.0, fy1) * h)
    if x1 - x0 < 50 or y1 - y0 < 50:
        return 0, 0, w, h
    return x0, y0, x1, y1


def find_corners(img_full):
    """Kaarthoeken zoeken binnen het zoekgebied (DETECT_ROI): de witte servohouder en andere lichte dingen buiten
    de plaat kunnen dan niet als kaart(rand) gekozen worden. Retourneert (hoekpunten, steun 0..1, rect)."""
    x0, y0, x1, y1 = roi_rect(img_full.shape[1], img_full.shape[0])
    pts, score, rect, flat, via = _find_in_roi(img_full[y0:y1, x0:x1])
    LAST_INFO.update(confidence=float(score), flatness=float(flat), via=via)
    pts = pts + np.array([x0, y0], np.float32)
    rect = (rect[0] + x0, rect[1] + y0, rect[2], rect[3], rect[4])
    return pts, score, rect


def _rect_from_pts(p):
    """4 hoekpunten -> (cx, cy, W, H, theta)."""
    p = order_corners(p)
    top, bot = p[1] - p[0], p[2] - p[3]
    W = (np.linalg.norm(top) + np.linalg.norm(bot)) / 2
    H = (np.linalg.norm(p[3] - p[0]) + np.linalg.norm(p[2] - p[1])) / 2
    th = float(np.arctan2(top[1] + bot[1], top[0] + bot[0]))
    c = p.mean(axis=0)
    return float(c[0]), float(c[1]), float(W), float(H), th


def _find_in_roi(crop):
    """
    Kaart zoeken binnen het zoekgebied van de rig. De kaart ligt daar altijd ongeveer op dezelfde plek en vult
    het grootste deel van het gebied. Startrechthoeken: (1) een paar 'verwachte' kaartrechthoeken midden in het
    gebied, (2) indien nodig de kaart als licht vlak op de zwarte plaat. Elke start wordt verfijnd op de echte
    randen; de beste (meeste randsteun, juiste kaartverhouding, groot genoeg) wint.
    Retourneert (hoekpunten, steun, rect, vlakheid, methode).
    """
    h, w = crop.shape[:2]

    def evaluate(rect, via):
        try:
            out = _refine_rect(crop, rect)
        except (cv2.error, np.linalg.LinAlgError):
            return None
        if out is None or out[0] is None:
            return None
        pts, support, flat = out
        # nog een keer met een smalle band vanaf het resultaat: de steun telt dan alleen voor DEZE rand. Een
        # glimmende plaatrand (lip) boven/naast de kaart is minder strak en scoort lager dan de echte kaartrand.
        try:
            out2 = _refine_rect(crop, _rect_from_pts(pts), bands=(0.012, 0.006))
            if out2 is not None and out2[0] is not None:
                pts, support = out2[0], out2[1]
        except (cv2.error, np.linalg.LinAlgError):
            pass
        o = order_corners(pts)
        w_ = (np.linalg.norm(o[1] - o[0]) + np.linalg.norm(o[2] - o[3])) / 2
        h_ = (np.linalg.norm(o[3] - o[0]) + np.linalg.norm(o[2] - o[1])) / 2
        if h_ <= 0 or w_ < 0.55 * w or h_ < 0.55 * h:
            return None                      # veel kleiner dan de plaat: stuk van de illustratie (bv. de bol)
        if o.min() < -0.02 * h or o[:, 0].max() > 1.02 * w or o[:, 1].max() > 1.02 * h:
            return None                      # valt buiten het zoekgebied
        asp_err = abs(w_ / h_ - CARD_ASPECT)
        q = support - 3.0 * max(0.0, asp_err - 0.02)
        return q, o, support, flat / max(w_, 1), via

    cands = []
    for f in (0.88, 0.80, 0.95, 0.84):      # verwachte kaart: midden in het zoekgebied, kaartverhouding
        H = f * h
        W = H * CARD_ASPECT
        if W > 0.95 * w:
            W = 0.95 * w
            H = W / CARD_ASPECT
        for th in (0.0, np.radians(2.0), np.radians(-2.0)):   # kaart ligt soms een paar graden scheef
            cands.append(evaluate((w / 2, h / 2, W, H, th), "roi_prior"))
    best = max([c for c in cands if c is not None], key=lambda c: c[0], default=None)
    if best is None or best[0] < 0.85:
        # kaart ligt niet waar verwacht: de kaart als licht vlak op de zwarte plaat zoeken
        try:
            p = _plate_corners(crop)
        except (cv2.error, ValueError, np.linalg.LinAlgError):
            p = None
        if p is not None:
            c = evaluate(_rect_from_pts(p), "roi_plate")
            if c is not None and (best is None or c[0] > best[0]):
                best = c
    if best is None:
        box = np.float32([[0.1 * w, 0.1 * h], [0.9 * w, 0.1 * h], [0.9 * w, 0.9 * h], [0.1 * w, 0.9 * h]])
        return box, 0.0, _rect_from_pts(box), 1.0, "roi_none"
    q, pts, support, flat, via = best
    shrunk = _shrink_to_card(crop, pts)
    if np.abs(order_corners(shrunk) - order_corners(pts)).max() > 2:
        pts = shrunk
        try:                                   # smalle band: past de rand opnieuw aan, de lip ligt buiten bereik
            out = _refine_rect(crop, _rect_from_pts(pts), bands=(0.01, 0.005))
            if out is not None and out[0] is not None and np.abs(order_corners(out[0]) - order_corners(pts)).max() < 0.012 * h:
                pts = order_corners(out[0])
        except (cv2.error, np.linalg.LinAlgError):
            pass
    pts = _extend_to_plate(crop, pts)
    return pts.astype(np.float32), float(max(0.0, min(q, support))), _rect_from_pts(pts), flat, via


def _side_profiles(img, o, offs, t):
    """Helderheidsprofielen loodrecht op elke zijde (boven, rechts, onder, links); offs > 0 = naar binnen."""
    v = cv2.GaussianBlur(img, (0, 0), 1.2).max(axis=2).astype(np.float32)
    hh, ww = v.shape
    c = o.mean(axis=0)
    out = []
    for a, b in [(o[0], o[1]), (o[1], o[2]), (o[2], o[3]), (o[3], o[0])]:
        d = (b - a) / (np.linalg.norm(b - a) + 1e-9)
        nrm = np.array([-d[1], d[0]])
        if (a + b) / 2 @ nrm - c @ nrm > 0:
            nrm = -nrm                                                          # normaal naar binnen
        base = a[None, :] + t[:, None] * (b - a)[None, :]
        P_ = base[:, None, :] + offs[None, :, None] * nrm[None, None, :]
        mx = np.clip(P_[..., 0], 0, ww - 1.001).astype(np.float32)
        my = np.clip(P_[..., 1], 0, hh - 1.001).astype(np.float32)
        out.append((a, d, nrm, cv2.remap(v, mx, my, cv2.INTER_LINEAR)))
    return out


def _shrink_to_card(img, pts, n=48):
    """
    Glimmende plaatrand ('lip') naast de kaart: de randzoeker kiest soms die buitenste lijn. Kenmerk: vanaf de
    gevonden rand naar binnen eerst een strook die veel donkerder is dan de kaart (lip + donkere spleet), daarna
    pas de heldere kaartrand. Dan schuift die zijde naar binnen tot de echte kaartrand. Een donkere kaart
    (bv. full art) wordt niet verschoven: daar is de rand juist lichter dan het binnenste.
    """
    o = order_corners(pts).astype(np.float64)
    H = (np.linalg.norm(o[3] - o[0]) + np.linalg.norm(o[2] - o[1])) / 2
    D = int(0.05 * H)
    offs = np.arange(0, int(0.09 * H) + 1, 1.0)
    t = np.linspace(0.15, 0.85, n)
    lines = []
    for a, d, nrm, prof in _side_profiles(img, o, offs, t):
        inner = float(np.median(prof[:, int(0.06 * H):]))                    # kaart (dieper naar binnen)
        shift = 0.0
        if inner > 60:
            ks = []
            hi = 0.7 * inner
            for i in range(n):
                p = prof[i]
                k = next((j for j in range(0, D) if p[j:j + 5].mean() >= hi), None)
                if k is not None and k >= 4 and np.median(p[:k - 1]) < 0.5 * inner:
                    ks.append(k)
                elif k is not None:
                    ks.append(0)
            if len(ks) >= 0.6 * n:
                ks = np.array(ks)
                if (ks >= 4).mean() >= 0.6:
                    shift = float(np.median(ks[ks >= 4]))
        lines.append((a + shift * nrm, d))
    top, right, bottom, left = lines
    return np.array([_intersect(top, left), _intersect(top, right), _intersect(bottom, right),
                     _intersect(bottom, left)], np.float32)


def _extend_to_plate(img, pts, max_frac=0.045, n=48):
    """
    Grijze/zilveren kaartrand (nieuwere kaarten): de randzoeker kiest soms de overgang grijs -> geel (binnenkant
    van de rand) i.p.v. grijs -> zwarte plaat (de echte kaartrand). Per zijde kijken we daarom naar buiten: zolang
    het nog duidelijk lichter is dan de zwarte plaat, hoort het bij de kaart. Ligt bij de meeste meetpunten de
    overgang naar 'plaat' een stuk verder naar buiten, dan schuift die zijde mee. Retourneert nieuwe hoekpunten.
    """
    o = order_corners(pts).astype(np.float64)
    H = (np.linalg.norm(o[3] - o[0]) + np.linalg.norm(o[2] - o[1])) / 2
    D = max(6, int(max_frac * H))
    v = cv2.GaussianBlur(img, (0, 0), 1.2).max(axis=2).astype(np.float32)      # helderheid (HSV-V)
    hh, ww = v.shape
    c = o.mean(axis=0)
    sides = [(o[0], o[1]), (o[1], o[2]), (o[2], o[3]), (o[3], o[0])]          # boven, rechts, onder, links
    t = np.linspace(0.15, 0.85, n)
    offs = np.arange(-3, D + 30, 1.0)
    lines = []
    for a, b in sides:
        d = (b - a) / (np.linalg.norm(b - a) + 1e-9)
        nrm = np.array([-d[1], d[0]])
        if (a + b) / 2 @ nrm - c @ nrm < 0:
            nrm = -nrm                                                          # normaal naar buiten
        base = a[None, :] + t[:, None] * (b - a)[None, :]
        P_ = base[:, None, :] + offs[None, :, None] * nrm[None, None, :]
        mx = np.clip(P_[..., 0], 0, ww - 1.001).astype(np.float32)
        my = np.clip(P_[..., 1], 0, hh - 1.001).astype(np.float32)
        prof = cv2.remap(v, mx, my, cv2.INTER_LINEAR)                           # (n, len(offs))
        inside = (P_[..., 0] >= 0) & (P_[..., 0] < ww) & (P_[..., 1] >= 0) & (P_[..., 1] < hh)
        far = prof[:, offs >= D][inside[:, offs >= D]]
        shift = 0.0
        if far.size > n:
            plate = float(np.percentile(far, 30))                               # niveau van de zwarte plaat
            card = float(np.median(prof[:, (offs >= -3) & (offs <= -1)]))       # kaart net binnen de rand
            thr = max(plate + 25.0, plate * 1.8)
            if card > thr + 20:                                                 # alleen als kaart en plaat te scheiden zijn
                k0 = int(np.searchsorted(offs, 1.0))
                ends = []
                for i in range(n):
                    below = np.nonzero(prof[i, k0:] < thr)[0]
                    ends.append(offs[k0 + below[0]] if len(below) else np.inf)
                ends = np.array(ends)
                ok = np.isfinite(ends) & (ends <= D)
                if ok.mean() >= 0.6:
                    s = float(np.median(ends[ok])) - 1.0                        # laatste 'lichte' pixel = kaartrand
                    if s >= max(4.0, 0.006 * H):                     # kleine verschillen = ruis
                        shift = s
        lines.append((a + shift * nrm, d))
    top, right, bottom, left = lines
    new = np.array([_intersect(top, left), _intersect(top, right), _intersect(bottom, right),
                    _intersect(bottom, left)], np.float32)
    return new


# --------------------------------------------------------------------------------------------------------------
# Hoekpunten -> rechtgezette kaart
# --------------------------------------------------------------------------------------------------------------


def order_corners(pts):
    """Sorteert 4 punten als: linksboven, rechtsboven, rechtsonder, linksonder."""
    pts = np.asarray(pts, np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    dd = np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(dd)],
                     pts[np.argmax(s)], pts[np.argmax(dd)]], dtype=np.float32)


def warp_card(image, corners):
    """Perspective transform naar vaste CARD_W x CARD_H."""
    dst = np.array([[0, 0], [CARD_W - 1, 0], [CARD_W - 1, CARD_H - 1], [0, CARD_H - 1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(corners, dst)
    return cv2.warpPerspective(image, M, (CARD_W, CARD_H), flags=cv2.INTER_CUBIC)


def _corners_ok(pts, conf):
    if pts is None or conf < MIN_CONFIDENCE:
        return None
    pts = order_corners(pts)
    # sanity check: verhouding moet op een kaart lijken
    w = (np.linalg.norm(pts[1] - pts[0]) + np.linalg.norm(pts[2] - pts[3])) / 2
    h = (np.linalg.norm(pts[3] - pts[0]) + np.linalg.norm(pts[2] - pts[1])) / 2
    if h <= 0 or abs(w / h - CARD_ASPECT) > 0.08:
        return None
    return pts


def find_card_corners(image, log=None):
    """Retourneert 4 hoekpunten (LB, RB, RO, LO) of None als de detectie onbetrouwbaar is.
    Lukt het niet op volle resolutie, dan wordt het ook op een verkleind beeld geprobeerd (zoals het live beeld,
    dat daar betrouwbaarder is: minder ruis/glans), en daarna op volle resolutie fijn bijgelegd."""
    try:
        pts, conf, _ = find_corners(image)
    except Exception:
        pts, conf = None, 0.0
    ok = _corners_ok(pts, conf)
    if ok is not None:
        return ok
    best = None
    for side in (960, 1280, 640):
        s = min(1.0, side / max(image.shape[:2]))
        if s >= 0.999:
            continue
        small = cv2.resize(image, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        try:
            p2, c2, _ = find_corners(small)
        except Exception:
            continue
        p2 = _corners_ok(p2 / s if p2 is not None else None, c2)
        if p2 is None:
            continue
        try:
            out = _refine_rect(image, _rect_from_pts(p2), bands=(0.008, 0.005))
            if out is not None and out[0] is not None and out[1] >= MIN_CONFIDENCE:
                fine = order_corners(out[0])
                if np.abs(fine - p2).max() <= 0.01 * max(image.shape[:2]):
                    p2 = fine
        except (cv2.error, np.linalg.LinAlgError):
            pass
        if best is None or c2 > best[1]:
            best = (p2, c2)
        if c2 >= 0.85:
            break
    if best is not None:
        LAST_INFO["via"] = str(LAST_INFO.get("via", "")) + "+verkleind"
        return best[0]
    return None


def normalize_card(img):
    """Kaart zoeken en rechtzetten. Retourneert (genormaliseerde kaart, hoekpunten)."""
    corners = find_card_corners(img)
    if corners is None:
        raise RuntimeError("Kaartcontour niet betrouwbaar gevonden - ligt de kaart binnen het gele kader op de plaat?")
    return warp_card(img, corners), corners


def corners_from_prior(image, prior, min_support=0.8):
    """
    Zoekt de kaart rond een eerder bekende positie (rig: de kaart ligt steeds vrijwel op dezelfde plek, ook bij
    een andere kantelhoek). Veel sneller dan de volledige zoektocht. Retourneert (hoekpunten, ondersteuning),
    of (None, ondersteuning) als het resultaat onbetrouwbaar is.
    """
    p = order_corners(prior)
    top, bot = p[1] - p[0], p[2] - p[3]
    lef, rig_ = p[3] - p[0], p[2] - p[1]
    W = (np.linalg.norm(top) + np.linalg.norm(bot)) / 2
    H = (np.linalg.norm(lef) + np.linalg.norm(rig_)) / 2
    th = float(np.arctan2(top[1] + bot[1], top[0] + bot[0]))
    c = p.mean(axis=0)
    try:
        out = _refine_rect(image, (float(c[0]), float(c[1]), float(W), float(H), th))
    except (cv2.error, np.linalg.LinAlgError):
        return None, 0.0
    if out is None:
        return None, 0.0
    pts, support, _ = out
    pts = order_corners(pts)
    w = (np.linalg.norm(pts[1] - pts[0]) + np.linalg.norm(pts[2] - pts[3])) / 2
    h = (np.linalg.norm(pts[3] - pts[0]) + np.linalg.norm(pts[2] - pts[1])) / 2
    if support < min_support or h <= 0 or abs(w / h - CARD_ASPECT) > 0.08:
        return None, float(support)
    return pts, float(support)


def corners_by_homography(ref_img, ref_corners, img, min_inliers=25):
    """Kaarthoeken in een gekantelde opname via beeldkenmerken (SIFT) binnen de kaart: de kaart is vlak, dus
    referentie -> opname is een homografie. Werkt ook als de randen van de kaart slecht zichtbaar zijn."""
    def gray(a):
        g = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
        return cv2.createCLAHE(2.0, (8, 8)).apply(g)
    mask = np.zeros(ref_img.shape[:2], np.uint8)
    cv2.fillConvexPoly(mask, order_corners(ref_corners).astype(np.int32), 255)
    mask = cv2.erode(mask, np.ones((15, 15), np.uint8))
    sift = cv2.SIFT_create(nfeatures=4000)
    k1, d1 = sift.detectAndCompute(gray(ref_img), mask)
    # zoekgebied in de opname: rond de referentiekaart (ruim, de kaart verschuift bij kantelen)
    x0, y0 = ref_corners.min(0)
    x1, y1 = ref_corners.max(0)
    px, py = 0.25 * (x1 - x0), 0.25 * (y1 - y0)
    m2 = np.zeros(img.shape[:2], np.uint8)
    m2[int(max(0, y0 - py)):int(y1 + py), int(max(0, x0 - px)):int(x1 + px)] = 255
    k2, d2 = sift.detectAndCompute(gray(img), m2)
    if d1 is None or d2 is None or len(k1) < 10 or len(k2) < 10:
        return None, 0
    matches = cv2.BFMatcher(cv2.NORM_L2).knnMatch(d1, d2, k=2)
    good = [m for m, n in (p for p in matches if len(p) == 2) if m.distance < 0.75 * n.distance]
    if len(good) < min_inliers:
        return None, len(good)
    src = np.float32([k1[m.queryIdx].pt for m in good])
    dst = np.float32([k2[m.trainIdx].pt for m in good])
    H, inl = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
    if H is None or int(inl.sum()) < min_inliers:
        return None, 0 if inl is None else int(inl.sum())
    pts = cv2.perspectiveTransform(order_corners(ref_corners).reshape(-1, 1, 2).astype(np.float32), H).reshape(-1, 2)
    return pts.astype(np.float32), int(inl.sum())


# --------------------------------------------------------------------------------------------------------------
# Opnames onderling uitlijnen (subpixel, ECC op randsterkte)
# --------------------------------------------------------------------------------------------------------------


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
