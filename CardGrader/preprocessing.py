"""
Fase A: kaartdetectie + perspective transform.

Aanpak (onafhankelijk van achtergrondkleur):
 1. Uniforme balken langs de beeldrand (bv. witte/zwarte opvulling) wegsnijden.
 2. Grof zoeken naar een rechthoek met kaartverhouding 63:88 waarvan de omtrek de sterkste
    randgradiënt heeft (coarse-to-fine, hoek -20..+20 graden).
 3. Per zijde verfijnen: meetpunten stemmen (mini-Hough over positie + kleine hoek) op een
    randlijn; de BUITENSTE goed ondersteunde lijn wordt gekozen, zodat de kaartrand
    wordt gevonden en niet de binnenrand van een holo/gekleurde rand. Daarna lijnfit.
 4. Vier lijnen snijden -> vier hoekpunten -> perspective transform.
"""
import cv2
import numpy as np
from config import CARD_W, CARD_H


CARD_ASPECT = 63 / 88          # breedte / hoogte van een TCG-kaart
SEARCH_SIZE = 500               # werkresolutie voor zoeken
MIN_FRAC = 0.5                  # kaart is minstens 50% van de lange zijde van de foto
SIZE_BONUS = 60.0
MIN_EDGE = 30.0
LAST_INFO = {}                  # info over de laatste detectie: confidence, flatness (afwijking/kaartbreedte)
EARLY_ACCEPT = 0.9
MIN_CONFIDENCE = 0.75           # onder deze randondersteuning beschouwen we de detectie als mislukt
EDGE_SPAN = 3
ASPECT_TOL = 0.035
EDGE_CAP = 90.0
RING_PENALTY = 0.8              # de ring net buiten de kaart mag geen rand bevatten
RING_FRAC = 0.02
CORNER_SKIP = 0.14              # negeer afgeronde hoeken (fractie van zijdelengte)


def _grad_maps(small):
    """Gradient per kleurkanaal (Gx, Gy) -> lijst van 3 paren."""
    s = cv2.GaussianBlur(small, (0, 0), 1.2).astype(np.float32)
    gx = [cv2.Sobel(s[:, :, c], cv2.CV_32F, 1, 0, ksize=3) for c in range(3)]
    gy = [cv2.Sobel(s[:, :, c], cv2.CV_32F, 0, 1, ksize=3) for c in range(3)]
    return gx, gy


def _proj_map(gx, gy, theta):
    """Gradient-sterkte loodrecht op een lijn met richting theta (max over kanalen), licht verbreed."""
    # normaal op richting (cos t, sin t)  ->  (-sin t, cos t)
    nx, ny = -np.sin(theta), np.cos(theta)
    p = np.max([np.abs(nx * a + ny * b) for a, b in zip(gx, gy)], axis=0)
    p = np.minimum(p, EDGE_CAP)
    return cv2.dilate(p, np.ones((7, 7), np.uint8))


def _side_points(W, H, n=60):
    """Meetpunten op de 4 zijden van een rechthoek rond (0,0), hoeken uitgesloten.
    Retourneert (pts_h, pts_v): bovenste/onderste zijde en linker/rechter zijde."""
    t = np.linspace(CORNER_SKIP, 1 - CORNER_SKIP, n)
    xs = (t - 0.5) * W
    ys = (t - 0.5) * H
    top = np.stack([xs, np.full(n, -H / 2)], 1)
    bot = np.stack([xs, np.full(n, H / 2)], 1)
    lef = np.stack([np.full(n, -W / 2), ys], 1)
    rig = np.stack([np.full(n, W / 2), ys], 1)
    return np.vstack([top, bot]), np.vstack([lef, rig])


def _score(maps, centers, W, H, theta, shape, outside_val=0.0, out_pen=3.0):
    """Score voor een set middelpunten (M,2) bij gegeven W,H,theta. Hoger = beter."""
    c, s = np.cos(theta), np.sin(theta)
    R = np.array([[c, -s], [s, c]])
    ph, pv = _side_points(W, H)
    ph = ph @ R.T
    pv = pv @ R.T
    mh, mv = maps
    h, w = shape
    out = np.zeros(len(centers))
    for pts, m in ((ph, mh), (pv, mv)):
        xy = centers[:, None, :] + pts[None, :, :]
        xi = np.rint(xy[..., 0]).astype(int)
        yi = np.rint(xy[..., 1]).astype(int)
        inside = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
        vals = np.where(inside, m[np.clip(yi, 0, h - 1), np.clip(xi, 0, w - 1)], outside_val)
        # ongeveer de helft van de beste metingen telt: robuust voor een zwakke zijde
        out += np.sort(vals, axis=1)[:, vals.shape[1] // 4:].mean(axis=1)
        out -= out_pen * (~inside).mean(axis=1)
    return out


def _ridge_score(maps, centers, W, H, theta, shape):
    d = RING_FRAC * max(W, H)
    s0 = _score(maps, centers, W, H, theta, shape)
    so = _score(maps, centers, W + 2 * d, H + 2 * d, theta, shape, 0.0, 0.0)
    return s0 - RING_PENALTY * so


def _find_rect(img):
    h0, w0 = img.shape[:2]
    sc = SEARCH_SIZE / max(h0, w0)
    small = cv2.resize(img, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
    h, w = small.shape[:2]
    gx, gy = _grad_maps(small)

    cache = {}
    def maps_for(theta):
        key = round(theta, 4)
        if key not in cache:
            cache[key] = (_proj_map(gx, gy, theta), _proj_map(gx, gy, theta + np.pi / 2))
        return cache[key]

    # --- grof zoeken ---
    gxs = np.arange(0.2 * w, 0.8 * w + 1, max(4, w * 0.035))
    gys = np.arange(0.2 * h, 0.8 * h + 1, max(4, h * 0.035))
    centers = np.array([(x, y) for y in gys for x in gxs])
    best = (-1e9, None)
    Hs = np.linspace(MIN_FRAC * max(h, w), 1.05 * max(h, w), 10)
    for th_deg in np.arange(-20, 20.1, 1.0):
        th = np.radians(th_deg)
        m = maps_for(th)
        for Hc in Hs:
            Wc = Hc * CARD_ASPECT
            sc_ = _score(m, centers, Wc, Hc, th, (h, w)) + SIZE_BONUS * Hc / max(h, w)
            i = int(np.argmax(sc_))
            if sc_[i] > best[0]:
                best = (sc_[i], (centers[i, 0], centers[i, 1], Wc, Hc, th))

    # --- fijn zoeken (coordinate descent) ---
    cx, cy, Wc, Hc, th = best[1]
    step = [3.0, 3.0, 3.0, 3.0, np.radians(1.0)]
    cur = best[0]
    for _ in range(40):
        improved = False
        for k in range(5):
            for sgn in (+1, -1):
                p = [cx, cy, Wc, Hc, th]
                p[k] += sgn * step[k]
                if not (CARD_ASPECT - ASPECT_TOL <= p[2] / p[3] <= CARD_ASPECT + ASPECT_TOL):
                    continue
                m = maps_for(p[4])
                v = _score(m, np.array([[p[0], p[1]]]), p[2], p[3], p[4], (h, w))[0] + SIZE_BONUS * p[3] / max(h, w)
                if v > cur + 1e-6:
                    cur = v; cx, cy, Wc, Hc, th = p; improved = True
        if not improved:
            step = [s_ * 0.5 for s_ in step]
            if step[0] < 0.4: break
    return (cx / sc, cy / sc, Wc / sc, Hc / sc, th), cur


import threading as _threading
_BLUR_CACHE = _threading.local()      # per draad: live-detectie en analyse lopen tegelijk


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


def trim_uniform_borders(img, std_max=1.5, min_frac=0.06, extra=5):
    """Snijdt echte foto-balken weg: PERFECT egale (std < 1.5) witte of zwarte rijen/kolommen langs de
    beeldrand (digitale opvulling, >= min_frac van de afmeting), plus een kleine marge tegen JPEG-ringing.
    Een gewone achtergrond (ook een egale, matte) heeft sensorruis en/of een andere kleur en wordt NIET
    weggesneden; anders zou de marge in de kaartrand zelf snijden."""
    h, w = img.shape[:2]
    g = img.astype(np.float32).mean(axis=2)
    colstd, rowstd = g.std(axis=0), g.std(axis=1)
    colmean, rowmean = g.mean(axis=0), g.mean(axis=1)

    def run(std, mean):
        i = 0
        while i < len(std) // 3 and std[i] < std_max and (mean[i] > 240 or mean[i] < 8):
            i += 1
        return i

    def cut(n, total):
        return n + extra if n >= min_frac * total else 0

    l, r = cut(run(colstd, colmean), w), cut(run(colstd[::-1], colmean[::-1]), w)
    t, b = cut(run(rowstd, rowmean), h), cut(run(rowstd[::-1], rowmean[::-1]), h)
    return img[t:h - b, l:w - r], (l, t)


LAST_PLATE = {"bbox": None}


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
    LAST_PLATE["bbox"] = None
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
    LAST_PLATE["bbox"] = None
    return best[1]


def _dark_threshold(v):
    """Drempel 'plaat = donker', aangepast aan de belichting: net boven het donkerste niveau in het midden
    van het beeld (de plaat), begrensd door config.DARK_V_MAX."""
    import config as C
    H, W = v.shape
    c = v[int(0.15 * H):int(0.85 * H), int(0.25 * W):int(0.75 * W)]
    p10 = float(np.percentile(c, 10))
    return float(np.clip(2.2 * p10 + 15, 28, _DARK_CAP[0] or C.DARK_V_MAX))


_DARK_CAP = [None]      # tijdelijke hogere bovengrens bij een fel verlichte (glanzende) plaat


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
    import config as C
    LAST_PLATE["bbox"] = None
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
        if sel:
            m_ = np.isin(lab, sel)
            ys_, xs_ = np.nonzero(m_)
            LAST_PLATE["bbox"] = (xs_.min() / s, ys_.min() / s, (xs_.max() + 1) / s, (ys_.max() + 1) / s)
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


def find_corners(img_full):
    import config as C
    LAST_INFO["via"] = "generic"
    if getattr(C, "DARK_PLATE", False):
        rect = _dark_plate_rect(img_full)
        if rect is not None:
            try:
                # smalle zoekband: de plaatrand/schaduw vlak naast de kaart mag niet als kaartrand gekozen worden
                out = _refine_rect(img_full, rect, bands=(0.015, 0.008, 0.005))
            except (cv2.error, np.linalg.LinAlgError):
                out = None
            if out is not None:
                # verfijning mag niet ver van het (betrouwbare) plaatgat afwijken
                box = order_corners(cv2.boxPoints(((rect[0], rect[1]), (rect[2], rect[3]), np.rad2deg(rect[4]))).astype(np.float32))
                if np.abs(order_corners(out[0]) - box).max() > 0.03 * rect[3]:
                    # misschien perspectief (gekantelde plaat): ruimere verfijning proberen, anders het plaatgat
                    try:
                        out2 = _refine_rect(img_full, rect)
                    except (cv2.error, np.linalg.LinAlgError):
                        out2 = None
                    if (out2 is not None and out2[1] >= MIN_CONFIDENCE
                            and np.abs(order_corners(out2[0]) - box).max() <= 0.06 * rect[3]):
                        out = out2
                    else:
                        out = (box, max(out[1], MIN_CONFIDENCE), out[2])
            if out is not None and out[1] >= MIN_CONFIDENCE:
                pts, support, flat = out
                wpx = (np.linalg.norm(pts[1] - pts[0]) + np.linalg.norm(pts[2] - pts[3])) / 2
                LAST_INFO.update(confidence=float(support), flatness=float(flat / max(wpx, 1)), via="dark_plate")
                return pts, support, rect
        elif LAST_PLATE.get("bbox") is not None:
            # donkere kaart (full art) op de zwarte plaat: kaart en plaat niet te scheiden op helderheid.
            # Zoek dan de kaartrechthoek binnen de plaat (de buitenrand van de plaat valt buiten het venster).
            x0, y0, x1, y1 = LAST_PLATE["bbox"]
            ix, iy = 0.05 * (x1 - x0), 0.05 * (y1 - y0)
            X0, Y0 = int(max(0, x0 + ix)), int(max(0, y0 + iy))
            X1, Y1 = int(min(img_full.shape[1], x1 - ix)), int(min(img_full.shape[0], y1 - iy))
            if X1 - X0 > 50 and Y1 - Y0 > 50:
                try:
                    pts, score, rect, flat = _find_corners_core(img_full[Y0:Y1, X0:X1])
                except (cv2.error, ValueError, np.linalg.LinAlgError):
                    pts = None
                if pts is not None and score >= MIN_CONFIDENCE:
                    LAST_INFO.update(confidence=float(score), flatness=float(flat), via="plate_crop")
                    return pts + np.array([X0, Y0], np.float32), score, rect
    img, (ox, oy) = trim_uniform_borders(img_full)
    pts, score, rect, flat = _find_corners_core(img)
    LAST_INFO.update(confidence=float(score), flatness=float(flat))
    return pts + np.array([ox, oy], np.float32), score, rect


def _color_rect(img):
    """Kandidaat 2: kaart = alles wat niet op de achtergrond (randstrook, k-means in Lab) lijkt."""
    h0, w0 = img.shape[:2]
    sc = 500 / max(h0, w0)
    sm = cv2.GaussianBlur(cv2.resize(img, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA), (5, 5), 0)
    lab = cv2.cvtColor(sm, cv2.COLOR_BGR2LAB).astype(np.float32)
    H, W = lab.shape[:2]
    b = max(3, int(0.02 * min(H, W)))
    strip = np.concatenate([lab[:b].reshape(-1, 3), lab[-b:].reshape(-1, 3),
                            lab[:, :b].reshape(-1, 3), lab[:, -b:].reshape(-1, 3)])
    cv2.setRNGSeed(0)                # deterministische k-means
    _, _, cent = cv2.kmeans(strip, 3, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5),
                            3, cv2.KMEANS_PP_CENTERS)
    d = np.min([np.linalg.norm(lab - c, axis=2) for c in cent], axis=0)
    _, m = cv2.threshold(np.clip(d * 5, 0, 255).astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return None
    c = max(cs, key=cv2.contourArea)
    if cv2.contourArea(c) < 0.1 * H * W:
        return None
    (cx, cy), (rw, rh), ang = cv2.minAreaRect(c)
    if rw > rh:                      # zorg dat 'W' de korte zijde is (portret)
        rw, rh, ang = rh, rw, ang + 90
    th = np.radians(ang)
    th = (th + np.pi / 2) % np.pi - np.pi / 2
    return (cx / sc, cy / sc, rw / sc, rh / sc, th)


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


def _find_corners_core(img):
    """Probeert meerdere startkandidaten, verfijnt ze en kiest die met de meeste randondersteuning."""
    grad_rect, score = _find_rect(img)

    def candidates():
        yield grad_rect
        try:
            cr = _color_rect(img)
        except cv2.error:
            cr = None
        if cr is not None:
            yield cr

    best = None
    for rect in candidates():
        if best is not None and best[0] >= EARLY_ACCEPT:      # eerste kandidaat was al overtuigend
            break
        out = _refine_rect(img, rect)
        if out is None:
            continue
        pts, support, flat = out
        w = (np.linalg.norm(pts[1] - pts[0]) + np.linalg.norm(pts[2] - pts[3])) / 2
        h = (np.linalg.norm(pts[3] - pts[0]) + np.linalg.norm(pts[2] - pts[1])) / 2
        asp_err = abs(w / max(h, 1) - CARD_ASPECT)
        q = support - 3.0 * max(0.0, asp_err - 0.03)           # straf een afwijkende kaartverhouding
        if best is None or q > best[0]:
            best = (q, pts, rect, flat / max(w, 1))
    if best is None:
        cx, cy, W, H, th = grad_rect
        c, s = np.cos(th), np.sin(th)
        R = np.array([[c, -s], [s, c]])
        pts = (np.array([[-W/2, -H/2], [W/2, -H/2], [W/2, H/2], [-W/2, H/2]]) @ R.T) + [cx, cy]
        return pts.astype(np.float32), 0.0, grad_rect, 1.0
    return best[1], best[0], best[2], best[3]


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


def find_card_corners(image):
    """Retourneert 4 hoekpunten (LB, RB, RO, LO) of None als de detectie onbetrouwbaar is."""
    try:
        pts, conf, _ = find_corners(image)
    except Exception:
        return None
    if conf < MIN_CONFIDENCE:
        return None
    pts = order_corners(pts)
    # sanity check: verhouding moet op een kaart lijken
    w = (np.linalg.norm(pts[1] - pts[0]) + np.linalg.norm(pts[2] - pts[3])) / 2
    h = (np.linalg.norm(pts[3] - pts[0]) + np.linalg.norm(pts[2] - pts[1])) / 2
    if h <= 0 or abs(w / h - CARD_ASPECT) > 0.08:
        return None
    return pts


def manual_corners(image, window="Klik 4 hoeken (LB, RB, RO, LO) - Esc = annuleren"):
    """Fallback: de gebruiker klikt zelf de 4 kaarthoeken aan. Retourneert hoekpunten of None."""
    h, w = image.shape[:2]
    scale = min(1.0, 900 / max(h, w))
    view = cv2.resize(image, None, fx=scale, fy=scale)
    pts = []

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(pts) < 4:
            pts.append((x / scale, y / scale))
            cv2.circle(view, (x, y), 5, (0, 255, 0), -1)
            cv2.imshow(window, view)

    cv2.imshow(window, view)
    cv2.setMouseCallback(window, on_mouse)
    while len(pts) < 4:
        if cv2.waitKey(30) == 27:
            cv2.destroyWindow(window)
            return None
    cv2.destroyWindow(window)
    return order_corners(np.array(pts, np.float32))


def normalize_card(image_path, allow_manual=False):
    """Volledige Fase A: laad, detecteer, warp. Retourneert (genormaliseerde kaart, hoekpunten)."""
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(image_path)
    corners = find_card_corners(img)
    if corners is None and allow_manual:
        corners = manual_corners(img)
    if corners is None:
        raise RuntimeError("Kaartcontour niet betrouwbaar gevonden - controleer achtergrond/contrast "
                           "of gebruik handmatige hoekselectie.")
    return warp_card(img, corners), corners


def background_is_light(image, corners, v_min=170, s_max=45):
    """Controleert of de achtergrond rond de kaart licht/wit is (dan is witte-randdetectie onbetrouwbaar,
    want witte slijtage is dan niet te onderscheiden van de achtergrond)."""
    image, (ox, oy) = trim_uniform_borders(image)          # foto-balken zijn geen achtergrond
    corners = corners - np.array([ox, oy], np.float32)
    h, w = image.shape[:2]
    quad = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(quad, corners.astype(np.int32), 255)
    k = max(5, int(0.02 * max(h, w)))
    outside = cv2.bitwise_not(cv2.dilate(quad, np.ones((k, k), np.uint8)))
    if int((outside > 0).sum()) < 0.01 * h * w:
        return False, None                      # (bijna) geen achtergrond zichtbaar
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    v = float(np.median(hsv[:, :, 2][outside > 0]))
    s = float(np.median(hsv[:, :, 1][outside > 0]))
    return (v > v_min and s < s_max), (round(v), round(s))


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



# ---------------------------------------------------------------------------------------------------------------
# Camera 90 graden gedraaid (kaart ligt liggend in beeld): beelden rechtzetten zodat de kaart staand is.
# ---------------------------------------------------------------------------------------------------------------
_ROT = {"cw": cv2.ROTATE_90_CLOCKWISE, "ccw": cv2.ROTATE_90_COUNTERCLOCKWISE, "180": cv2.ROTATE_180}


def rotate_frame(img, rot):
    return cv2.rotate(img, _ROT[rot]) if rot in _ROT else img


def detect_rotation(img):
    """'none' als de zwarte plaat staand in beeld ligt, anders de draairichting uit config
    (CAMERA_ROTATION_AUTO_DIR). Kijkt naar de omhullende van de grote donkere stukken in het midden."""
    import config as C
    s = min(1.0, 640.0 / max(img.shape[:2]))
    small = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img
    v = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2HSV)[..., 2], (0, 0), 1.5)
    dark = (v < _dark_threshold(v)).astype(np.uint8)
    H, W = dark.shape
    n, lab, st, cent = cv2.connectedComponentsWithStats(dark, connectivity=8)
    sel = []
    for i in range(1, n):
        x, y, w_, h_, a = st[i]
        touch = int(x <= 1) + int(y <= 1) + int(x + w_ >= W - 1) + int(y + h_ >= H - 1)
        if a >= 0.02 * H * W and 0.2 * W < cent[i][0] < 0.8 * W and 0.15 * H < cent[i][1] < 0.85 * H and touch < 2:
            sel.append(i)
    if not sel:
        return "none"
    ys, xs = np.nonzero(np.isin(lab, sel))
    w, h = xs.max() - xs.min(), ys.max() - ys.min()
    rot = getattr(C, "CAMERA_ROTATION_AUTO_DIR", "ccw")
    if w <= 1.05 * h:
        return "none"
    # controle: vindt de kaartzoeker de kaart wel in de gedraaide stand (en niet in de originele)?
    if _dark_plate_rect(rotate_frame(img, rot)) is None and _dark_plate_rect(img) is not None:
        return "none"
    return rot


def camera_rotation_for(img):
    """Draaiing voor een cameraframe volgens config.CAMERA_ROTATION ('auto', 'none', 'cw', 'ccw', '180')."""
    import config as C
    rot = getattr(C, "CAMERA_ROTATION", "auto")
    return detect_rotation(img) if rot == "auto" else rot



def find_card_in_window(img, prior, pad=0.12):
    """Zoek de kaart in een venster rond een bekende positie (bv. de referentieopname): de kaart verschuift bij
    het kantelen maar blijft in de buurt. Geen achtergrond, kabels of plaatrand in het zoekgebied."""
    x0, y0 = prior.min(0)
    x1, y1 = prior.max(0)
    px, py = pad * (x1 - x0), pad * (y1 - y0)
    X0, Y0 = int(max(0, x0 - px)), int(max(0, y0 - py))
    X1, Y1 = int(min(img.shape[1], x1 + px)), int(min(img.shape[0], y1 + py))
    sub = img[Y0:Y1, X0:X1]
    try:
        pts, score, rect, flat = _find_corners_core(sub)
    except (cv2.error, ValueError, np.linalg.LinAlgError):
        return None, 0.0
    if pts is None:
        return None, 0.0
    pts = pts + np.array([X0, Y0], np.float32)
    # de kaartgrootte verandert weinig bij kantelen: te grote afwijking = verkeerde rechthoek
    def size(p):
        p = order_corners(p)
        return np.linalg.norm(p[1] - p[0]), np.linalg.norm(p[3] - p[0])
    (w0, h0), (w1, h1) = size(prior), size(pts)
    if not (0.8 < w1 / w0 < 1.15 and 0.8 < h1 / h0 < 1.15):
        return None, 0.0
    return pts, float(score)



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
