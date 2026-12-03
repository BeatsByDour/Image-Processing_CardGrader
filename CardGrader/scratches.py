import cv2
import config as C
import numpy as np
from config import (
    VAR_RIDGE_SIGMA, VAR_LINE_LEN, VAR_SCORE_THR, VAR_MIN_LEN, VAR_MIN_ASPECT, VAR_NOISE_SIGMA, VAR_EDGE_MARGIN, VAR_JOIN_GAP, VAR_MAX_CHROMA, VAR_TRACE_FRAC, VAR_MAX_ASYM, VAR_GLINT_MIN, CREASE_MIN_FRAC, CREASE_MIN_RIDGE, CREASE_MIN_SPAN, PX_PER_MM,
    SCRATCH_MIN_AREA, SCRATCH_MAX_AREA, SCRATCH_MIN_ASPECT,
    SCRATCH_DOG_SIGMA1, SCRATCH_DOG_SIGMA2,
    SCRATCH_OTSU_SCALE, SCRATCH_EDGE_MARGIN,
    STACK_DOG_SIGMA, STACK_REF_QUANTILE, STACK_NOISE_SIGMA, STACK_SCORE_THR,
    STACK_SEED_FACTOR, STACK_LINE_LEN, STACK_ALIGN_TOL, STACK_SOFT_EDGE, STACK_SOFT_EDGE_GRAD, STACK_MIN_LEN, STACK_EDGE_DILATE, STACK_EDGE_GRAD,
)


def _shape_ok(c):
    area = cv2.contourArea(c)
    if not (SCRATCH_MIN_AREA <= area <= SCRATCH_MAX_AREA):
        return False
    x, y, w, h = cv2.boundingRect(c)
    aspect = max(w, h) / max(min(w, h), 1)
    return aspect >= SCRATCH_MIN_ASPECT


def _ignore_border(mask, margin=SCRATCH_EDGE_MARGIN):
    h, w = mask.shape
    m = int(min(w, h) * margin)
    mask[:m, :] = 0; mask[-m:, :] = 0
    mask[:, :m] = 0; mask[:, -m:] = 0
    return mask


def _scratch_mask(gray):
    """Bouwt een binair masker van krasachtige structuren via DoG + Otsu."""
    b1 = cv2.GaussianBlur(gray, (0, 0), SCRATCH_DOG_SIGMA1)
    b2 = cv2.GaussianBlur(gray, (0, 0), SCRATCH_DOG_SIGMA2)
    dog = cv2.absdiff(b1, b2)

    # Otsu-drempel, geschaald voor extra gevoeligheid
    otsu_val, _ = cv2.threshold(dog, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thr = int(otsu_val * SCRATCH_OTSU_SCALE)
    _, th = cv2.threshold(dog, thr, 255, cv2.THRESH_BINARY)
    th = _ignore_border(th)
    return th


def detect_scratches_single(glare_image):
    """Basis: krassen op één strijklichtfoto."""
    gray = cv2.cvtColor(glare_image, cv2.COLOR_BGR2GRAY)
    mask = _scratch_mask(gray)
    contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    scratches = [c for c in contours if _shape_ok(c)]
    return scratches, mask


def detect_scratches_dual(glare_a, glare_b, match_dist=6):
    """
    Dual-glare: krassen moeten in BEIDE opnames op ongeveer dezelfde
    locatie liggen. Filtert reflecties weg die enkel in één opname zitten.
    """
    gray_a = cv2.cvtColor(glare_a, cv2.COLOR_BGR2GRAY)
    gray_b = cv2.cvtColor(glare_b, cv2.COLOR_BGR2GRAY)

    mask_a = _scratch_mask(gray_a)
    mask_b = _scratch_mask(gray_b)

    # Dilateer mask_b licht zodat kleine uitlijningsfouten getolereerd worden
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                       (2 * match_dist + 1, 2 * match_dist + 1))
    mask_b_dil = cv2.dilate(mask_b, kernel)

    # Alleen krassen die in A én in de buurt in B voorkomen
    mask_dual = cv2.bitwise_and(mask_a, mask_b_dil)

    contours, _ = cv2.findContours(mask_dual, cv2.RETR_LIST,
                                   cv2.CHAIN_APPROX_SIMPLE)
    scratches = [c for c in contours if _shape_ok(c)]
    return scratches, mask_dual


def draw_scratches(base_image, scratches, mask=None):
    """Rode contour om elke kras, optioneel masker als achtergrond."""
    out = base_image.copy()
    if mask is not None:
        overlay = out.copy()
        overlay[mask > 0] = (0, 0, 255)
        out = cv2.addWeighted(overlay, 0.35, out, 0.65, 0)
    cv2.drawContours(out, scratches, -1, (0, 0, 255), 2)
    return out


# ============================================================================================
# Meerhoeken-detectie (rig): krassen zijn hoek-/lichtafhankelijk, de print is dat niet
# ============================================================================================
def _flat_field(gray):
    """Gladde belichtingsverloop eruit delen: lokale contrast blijft, helderheidsverschillen tussen opnames niet."""
    return gray / (cv2.GaussianBlur(gray, (0, 0), 25) + 0.05)


def _thin_line_response(ff):
    s1, s2 = STACK_DOG_SIGMA
    return cv2.GaussianBlur(ff, (0, 0), s1) - cv2.GaussianBlur(ff, (0, 0), s2)


def _line_integrate(R, valid, length=STACK_LINE_LEN, n_orient=16):
    """Gemiddelde van R langs lijnstukjes in n_orient richtingen (max): lijnen steken boven ruis uit."""
    Rv = R * valid
    wv = valid.astype(np.float32)
    best = np.zeros_like(R)
    for k in range(n_orient):
        th = np.pi * k / n_orient
        ker = np.zeros((length, length), np.float32)
        c = length // 2
        cv2.line(ker, (int(round(c - c * np.cos(th))), int(round(c - c * np.sin(th)))),
                 (int(round(c + c * np.cos(th))), int(round(c + c * np.sin(th)))), 1.0, 1)
        a = cv2.filter2D(Rv, -1, ker)
        b = cv2.filter2D(wv, -1, ker) + 1e-3
        best = np.maximum(best, a / b)
    return best * (cv2.GaussianBlur(wv, (0, 0), 2.0) > 0.9)


def stack_residual(cards):
    """
    Per pixel hoe sterk een dunne lijn in SOMMIGE opnames afwijkt van de referentie over alle opnames.
    Vaste print (tekst, kader) staat in alle opnames even sterk -> residu ~ 0. Een kras die alleen onder
    bepaalde hoek of lichtrichting oplicht -> groot residu. Retourneert (R, medianbeeld, verzadigd-masker).
    """
    grays = [cv2.cvtColor(c, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0 for c in cards]
    ffs = [_flat_field(g) for g in grays]
    D = np.stack([_thin_line_response(f) for f in ffs])
    q = STACK_REF_QUANTILE
    # Tolerantie voor uitlijnfouten: de referentie wordt uit lokaal gedilateerde (lo) / geërodeerde (hi) responsen
    # gehaald, zodat een vaste printrand die 1-2 px verschuift niet als kras telt.
    t = STACK_ALIGN_TOL
    kt = np.ones((2 * t + 1, 2 * t + 1), np.uint8)
    Dmax = np.stack([cv2.dilate(d, kt) for d in D]) if t > 0 else D
    Dmin = np.stack([cv2.erode(d, kt) for d in D]) if t > 0 else D
    lo = np.quantile(Dmax, q, axis=0)
    hi = np.quantile(Dmin, 1.0 - q, axis=0)
    R = np.maximum((D - lo).max(axis=0), (hi - D).max(axis=0))
    sat = (np.max(np.stack(grays), axis=0) > 0.97).astype(np.uint8)
    sat = cv2.dilate(sat, np.ones((5, 5), np.uint8)) > 0
    return R, np.median(np.stack(ffs), axis=0), sat


def detect_scratches_stack(cards):
    """
    cards: lijst UITGELIJNDE genormaliseerde BGR-kaartbeelden onder verschillende kantelhoek en/of LED.
    Retourneert (krassen als contouren, masker, info). Minimaal 3 beelden nodig.
    """
    if len(cards) < 3:
        raise ValueError("Meerhoeken-krasdetectie heeft minstens 3 opnames nodig")
    h, w = cards[0].shape[:2]
    R, med_ff, sat = stack_residual(cards)

    # 1. Vaste printranden negeren: kleine uitlijnrest geeft daar nepresidu
    g = cv2.GaussianBlur(med_ff, (0, 0), 1.0)
    grad = cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3) / 8.0, cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3) / 8.0)
    k = 2 * STACK_EDGE_DILATE + 1
    edge = cv2.dilate((grad > STACK_EDGE_GRAD).astype(np.uint8), np.ones((k, k), np.uint8)) > 0

    if STACK_SOFT_EDGE:
        # zachte onderdrukking: sterke printranden (uitlijnrest) wegen weinig, matige lijnen (kreuken/krassen
        # die in elke opname een beetje zichtbaar zijn) blijven meetellen
        R = R / (1.0 + (grad / STACK_SOFT_EDGE_GRAD) ** 2)
        invalid = sat.copy()
    else:
        invalid = sat | edge
    m = int(min(w, h) * SCRATCH_EDGE_MARGIN)
    invalid[:m, :] = invalid[-m:, :] = True
    invalid[:, :m] = invalid[:, -m:] = True
    R = R.copy()
    R[invalid] = 0
    R = _line_integrate(R, ~invalid)

    # 2. Lokale ruis: holo-vlakken / drukke gebieden hebben veel residu -> hogere drempel; schone vlakken lage
    valid_vals = R[~invalid]
    gmed = float(np.median(valid_vals)) if valid_vals.size else 1e-6
    clip = float(np.percentile(valid_vals, 95)) if valid_vals.size else 1.0
    # Lokale mediaan (robuust: een kras beslaat weinig oppervlak en trekt de schatting niet omhoog)
    Rf = np.where(invalid, gmed, np.minimum(R, clip)).astype(np.float32)
    f = 4
    small = cv2.resize(Rf, (w // f, h // f), interpolation=cv2.INTER_AREA)
    q8 = np.clip(small / max(clip, 1e-9) * 255.0, 0, 255).astype(np.uint8)
    ks = 2 * int(STACK_NOISE_SIGMA * 2.5 / f) + 1
    med = cv2.medianBlur(q8, ks).astype(np.float32) / 255.0 * clip
    noise = cv2.resize(med, (w, h), interpolation=cv2.INTER_LINEAR)
    score = R / np.maximum(noise, gmed)

    # 3. Hysterese: zaadpunten (sterk) laten aangrenzende zwakkere punten meedoen
    grow = (score > STACK_SCORE_THR).astype(np.uint8)
    seed = score > STACK_SCORE_THR * STACK_SEED_FACTOR
    n, lab = cv2.connectedComponents(grow, connectivity=8)
    keep = np.zeros(n, bool)
    keep[np.unique(lab[seed])] = True
    keep[0] = False
    mask = (keep[lab]).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))

    # 4. Vorm: lang en dun
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    scratches = []
    for c in contours:
        if len(c) < 5 and cv2.contourArea(c) < SCRATCH_MIN_AREA:
            continue
        (_, _), (rw, rh), _ = cv2.minAreaRect(c)
        long_side, short_side = max(rw, rh), max(min(rw, rh), 1.0)
        if long_side >= STACK_MIN_LEN and long_side / short_side >= SCRATCH_MIN_ASPECT:
            scratches.append(c)
    info = {"frames": len(cards), "global_median_residual": gmed, "candidates": len(contours), "score": score}
    return scratches, mask, info



# ---------------------------------------------------------------------------------------------------------------
# Variatie-methode: een kras of vouw is een DUNNE, LANGE lijn die van opname tot opname anders oplicht.
# 1) per pixel: verschil tussen helderste en donkerste (lichtgenormaliseerde) opname
# 2) heldere-lijnfilter (Hessiaan) op dat variatiebeeld
# 3) gemiddelde langs lijnstukken in 24 richtingen: lijn > puntje (sterretje) of vlek (holo)
# 4) drempel t.o.v. de lokale ruis (holo-vlakken zijn drukker), hysterese, vormfilter (lang en dun)
# ---------------------------------------------------------------------------------------------------------------
_KERNEL_CACHE = {}


def _line_kernels(L, n=24):
    if (L, n) not in _KERNEL_CACHE:
        ks = []
        c = L // 2
        for k in range(n):
            th = np.pi * k / n
            ker = np.zeros((L, L), np.float32)
            cv2.line(ker, (int(round(c - c * np.cos(th))), int(round(c - c * np.sin(th)))),
                     (int(round(c + c * np.cos(th))), int(round(c + c * np.sin(th)))), 1.0, 1)
            ks.append(ker / ker.sum())
        _KERNEL_CACHE[(L, n)] = ks
    return _KERNEL_CACHE[(L, n)]


def _bright_ridge(img, s):
    b = cv2.GaussianBlur(img, (0, 0), s)
    xx = cv2.Sobel(b, cv2.CV_32F, 2, 0)
    yy = cv2.Sobel(b, cv2.CV_32F, 0, 2)
    xy = cv2.Sobel(b, cv2.CV_32F, 1, 1)
    l2 = (xx + yy) / 2 - np.sqrt(((xx - yy) / 2) ** 2 + xy ** 2)
    return np.maximum(-l2, 0) * s * s


def _norm_stack(cards):
    g = np.stack([cv2.cvtColor(c, cv2.COLOR_BGR2GRAY).astype(np.float32) for c in cards])
    return g / (cv2.GaussianBlur(g.mean(0), (0, 0), 15) + 5)[None]


def variation_map(cards, return_max=False):
    g = _norm_stack(cards)
    mx = g.max(0)
    return (mx - g.min(0), mx) if return_max else mx - g.min(0)


def _edge_asymmetry(med, c, d_in=6, d_out=9):
    """Mediaan |links - rechts| van het mediaanbeeld dwars op de lijn. Een kras/vouw ligt OP een vlak (beide
    kanten gelijk); een printrand (rand van de bol, tekstvak, kader) scheidt twee verschillende vlakken."""
    m = np.zeros(med.shape, np.uint8)
    cv2.drawContours(m, [c], -1, 255, -1)
    ys, xs = np.nonzero(m)
    if len(xs) < 10:
        return 0.0
    pts = np.stack([xs, ys], 1).astype(np.float32)
    sel = np.linspace(0, len(pts) - 1, min(150, len(pts))).astype(int)
    h, w = med.shape
    vals = []
    for i in sel:
        p = pts[i]
        nb = pts[np.abs(pts - p).max(1) < 12]
        if len(nb) < 5:
            continue
        cov = np.cov((nb - nb.mean(0)).T)
        _, vec = np.linalg.eigh(cov)
        u = vec[:, 1]
        n = np.array([-u[1], u[0]])
        a = [med[int(np.clip(p[1] + n[1] * k, 0, h - 1)), int(np.clip(p[0] + n[0] * k, 0, w - 1))] for k in range(d_in, d_out + 1)]
        b = [med[int(np.clip(p[1] - n[1] * k, 0, h - 1)), int(np.clip(p[0] - n[0] * k, 0, w - 1))] for k in range(d_in, d_out + 1)]
        vals.append(abs(np.mean(a) - np.mean(b)))
    return float(np.median(vals)) if vals else 0.0


def _abs_ridge(img, s):
    b = cv2.GaussianBlur(img, (0, 0), s)
    xx = cv2.Sobel(b, cv2.CV_32F, 2, 0)
    yy = cv2.Sobel(b, cv2.CV_32F, 0, 2)
    xy = cv2.Sobel(b, cv2.CV_32F, 1, 1)
    t = np.sqrt(((xx - yy) / 2) ** 2 + xy ** 2)
    return np.maximum(np.abs((xx + yy) / 2 + t), np.abs((xx + yy) / 2 - t)) * s * s


def scratch_response(cards, v=None):
    """Lijnsterkte-beeld voor krassen. Gekozen na vergelijking van 6 filters op gelabelde scans:
    'absridge_range' = per opname de sterkte van een dunne lijn (licht OF donker: de zwart-witte kras-rand),
    dan het verschil tussen de sterkste en zwakste opname. Een kras verandert per hoek, print niet."""
    method = getattr(C, "VAR_FILTER", "absridge_range")
    if method == "var_ridge":
        return _bright_ridge(v if v is not None else variation_map(cards), VAR_RIDGE_SIGMA)
    g = _norm_stack(cards)
    A = np.stack([_abs_ridge(x, 1.2) for x in g])
    return A.max(0) - A.min(0)


def _glints(cards, c):
    """Een kras glimt: in minstens een opname lichter dan zijn omgeving (of wisselt sterk licht/donker).
    Gedrukte donkere lijnen (contouren in de illustratie) zijn in elke opname donker -> geen kras."""
    g = _norm_stack(cards)
    m = np.zeros(g.shape[1:], np.uint8)
    cv2.drawContours(m, [c], -1, 255, -1)
    sk = cv2.erode(m, np.ones((3, 3), np.uint8)) > 0
    if sk.sum() < 10:
        sk = m > 0
    ring = (cv2.dilate(m, np.ones((13, 13), np.uint8)) > 0) & ~(cv2.dilate(m, np.ones((5, 5), np.uint8)) > 0)
    cf = np.array([float(np.median(x[sk]) - np.median(x[ring])) for x in g])
    return cf.max() >= VAR_GLINT_MIN or (cf.max() - cf.min()) >= 2.4 * VAR_GLINT_MIN


def crease_score(gmax):
    """Lijnscore voor kreuken: een vouw is in (bijna) elke opname een dunne heldere lijn -> ridge van het
    maximumbeeld, robuust genormaliseerd naar dezelfde schaal als de krasscore."""
    r = _bright_ridge(gmax, VAR_RIDGE_SIGMA)
    med = float(np.median(r))
    mad = float(np.median(np.abs(r - med))) * 1.4826 + 1e-6
    return (r - med) / mad * (VAR_SCORE_THR / 6.0)


# ---------------------------------------------------------------------------------------------------------------
# Nieuwe krasfilter ("frame_dev"): per opname en per richting een lijnfilter (tweede afgeleide loodrecht op de
# lijn, opgeteld over VAR_LINE_LEN px langs de lijn) op het log-beeld. Daarna per richting het verschil met de
# MEDIAAN over alle opnames: print (ook holo-lijnen en sterretjes) zit in bijna elke opname op dezelfde plek en
# valt weg; een kras/kreuk glimt of schaduwt maar onder een paar licht-/kantelhoeken en blijft over. Elke
# opname wordt geschaald op haar eigen ruis, zodat een korrelige (holo) opname niet alles overstemt. Tot slot
# max over opnames, en per pixel (max - mediaan) over de richtingen: alleen lijnvormige structuur telt.
# ---------------------------------------------------------------------------------------------------------------
def _dedupe(contours, shape, cover=0.6):
    order = sorted(range(len(contours)), key=lambda i: -cv2.contourArea(contours[i]))
    taken = np.zeros(shape, np.uint8)
    out = []
    for i in order:
        m = np.zeros(shape, np.uint8)
        cv2.drawContours(m, [contours[i]], -1, 1, -1)
        m = cv2.dilate(m, np.ones((7, 7), np.uint8))
        if m.sum() and (taken[m > 0] > 0).mean() >= cover:
            continue
        taken |= m
        out.append(contours[i])
    return out


def _always_visible(cards, c):
    """Lijn die in ELKE opname duidelijk lichter is dan haar omgeving = gedrukte (holo)lijn, geen kras.
    Een kras licht maar onder enkele hoeken op (in andere opnames is ze bijna onzichtbaar)."""
    m = np.zeros(cards[0].shape[:2], np.uint8)
    cv2.drawContours(m, [c], -1, 1, -1)
    core = cv2.dilate(m, np.ones((3, 3), np.uint8)) > 0
    ring = (cv2.dilate(m, np.ones((11, 11), np.uint8)) > 0) & ~(cv2.dilate(m, np.ones((5, 5), np.uint8)) > 0)
    rv = []
    for x in cards:
        g = cv2.cvtColor(x, cv2.COLOR_BGR2GRAY).astype(np.float32)
        b = float(np.median(g[ring]))
        rv.append((float(np.percentile(g[core], 80)) - b) / (b + 8))
    lo, hi = min(rv), max(rv)
    return lo >= C.VAR_DEV_PRINT_MIN and hi <= C.VAR_DEV_PRINT_RATIO * lo


def _asym_limit(c, base, use_dev):
    """'frame_dev': korte/middellange lijnen moeten aan beide kanten gelijk zijn (anders rand van een gedrukte
    boog); een lange kras mag deels langs print lopen (VAR_DEV_MAX_ASYM_LONG)."""
    if not use_dev:
        return base
    return C.VAR_DEV_MAX_ASYM_LONG if max(cv2.minAreaRect(c)[1]) >= C.VAR_DEV_LONG_LEN else base


def _use_frame_dev(cards):
    return getattr(C, "VAR_FILTER", "") == "frame_dev" and len(cards) >= getattr(C, "VAR_DEV_MIN_FRAMES", 9)


def frame_deviation_response(cards, s=None, L=None, n=16, tol=2):
    s = s or C.VAR_RIDGE_SIGMA
    L = L or VAR_LINE_LEN
    g = np.log(np.maximum(_norm_stack(cards), 0.02))
    ks = _line_kernels(L, n)
    hess = []
    for f in range(len(g)):
        b = cv2.GaussianBlur(g[f], (0, 0), s)
        hess.append((cv2.Sobel(b, cv2.CV_32F, 2, 0) * (s * s), cv2.Sobel(b, cv2.CV_32F, 1, 1) * (2 * s * s),
                     cv2.Sobel(b, cv2.CV_32F, 0, 2) * (s * s)))
    se = np.ones((2 * tol + 1, 2 * tol + 1), np.uint8)
    A = []
    for k in range(n):
        th = np.pi * k / n
        nx, ny = -np.sin(th), np.cos(th)
        R = np.stack([cv2.filter2D(xx * (nx * nx) + xy * (nx * ny) + yy * (ny * ny), -1, ks[k]) for xx, xy, yy in hess])
        F = len(R)
        med = np.partition(R, F // 2, axis=0)[F // 2] if F % 2 else np.median(R, 0)
        lo, hi = cv2.erode(med, se), cv2.dilate(med, se)      # uitlijntolerantie: print mag tol px verschuiven
        D = np.abs(R - np.clip(R, lo[None], hi[None]))
        # schaal per opname: robuuste spreiding van die opname rond de mediaan, met een vaste ondergrens
        # (anders worden op een matte, rustige kaart minieme printverschillen opgeblazen tot 'krassen')
        sc = np.median(np.abs(R - med[None])[:, ::4, ::4], axis=(1, 2), keepdims=True) * 1.4826
        D /= np.maximum(sc, C.VAR_DEV_ABS_NOISE)
        A.append(D.max(0))
    A = np.stack(A)
    return (A.max(0) - np.median(A, 0)).astype(np.float32)


def detect_scratches_variation(cards):
    """cards: uitgelijnde genormaliseerde BGR-kaartbeelden (>= 3). Retourneert (contouren, masker, info)."""
    if len(cards) < 3:
        raise ValueError("Variatie-krasdetectie heeft minstens 3 opnames nodig")
    v, gmax = variation_map(cards, return_max=True)
    h, w = v.shape
    m = int(VAR_EDGE_MARGIN * w)
    m_trace = max(3, int(0.012 * w))                  # voor het natrekken mag tot vlak bij de kaartrand
    valid = np.zeros((h, w), bool)
    valid[m_trace:h - m_trace, m_trace:w - m_trace] = True
    use_dev = _use_frame_dev(cards)
    if use_dev:
        resp = frame_deviation_response(cards)
        resp[~valid] = 0
    else:
        r = scratch_response(cards, v)
        r[~valid] = 0
        A = np.stack([cv2.filter2D(r, -1, k) for k in _line_kernels(VAR_LINE_LEN)])
        resp = A.max(0) - np.median(A, 0)             # richtingsgebonden deel
    vals = resp[valid]
    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med))) * 1.4826 + 1e-6
    if use_dev:
        mad = max(mad, C.VAR_DEV_Z_FLOOR)
    dev = np.where(valid, np.minimum(np.abs(resp - med), 2.5 * mad), 0).astype(np.float32)
    wg = cv2.GaussianBlur(valid.astype(np.float32), (0, 0), VAR_NOISE_SIGMA) + 1e-3
    local = cv2.GaussianBlur(dev, (0, 0), VAR_NOISE_SIGMA) / wg * 1.25
    z = (resp - med) / np.maximum(local, mad)
    z[~valid] = 0
    z_trace = z.copy()
    inner = np.zeros((h, w), bool)
    inner[m:h - m, m:w - m] = True
    z = np.where(inner, z, 0)

    thr = getattr(C, "VAR_DEV_SCORE_THR", VAR_SCORE_THR) if use_dev else VAR_SCORE_THR
    grow = (z > thr).astype(np.uint8)
    if use_dev:
        # rechte horizontale/verticale printlijnen (kader van de illustratie) eruit knippen, zodat een kras die
        # er vlak naast loopt niet aan het kader vastgroeit en samen met het kader weggefilterd wordt
        axis = cv2.morphologyEx(grow, cv2.MORPH_OPEN, np.ones((1, 81), np.uint8)) | \
            cv2.morphologyEx(grow, cv2.MORPH_OPEN, np.ones((81, 1), np.uint8))
        grow[cv2.dilate(axis, np.ones((5, 5), np.uint8)) > 0] = 0
    seed = (z > thr * STACK_SEED_FACTOR) & (grow > 0)
    n, lab = cv2.connectedComponents(grow, connectivity=8)
    keep = np.zeros(n, bool)
    keep[np.unique(lab[seed])] = True
    keep[0] = False
    mask = keep[lab].astype(np.uint8) * 255
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    scratches = []
    for c in contours:
        (_, _), (a, b), _ = cv2.minAreaRect(c)
        lo, sh = max(a, b), max(min(a, b), 1.0)
        if lo >= (getattr(C, "VAR_DEV_MIN_LEN", VAR_MIN_LEN) if use_dev else VAR_MIN_LEN) and lo / sh >= VAR_MIN_ASPECT:
            scratches.append(c)
    scratches = _join_pieces(scratches)
    # print (holo-bogen, gekleurde lijnen) wegfilteren: een kras glimt WIT, print-lijnen zijn gekleurd
    med_img = cv2.GaussianBlur(np.median(_norm_stack(cards), 0), (0, 0), 1.5)
    max_asym = getattr(C, "VAR_DEV_MAX_ASYM", 0.45) if use_dev else C.VAR_MAX_ASYM_SCRATCH
    max_chroma = getattr(C, "VAR_DEV_MAX_CHROMA", VAR_MAX_CHROMA) if use_dev else VAR_MAX_CHROMA
    scratches = [c for c in scratches if _line_chroma(cards, c) <= max_chroma and not _is_frame_line(c)
                 and _edge_asymmetry(med_img, c) <= (C.VAR_DEV_MAX_ASYM_LONG if use_dev else max_asym)
                 and (_glints(cards, c) if not use_dev else not _always_visible(cards, c))]
    # volledige lengte: elke kras natrekken langs de lijn met een lagere drempel
    scratches = [_trace_contour(z_trace, c, med=med_img) for c in scratches]
    # na het natrekken opnieuw: een verlengde 'kras' die langs een gedrukte rand loopt valt nu alsnog weg
    scratches = [c for c in scratches if _edge_asymmetry(med_img, c) <= _asym_limit(c, max_asym, use_dev)]
    if use_dev:
        # na het natrekken: korte losse stukjes (lettertekens, stukjes holo-boog) tellen niet; echte krassen
        # worden door het natrekken lang. Dubbele (overlappende) contouren van dezelfde kras samenvoegen.
        min_final = getattr(C, "VAR_DEV_MIN_FINAL_LEN", 80)
        scratches = [c for c in scratches if max(cv2.minAreaRect(c)[1]) >= min_final and not _always_visible(cards, c)
                     and not _is_frame_line(c)]
        scratches = _dedupe(scratches, (h, w))
    return scratches, mask, {"frames": len(cards), "score": z_trace, "variation": v,
                             "crease_score": crease_score(gmax), "median": med_img}


# ---------------------------------------------------------------------------------------------------------------
# Kreuken/vouwen: een lange lijn over (een groot deel van) de kaart. Gezocht met dynamisch programmeren: het
# beste ononderbroken pad over de volle breedte (en hoogte), daarna getoetst: genoeg steun, en het moet een
# lijn OP een vlak zijn (geen printrand zoals het kader van de illustratie).
# ---------------------------------------------------------------------------------------------------------------
def _dp_path(Z, pen=0.6):
    H, W = Z.shape
    acc = Z[:, 0].copy()
    back = np.zeros((H, W), np.int8)
    for c in range(1, W):
        best = acc.copy()
        arg = np.zeros(H, np.int8)
        for sh in (-1, 1):
            shifted = np.full_like(acc, -1e9)
            if sh > 0:
                shifted[sh:] = acc[:-sh] - pen
            else:
                shifted[:sh] = acc[-sh:] - pen
            m = shifted > best
            best[m] = shifted[m]
            arg[m] = sh
        acc = best + Z[:, c]
        back[:, c] = arg
    y = int(np.argmax(acc))
    path = np.zeros(W, int)
    path[-1] = y
    for c in range(W - 1, 0, -1):
        y = y - int(back[y, c])
        path[c - 1] = y
    return path


def detect_creases(info, n_candidates=4):
    """Retourneert een lijst kreuken: dict(contour, path (N,2), length_mm, center, kind='kreuk', support)."""
    Z0 = np.clip(info["score"] + info["crease_score"], -2, VAR_SCORE_THR * 2).astype(np.float32)
    med = info["median"]
    found = []
    for transpose in (False, True):
        Z = Z0.T.copy() if transpose else Z0.copy()
        M = med.T if transpose else med
        H, W = Z.shape
        lo, hi = int(0.06 * H), int(0.94 * H)
        Zw = Z.copy()
        Zw[:lo] = -2
        Zw[hi:] = -2
        for _ in range(n_candidates):
            p = _dp_path(Zw, pen=1.5)
            cols = np.arange(W)
            zp = Z[p, cols]
            on = zp > VAR_SCORE_THR * VAR_TRACE_FRAC
            # uitsluiten voor de volgende kandidaat
            for c in range(W):
                Zw[max(0, p[c] - 15):p[c] + 16, c] = -2
            # steun: langste stuk waar de lijn (glijdend gemiddeld) aanwezig is
            sup = np.convolve(on.astype(np.float32), np.ones(31) / 31, mode="same") > 0.5
            if not sup.any():
                continue
            runs = np.split(np.arange(W), np.where(np.diff(sup.astype(int)) != 0)[0] + 1)
            runs = [r for r in runs if sup[r[0]]]
            r = max(runs, key=len)
            if len(r) < CREASE_MIN_FRAC * W:
                continue
            a, b = int(r[0]), int(r[-1])
            if a < 0.08 * W:
                a = 0
            if b > 0.92 * W:
                b = W - 1
            # een vouw loopt tot aan de kaartrand (anders is het meestal een rand in de illustratie)
            if not (a == 0 or b == W - 1) or (b - a) < CREASE_MIN_SPAN * W:
                continue
            seg = np.arange(a, b + 1)
            ps = p[seg].astype(np.float32)
            # vlak-test: beide kanten van de lijn gelijk (printrand = verschillende vlakken)
            up = np.mean([M[np.clip(p[seg] - o, 0, H - 1), seg] for o in (6, 8, 10)], 0)
            dn = np.mean([M[np.clip(p[seg] + o, 0, H - 1), seg] for o in (6, 8, 10)], 0)
            ce = np.max([M[np.clip(p[seg] + o, 0, H - 1), seg] for o in (-1, 0, 1)], 0)
            asym = float(np.median(np.abs(up - dn)))
            rid = float(np.median(ce - (up + dn) / 2))
            # een vouw is een heldere lijn OP het vlak: duidelijk lichter dan beide kanten, en beide kanten gelijk
            if rid < CREASE_MIN_RIDGE or asym > 0.9 * rid or asym > VAR_MAX_ASYM:
                continue
            # kaarsrechte lijn exact langs de kaartas = printkader
            dev = float(np.std(ps - np.polyval(np.polyfit(seg, ps, 1), seg)))
            slope = abs(np.polyfit(seg, ps, 1)[0])
            if dev < 2.0 and slope < 0.02:
                continue
            # een vouw is (bijna) recht: RANSAC-lijn door de punten waar de lijn echt zichtbaar is, daarna het pad
            # opnieuw zoeken in een smalle band rond die lijn (volgt kleine golvingen, geen printranden)
            onseg = on[seg]
            xs_on, ys_on = seg[onseg].astype(np.float32), ps[onseg]
            if len(xs_on) < 20:
                xs_on, ys_on = seg.astype(np.float32), ps
            rng = np.random.default_rng(0)
            best_l, best_n = None, -1
            for _ in range(300):
                i, j = rng.choice(len(xs_on), 2, replace=False)
                if abs(xs_on[j] - xs_on[i]) < 0.2 * W:
                    continue
                sl = (ys_on[j] - ys_on[i]) / (xs_on[j] - xs_on[i])
                if abs(sl) > 0.2:
                    continue
                n_in = int((np.abs(ys_on - (ys_on[i] + sl * (xs_on - xs_on[i]))) < 5).sum())
                if n_in > best_n:
                    best_n, best_l = n_in, (sl, ys_on[i] - sl * xs_on[i])
            if best_l is None:
                continue
            line_y = best_l[0] * seg + best_l[1]
            band = np.full_like(Z, -2.0)
            for c_, yl in zip(seg, line_y):
                y0_, y1_ = int(max(0, yl - 10)), int(min(H, yl + 11))
                band[y0_:y1_, c_] = Z[y0_:y1_, c_]
            p2 = _dp_path(band[:, a:b + 1], pen=1.5)
            ys = cv2.GaussianBlur(p2.astype(np.float32).reshape(-1, 1), (1, 0), 4).ravel()
            ps = p2.astype(np.float32)
            path = np.stack([ys, seg.astype(np.float32)], 1) if transpose else np.stack([seg.astype(np.float32), ys], 1)
            L = float(np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1)))
            canvas = np.zeros(Z0.shape, np.uint8)
            cv2.polylines(canvas, [path.astype(np.int32).reshape(-1, 1, 2)], False, 255, 7)
            cnts, _ = cv2.findContours(canvas, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            found.append({"contour": max(cnts, key=cv2.contourArea), "path": path, "kind": "kreuk",
                          "length_mm": L / PX_PER_MM, "long_side": L, "support": float(on[seg].mean()),
                          "center": (float(path[:, 0].mean()), float(path[:, 1].mean())),
                          "area_px": float(L * 3), "area_mm2": float(L * 3) / PX_PER_MM ** 2})
    return found


def _is_frame_line(c, max_angle_deg=1.5, max_dev_px=1.5, min_len=80):
    """Kaarsrechte, exact horizontale/verticale lijn = rand van een printkader (tekstvak, titelbalk) die door
    een kleine uitlijnfout oplicht. Echte krassen/vouwen zijn zelden zo recht en zo precies uitgelijnd."""
    p = c.reshape(-1, 2).astype(np.float32)
    (_, _), (a, b), ang = cv2.minAreaRect(c)
    if max(a, b) < min_len:
        return False
    ang = ang % 90.0
    if min(ang, 90.0 - ang) > max_angle_deg:
        return False
    return min(a, b) <= 2 * max_dev_px + 6         # contour = lijn met dikte ~5 px


def _line_chroma(cards, c):
    """Kleurverzadiging (Lab-chroma) van de lijn in de opname waarin ze het helderst oplicht."""
    m = np.zeros(cards[0].shape[:2], np.uint8)
    cv2.drawContours(m, [c], -1, 255, -1)
    ring = cv2.subtract(cv2.dilate(m, np.ones((15, 15), np.uint8)), cv2.dilate(m, np.ones((5, 5), np.uint8)))
    mb, rb = m > 0, ring > 0
    best, bestc = -1e9, 0.0
    for card in cards:
        g = cv2.cvtColor(card, cv2.COLOR_BGR2GRAY).astype(np.float32)
        d = g[mb].mean() - (g[rb].mean() if rb.any() else 0)
        if d > best:
            lab = cv2.cvtColor(card, cv2.COLOR_BGR2LAB).astype(np.float32)
            bestc = float(np.hypot(lab[..., 1] - 128, lab[..., 2] - 128)[mb].mean())
            best = d
    return bestc


def trace_line(z, start, u, min_z, step=3, win=5, max_miss=4, max_turn_deg=12.0, max_len=2000, max_total_deg=25.0, max_drift=0.12, med=None):
    """Volgt een lijn in scorebeeld z vanaf 'start' in richting u (en -u). Retourneert punten (N,2) in volgorde."""
    h, w = z.shape
    zs = cv2.GaussianBlur(z.astype(np.float32), (0, 0), 1.0)
    cosmax = np.cos(np.deg2rad(max_turn_deg))
    costot = np.cos(np.deg2rad(max_total_deg))

    def walk(p, d):
        pts, miss = [], 0
        p = np.array(p, np.float32)
        d = np.array(d, np.float32) / (np.linalg.norm(d) + 1e-9)
        d0 = d.copy()
        p0 = p.copy()
        n0 = np.array([-d0[1], d0[0]])
        for _ in range(int(max_len / step)):
            q = p + step * d
            nrm = np.array([-d[1], d[0]])
            best, bz = None, -1e9
            for o in range(-win, win + 1):
                c = q + o * nrm
                x, y = int(round(c[0])), int(round(c[1]))
                if 0 <= x < w and 0 <= y < h and zs[y, x] > bz:
                    bz, best = zs[y, x], c
            if best is None:
                break
            on_edge = False
            if med is not None and best is not None:
                nn = np.array([-d[1], d[0]])
                a_ = best + 7 * nn
                b_ = best - 7 * nn
                ia = (int(np.clip(a_[1], 0, h - 1)), int(np.clip(a_[0], 0, w - 1)))
                ib = (int(np.clip(b_[1], 0, h - 1)), int(np.clip(b_[0], 0, w - 1)))
                on_edge = abs(float(med[ia]) - float(med[ib])) > VAR_MAX_ASYM   # printrand: niet volgen
            if bz >= min_z and not on_edge:
                nd = best - p
                nd /= (np.linalg.norm(nd) + 1e-9)
                if nd @ d >= cosmax:                    # richting mag maar langzaam draaien
                    d2 = 0.85 * d + 0.15 * nd
                    d2 /= np.linalg.norm(d2)
                    if d2 @ d0 >= costot:               # en in totaal niet te ver (anders volgt hij een printrand)
                        d = d2
                if (best - p) @ d0 < 0.5 * step:        # zijwaarts weglopen = stoppen
                    break
                trav = (best - p0) @ d0
                if abs((best - p0) @ n0) > 4.0 + max_drift * max(trav, 0.0):
                    break                               # buigt te sterk af van de oorspronkelijke lijn
                p = best
                pts.append(p.copy())
                miss = 0
            else:
                miss += 1
                p = q
                if miss > max_miss:
                    break
        # achteraf de 'gemiste' staart weghalen: pts bevat alleen gevonden punten
        return pts
    fwd = walk(start, u)
    bwd = walk(start, -np.asarray(u))
    return np.array(bwd[::-1] + [np.asarray(start, np.float32)] + fwd, np.float32)


def _trace_contour(z, c, thickness=5, med=None):
    """Verlengt een kras langs zijn eigen richting zolang de (lagere) score het toelaat."""
    m = np.zeros(z.shape, np.uint8)
    cv2.drawContours(m, [c], -1, 255, -1)
    zz = np.where(m > 0, z, -1e9)
    y, x = np.unravel_index(int(np.argmax(zz)), z.shape)
    a0, a1, u = _axis(c)
    pts = trace_line(z, (float(x), float(y)), u, VAR_SCORE_THR * VAR_TRACE_FRAC, win=3, max_total_deg=12.0, med=med)
    if len(pts) < 3:
        return c
    canvas = np.zeros(z.shape, np.uint8)
    cv2.polylines(canvas, [pts.astype(np.int32).reshape(-1, 1, 2)], False, 255, thickness)
    canvas = cv2.bitwise_or(canvas, m)
    cnts, _ = cv2.findContours(canvas, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return max(cnts, key=cv2.contourArea)


def _axis(c):
    (cx, cy), (a, b), ang = cv2.minAreaRect(c)
    t = np.deg2rad(ang if a >= b else ang + 90)
    u = np.array([np.cos(t), np.sin(t)])
    p = c.reshape(-1, 2).astype(np.float32)
    s = (p - [cx, cy]) @ u
    return np.array([cx, cy]) + s.min() * u, np.array([cx, cy]) + s.max() * u, u


def _join_pieces(contours, gap=VAR_JOIN_GAP, max_angle=22.0):
    """Stukken van een onderbroken kras (zelfde richting, in elkaars verlengde) samenvoegen tot een kras."""
    cs = list(contours)
    changed = True
    cosmax = np.cos(np.deg2rad(max_angle))
    while changed and len(cs) > 1:
        changed = False
        for i in range(len(cs)):
            for j in range(i + 1, len(cs)):
                a0, a1, ua = _axis(cs[i])
                b0, b1, ub = _axis(cs[j])
                if abs(ua @ ub) < cosmax:
                    continue
                ends = [(np.linalg.norm(p - q), p, q) for p in (a0, a1) for q in (b0, b1)]
                d, p, q = min(ends, key=lambda e: e[0])
                if d > gap:
                    continue
                if d > 5:
                    link = (q - p) / d
                    if abs(link @ ua) < cosmax or abs(link @ ub) < cosmax:
                        continue
                pts = np.vstack([cs[i].reshape(-1, 2), cs[j].reshape(-1, 2)]).astype(np.int32)
                merged = cv2.convexHull(pts)
                cs = [c for k, c in enumerate(cs) if k not in (i, j)] + [merged]
                changed = True
                break
            if changed:
                break
    return cs
