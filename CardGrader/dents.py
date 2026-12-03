"""
Deuk- en kreukdetectie uit LED-beelden van tegenover elkaar liggende kanten.

Principe: voor een licht-oppervlak geldt I = albedo * (n . l). Voor twee LED's links en rechts (even hoog boven
het vlak) is (I_links - I_rechts) / (I_links + I_rechts) = helling_x * cot(elevatie): de albedo (print, tekst,
kleur) valt volledig weg. Wat overblijft is alleen de helling van het oppervlak. Een deuk is een lokale
helling-dipool; een vlakke kaart geeft een gladde waarde (belichtingsverloop), die we met een hoogdoorlaatfilter
verwijderen. Hetzelfde met boven/onder voor de y-helling.
"""
import cv2
import numpy as np

from config import (
    DENT_HIGHPASS_SIGMA, DENT_SMOOTH_SIGMA, DENT_SCORE_THR, DENT_MIN_AREA,
    DENT_EDGE_MARGIN, DENT_CREASE_LEN, DENT_LOCAL_NOISE, DENT_NOISE_SIGMA, DENT_LINK_DIST, DENT_LINE_TOL, DENT_MIN_DIPOLE, DENT_MIN_VALID, DENT_MAX_PRINT_EDGE, PX_PER_MM, SCRATCH_MIN_ASPECT,
)


def _linear(card):
    """Gamma-gecodeerde grijswaarden -> (bij benadering) lineair licht; alleen dan valt de albedo exact weg."""
    g = cv2.cvtColor(card, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    return cv2.GaussianBlur(g, (0, 0), 1.0) ** 2.2


def slope_map(card_a, card_b):
    """(A - B)/(A + B) plus een geldigheidsmasker (te donker = te veel ruis, te licht = verzadigd)."""
    a, b = _linear(card_a), _linear(card_b)
    tot = a + b
    s = (a - b) / (tot + 1e-4)
    valid = (tot > 0.03) & (np.maximum(a, b) < 0.90)
    valid = cv2.erode(valid.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    return s, valid


def _highpass(s, valid):
    """Gladde achtergrond schatten met genormaliseerd filter (negeert ongeldige pixels) en aftrekken."""
    wt = valid.astype(np.float32)
    num = cv2.GaussianBlur(np.where(valid, s, 0).astype(np.float32), (0, 0), DENT_HIGHPASS_SIGMA)
    den = cv2.GaussianBlur(wt, (0, 0), DENT_HIGHPASS_SIGMA) + 1e-4
    hp = s - num / den
    hp[~valid] = 0
    return cv2.GaussianBlur(hp, (0, 0), DENT_SMOOTH_SIGMA)


def detect_dents(frames):
    """
    frames: dict met uitgelijnde genormaliseerde BGR-kaartbeelden per LED, sleutels uit
    {'left','right','top','bottom'}. Minstens een tegenoverliggend paar nodig.
    Retourneert (defecten, score-kaart). Elk defect: dict(contour, area_px, area_mm2, center, kind, long_side).
    """
    comps, valids = [], []
    for a, b in (("left", "right"), ("top", "bottom"), ("tilt_pos", "tilt_neg")):
        if a in frames and b in frames:
            s, v = slope_map(frames[a], frames[b])
            c = _highpass(s, v)
            # elke component op dezelfde schaal (robuuste ruis = 1) zodat LED's en kanteling eerlijk meetellen
            vals = c[v]
            if vals.size:
                c = c / (float(np.median(np.abs(vals - np.median(vals)))) * 1.4826 + 1e-9)
            comps.append(c)
            valids.append(v)
    if not comps:
        raise ValueError("Deukdetectie heeft minstens een tegenoverliggend LED-paar nodig (left+right of top+bottom)")

    g = np.sqrt(np.sum([c ** 2 for c in comps], axis=0))
    valid = np.logical_and.reduce(valids)
    h, w = g.shape
    m = int(min(w, h) * DENT_EDGE_MARGIN)
    inner = np.zeros_like(valid)
    inner[m:h - m, m:w - m] = True
    use = valid & inner

    vals = g[use]
    if vals.size == 0:
        return [], np.zeros_like(g)
    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med))) * 1.4826 + 1e-6
    score = (g - med) / mad
    if DENT_LOCAL_NOISE:
        # holo/glanzende vlakken geven veel 'ruis' in de LED-verhouding: daar een hogere drempel
        dev = np.where(use, np.minimum(np.abs(g - med), 2.5 * mad), 0).astype(np.float32)   # afgetopt: een deuk zelf verhoogt de ruis niet
        wgt = cv2.GaussianBlur(use.astype(np.float32), (0, 0), DENT_NOISE_SIGMA) + 1e-3
        local = cv2.GaussianBlur(dev, (0, 0), DENT_NOISE_SIGMA) / wgt * 1.25   # ~ lokale std
        score = (g - med) / np.maximum(local, mad)
    score[~use] = 0

    mask = (score > DENT_SCORE_THR).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    defects = []
    for c in contours:
        area = float(cv2.contourArea(c))
        if area < DENT_MIN_AREA:
            continue
        (cx, cy), (rw, rh), _ = cv2.minAreaRect(c)
        long_side, short_side = max(rw, rh), max(min(rw, rh), 1.0)
        elongated = long_side / short_side >= SCRATCH_MIN_ASPECT * 1.3 and long_side >= DENT_CREASE_LEN
        defects.append({
            "contour": c, "area_px": area, "area_mm2": area / (PX_PER_MM ** 2),
            "center": (float(cx), float(cy)), "long_side": float(long_side),
            "kind": "kreuk" if elongated else "deuk",
        })
    lr = comps[0] if comps else None
    defects = [d for d in defects if _dipole_symmetry(lr, d) >= DENT_MIN_DIPOLE]
    # een deuk midden in meetbaar gebied; aan de rand van een te donker/verzadigd vlak is de helling onbetrouwbaar
    defects = [d for d in defects if _valid_fraction(valid, d) >= DENT_MIN_VALID]
    # niet op een gedrukte rand: daar geeft de LED-verhouding een vals hellingssignaal
    keys = [k for k in ("left", "right", "top", "bottom") if k in frames]
    if keys:
        g = np.mean([cv2.cvtColor(frames[k], cv2.COLOR_BGR2GRAY).astype(np.float32) for k in keys], 0)
        g = cv2.GaussianBlur(g / (cv2.GaussianBlur(g, (0, 0), 15) + 5), (0, 0), 1.5)
        gm = cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
        gmed = float(np.median(gm)) + 1e-9
        kept = []
        for d in defects:
            m = np.zeros(gm.shape, np.uint8)
            cv2.drawContours(m, [d["contour"]], -1, 255, -1)
            m = cv2.dilate(m, np.ones((9, 9), np.uint8)) > 0
            if float(np.percentile(gm[m], 90)) / gmed <= DENT_MAX_PRINT_EDGE:
                kept.append(d)
        defects = kept
    defects = _merge_collinear(defects)          # eerst kreuken (lijn van deukjes), dan lobben van een deuk
    return _merge_lobes(defects), score


def _valid_fraction(valid, d, pad=25):
    bx, by, bw, bh = cv2.boundingRect(d["contour"])
    win = valid[max(0, by - pad):by + bh + pad, max(0, bx - pad):bx + bw + pad]
    return float(win.mean()) if win.size else 0.0


def _dipole_symmetry(c, d):
    """Een echte deuk/bult geeft in het hellingsbeeld een positieve EN een negatieve lob (de ene flank kijkt
    naar de ene LED, de andere naar de andere). Een glanzende/witte printvlek geeft maar een teken.
    Retourneert min(pos, neg) / max(pos, neg) in de omgeving (1 = perfect tweeledig)."""
    if c is None:
        return 1.0
    bx, by, bw, bh = cv2.boundingRect(d["contour"])
    pad = max(bw, bh)
    win = c[max(0, by - pad // 2):by + bh + pad // 2, max(0, bx - pad):bx + bw + pad]
    if win.size == 0:
        return 0.0
    pos, neg = float(np.percentile(win, 97)), -float(np.percentile(win, 3))
    if pos <= 0 or neg <= 0:
        return 0.0
    return min(pos, neg) / max(pos, neg)


def _merge_lobes(defects, max_dist=90, max_dy=30):
    """De twee lobben van dezelfde deuk (naast elkaar in de LED-richting) samenvoegen tot een deuk."""
    out, used = [], set()
    for i, a in enumerate(defects):
        if i in used:
            continue
        group = [a]
        for j in range(i + 1, len(defects)):
            b = defects[j]
            if j in used or a["kind"] != "deuk" or b["kind"] != "deuk":
                continue
            dx, dy = abs(a["center"][0] - b["center"][0]), abs(a["center"][1] - b["center"][1])
            if dx <= max_dist and dy <= max_dy:
                group.append(b)
                used.add(j)
        if len(group) == 1:
            out.append(a)
            continue
        pts = np.vstack([g["contour"].reshape(-1, 2) for g in group]).astype(np.int32)
        hull = cv2.convexHull(pts)
        area = float(cv2.contourArea(hull))
        cx = float(np.mean([g["center"][0] for g in group]))
        cy = float(np.mean([g["center"][1] for g in group]))
        out.append({"contour": hull, "area_px": area, "area_mm2": area / (PX_PER_MM ** 2), "center": (cx, cy),
                    "long_side": float(max(cv2.minAreaRect(hull)[1])), "kind": "deuk"})
    return out


def _merge_collinear(defects, link=DENT_LINK_DIST, tol=DENT_LINE_TOL, min_parts=3):
    """Losse deukjes die op een rechte lijn liggen (minstens 3) zijn samen een kreuk/vouw: voeg ze samen."""
    rest = list(defects)
    out = []
    while len(rest) >= min_parts:
        C = np.array([d["center"] for d in rest], np.float32)
        best = None
        for i in range(len(rest)):
            for j in range(i + 1, len(rest)):
                d = C[j] - C[i]
                L = float(np.linalg.norm(d))
                if L == 0 or L > link * 2:
                    continue
                u = d / L
                perp = np.abs((C[:, 0] - C[i, 0]) * u[1] - (C[:, 1] - C[i, 1]) * u[0])
                inl = np.where(perp <= tol)[0]
                # aaneengesloten langs de lijn (gaten kleiner dan 'link')
                along = (C[inl] - C[i]) @ u
                order = np.argsort(along)
                inl, along = inl[order], along[order]
                gaps = np.diff(along)
                if len(gaps) and gaps.max() > link:
                    continue
                if len(inl) >= min_parts and (best is None or len(inl) > len(best[0])):
                    best = (inl, float(along[-1] - along[0]))
        if best is None or best[1] < DENT_CREASE_LEN:
            break
        idx = set(int(k) for k in best[0])
        parts = [rest[k] for k in idx]
        allpts = np.vstack([p["contour"].reshape(-1, 2) for p in parts]).astype(np.int32)
        area = float(sum(p["area_px"] for p in parts))
        pts = np.array([p["center"] for p in parts])
        out.append({"contour": cv2.convexHull(allpts), "area_px": area, "area_mm2": area / (PX_PER_MM ** 2),
                    "center": (float(pts[:, 0].mean()), float(pts[:, 1].mean())), "long_side": best[1],
                    "kind": "kreuk", "parts": len(parts)})
        rest = [r for k, r in enumerate(rest) if k not in idx]
    return out + rest


# ---------------------------------------------------------------------------------------------------------------
# Nieuwe deukdetectie ("blob"): werkt met ALLE uitgelijnde opnames (kantelingen x LED's, >= DENT_BLOB_MIN_FRAMES).
# Een deuk(je) is een klein, compact plekje waar het oppervlak anders staat: onder sommige licht-/kanteljhoeken
# licht het op of wordt het donker, terwijl de print (sterretjes, bol, tekst) in elke opname op dezelfde plek staat.
# Per opname een bandfilter (verschil van twee Gaussians: plekjes van ~1-4 mm) op het log-beeld, dan het verschil
# met de MEDIAAN over alle opnames (print valt weg; DENT_BLOB_TOL px uitlijntolerantie), geschaald op de ruis van
# elke opname, max over opnames en schalen, en tot slot gedeeld door de lokale ruis (holo-vlakken zijn onrustiger).
# Lijnvormige plekken (krassen/kreuken) en plekken die op een kras/kreuk liggen worden geen deuk.
# Werkt ook op glanzende/holo kaarten: er wordt niets aangenomen over hoe het licht weerkaatst.
# ---------------------------------------------------------------------------------------------------------------
def _log_norm(cards):
    g = np.stack([cv2.cvtColor(c, cv2.COLOR_BGR2GRAY).astype(np.float32) for c in cards])
    g = g / (cv2.GaussianBlur(g.mean(0), (0, 0), 15) + 5)[None]
    return np.log(np.maximum(g, 0.02))


def _blob_deviation(g, s1, s2, tol):
    B = np.stack([cv2.GaussianBlur(x, (0, 0), s1) - cv2.GaussianBlur(x, (0, 0), s2) for x in g])
    F = len(B)
    med = np.partition(B, F // 2, axis=0)[F // 2] if F % 2 else np.median(B, 0)
    se = np.ones((2 * tol + 1, 2 * tol + 1), np.uint8)
    lo, hi = cv2.erode(med, se), cv2.dilate(med, se)
    D = np.abs(B - np.clip(B, lo[None], hi[None]))      # log-eenheden (0.1 = ~10% helderheidsverschil)
    return D.max(0)


def _local_z(M, valid, sig, floor=0.0):
    vals = M[valid]
    med = float(np.median(vals))
    mad = max(float(np.median(np.abs(vals - med))) * 1.4826, floor) + 1e-6
    dev = np.where(valid, np.minimum(np.abs(M - med), 2.5 * mad), 0).astype(np.float32)
    wg = cv2.GaussianBlur(valid.astype(np.float32), (0, 0), sig) + 1e-3
    loc = cv2.GaussianBlur(dev, (0, 0), sig) / wg * 1.25
    return ((M - med) / np.maximum(loc, mad)).astype(np.float32)


def blob_score(cards):
    """Deukscore-beeld (eenheden lokale ruis) uit >= DENT_BLOB_MIN_FRAMES uitgelijnde opnames."""
    import config as C
    g = _log_norm(cards)
    h, w = g.shape[1:]
    m = int(DENT_EDGE_MARGIN * 0.55 * min(h, w))
    valid = np.zeros((h, w), bool)
    valid[m:h - m, m:w - m] = True
    Z = np.max([_local_z(_blob_deviation(g, s1, s2, C.DENT_BLOB_TOL), valid, DENT_NOISE_SIGMA, C.DENT_BLOB_ABS_NOISE)
                for s1, s2 in C.DENT_BLOB_SCALES], 0)
    Z[~valid] = 0
    return Z


def detect_dents_blob(cards, line_mask=None):
    """cards: lijst uitgelijnde BGR-kaartbeelden (alle opnames). line_mask: krassen+kreuken (255) die geen deuk zijn.
    Retourneert (deuken, scorebeeld)."""
    import config as C
    Z = blob_score(cards)
    seed = Z > C.DENT_BLOB_THR
    grow = (Z > C.DENT_BLOB_THR * 0.5).astype(np.uint8)
    n, lab, st, cen = cv2.connectedComponentsWithStats(grow, connectivity=8)
    keep = np.zeros(n, bool)
    keep[np.unique(lab[seed])] = True
    keep[0] = False
    excl = None
    if line_mask is not None and line_mask.any():
        excl = cv2.dilate((line_mask > 0).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    out = []
    for i in np.nonzero(keep)[0]:
        comp = (lab == i)
        ys, xs = np.nonzero(comp & seed)
        if excl is not None and excl[ys, xs].mean() > 0.3:
            continue                                # ligt op een kras/kreuk
        cm = comp.astype(np.uint8) * 255
        cs, _ = cv2.findContours(cm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        c = max(cs, key=cv2.contourArea)
        (_, _), (a, b), _ = cv2.minAreaRect(c)
        lo, sh = max(a, b), max(min(a, b), 1.0)
        if lo > C.DENT_BLOB_MAX_SIZE or lo / sh > C.DENT_BLOB_MAX_ASPECT:
            continue                                # te groot of lijnvormig: geen deukje
        area = float(max(cv2.contourArea(c), comp.sum()))
        out.append({"contour": c, "area_px": area, "area_mm2": area / (PX_PER_MM ** 2),
                    "center": (float(cen[i][0]), float(cen[i][1])), "long_side": float(lo), "kind": "deuk",
                    "score": float(Z[comp].max())})
    # lobben van hetzelfde deukje (licht + donker deel) samenvoegen
    out.sort(key=lambda d: -d["score"])
    merged = []
    for d in out:
        for k in merged:
            if np.hypot(d["center"][0] - k["center"][0], d["center"][1] - k["center"][1]) <= C.DENT_BLOB_MERGE:
                pts = np.vstack([k["contour"], d["contour"]])
                k["contour"] = cv2.convexHull(pts)
                k["area_px"] += d["area_px"]
                k["area_mm2"] = k["area_px"] / (PX_PER_MM ** 2)
                break
        else:
            merged.append(d)
    return merged, Z
