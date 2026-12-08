"""
Randen van de rechtgezette kaart: centrering (breedte van de printrand aan elke zijde) en witte slijtage
langs de kaartrand.
"""
import cv2
import numpy as np


from config import (
    BORDER_MARGIN,
    CARD_CORNER_RADIUS,
    CARD_H,
    CARD_W,
    CENTER_DEPART_THR,
    CENTER_INSET,
    CENTER_PEAK_FRAC,
    CENTER_PERCENTILE,
    CENTER_SCAN_FRAC,
    EDGE_INSET,
    WHITE_CONTRAST,
    WHITE_MIN_AREA,
    WHITE_OUTER_TOUCH,
    WHITE_REF_DEPTH,
    WHITE_SAT_FRAC,
    WHITE_SAT_REF_MIN,
    WHITE_SAT_V_FRAC,
    WHITE_S_MAX,
    WHITE_V_MIN,
)


# --------------------------------------------------------------------------------------------------------------
# Centrering
# --------------------------------------------------------------------------------------------------------------


def _first_peak(profile, start, frac):
    """Eerste lokale piek (>= frac * max) in het profiel vanaf 'start'. None als er geen is."""
    seg = profile[start:]
    if len(seg) < 3:
        return None
    thr = max(frac * seg.max(), np.median(seg) * 2.0)
    for i in range(1, len(seg) - 1):
        if seg[i] >= thr and seg[i] >= seg[i - 1] and seg[i] >= seg[i + 1]:
            return start + i + 2          # +2: midden van het 4-px verschilvenster
    return None


def _edge_profile(strip):
    """strip: (N, L, 3) Lab-profielen van de kaartrand naar binnen.
    Retourneert de randsterkte per diepte als LAAG percentiel over alle rijen/kolommen.
    Een echte rand (binnenkant van de print-rand) zit in (bijna) alle rijen; tekst of
    holo-patronen zitten maar in een deel -> die vallen weg bij een laag percentiel."""
    g = np.linalg.norm(strip[:, 4:] - strip[:, :-4], axis=2)
    return np.percentile(g, CENTER_PERCENTILE, axis=0)


def _first_departure(strip, start, thr):
    """Eerste diepte waar de kleur duidelijk afwijkt van de randkleur (= begin van het binnenkader).
    Robuuster dan 'sterkste rand': een kader met een sterkere rand verderop (titelbalk) wint niet meer.
    Daarna verfijnd naar de randovergang (gradiëntpiek) vlak ervoor."""
    ref = np.median(strip[:, start:start + 4], axis=1)
    dist = np.linalg.norm(strip - ref[:, None, :], axis=2)
    prof = np.percentile(dist, 40, axis=0)               # in de meeste lijnen afwijkend
    idx = np.where(prof[start + 4:] > thr)[0]
    if not len(idx):
        return None
    d = start + 4 + int(idx[0])
    g = np.linalg.norm(strip[:, 4:] - strip[:, :-4], axis=2)
    gp = np.percentile(g, CENTER_PERCENTILE, axis=0)
    lo, hi = max(0, d - 8), min(len(gp), d + 3)
    if hi <= lo:
        return d
    return int(lo + np.argmax(gp[lo:hi]) + 2)


def detect_print_border(card):
    """
    Meet de breedte van de printrand (kaartrand -> begin van het binnenkader) aan alle 4 zijden.
    Werkt zowel voor effen (gele) randen als voor holo/regenboog-randen, omdat we niet op
    absolute kleur drempelen maar op de positie van de randovergang.

    Retourneert (left, top, right, bottom) als MARGE-breedtes in pixels, of None bij mislukking.
    """
    h, w = card.shape[:2]
    lab = cv2.cvtColor(cv2.GaussianBlur(card, (0, 0), 1.0), cv2.COLOR_BGR2LAB).astype(np.float32)
    n = int(CENTER_SCAN_FRAC * min(w, h))
    rows = np.arange(int(0.2 * h), int(0.8 * h), 2)
    cols = np.arange(int(0.2 * w), int(0.8 * w), 2)

    strips = {
        "left":   lab[rows, :n],
        "right":  lab[rows, ::-1][:, :n],
        "top":    lab[:n, cols].transpose(1, 0, 2),
        "bottom": lab[::-1][:n, cols].transpose(1, 0, 2),
    }
    res = {}
    for k, s in strips.items():
        v = _first_departure(s, CENTER_INSET, CENTER_DEPART_THR)
        res[k] = v if v is not None else _first_peak(_edge_profile(s), CENTER_INSET, CENTER_PEAK_FRAC)
    if any(v is None for v in res.values()):
        return None
    return res["left"], res["top"], res["right"], res["bottom"]


def compute_centering(card):
    border = detect_print_border(card)
    if border is None:
        # Detectie mislukt: markeer expliciet (report.py geeft dan 0 punten i.p.v. 10).
        return {"left": 0, "right": 0, "top": 0, "bottom": 0,
                "lr_ratio": 50.0, "tb_ratio": 50.0, "ok": False}

    left, top, right, bottom = border          # alle vier zijn marge-breedtes
    lr_total = left + right
    tb_total = top + bottom
    return {
        "left": int(left), "right": int(right),
        "top": int(top), "bottom": int(bottom),
        "lr_ratio": round(float(left / lr_total * 100), 1),   # aandeel linkermarge (50 = perfect)
        "tb_ratio": round(float(top / tb_total * 100), 1),
        "ok": True,
    }


def draw_centering(card, result):
    """Tekent het binnenkader (groen) en de gemeten randbreedtes."""
    out = card.copy()
    if not result.get("ok", True):
        cv2.putText(out, "centrering mislukt", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        return out
    l, t, r, b = result["left"], result["top"], result["right"], result["bottom"]
    cv2.rectangle(out, (l, t), (CARD_W - 1 - r, CARD_H - 1 - b), (0, 255, 0), 2)
    return out


# --------------------------------------------------------------------------------------------------------------
# Witte randen
# --------------------------------------------------------------------------------------------------------------


def _rounded_card_mask(h, w, inset=0):
    """Gevulde afgeronde rechthoek = het kaartoppervlak (zonder achtergrond in de hoeken)."""
    r = int(CARD_CORNER_RADIUS * w)
    x0, y0, x1, y1 = inset, inset, w - 1 - inset, h - 1 - inset
    r = max(1, r - inset)
    m = np.zeros((h, w), np.uint8)
    cv2.rectangle(m, (x0 + r, y0), (x1 - r, y1), 255, -1)
    cv2.rectangle(m, (x0, y0 + r), (x1, y1 - r), 255, -1)
    for cx, cy in ((x0 + r, y0 + r), (x1 - r, y0 + r), (x0 + r, y1 - r), (x1 - r, y1 - r)):
        cv2.circle(m, (cx, cy), r, 255, -1)
    return m


def _border_zone(h, w, margin):
    """Smalle ring langs de kaartrand: binnen het afgeronde kaartvlak, buiten het inwendige."""
    m = int(min(w, h) * margin)
    outer = _rounded_card_mask(h, w, inset=EDGE_INSET)
    inner = _rounded_card_mask(h, w, inset=EDGE_INSET + m)
    return cv2.subtract(outer, inner)


def _side_masks(h, w, margin):
    """Randzone opgesplitst in boven/onder/links/rechts. Hoeken gaan naar de dichtstbijzijnde zijde
    via de diagonalen, zodat elke randpixel precies bij 1 zijde hoort."""
    zone = _border_zone(h, w, margin)
    yy, xx = np.mgrid[0:h, 0:w]
    # genormaliseerde afstand tot elke zijde; kleinste wint
    d = np.stack([yy / h, (h - 1 - yy) / h, xx / w, (w - 1 - xx) / w])
    which = np.argmin(d, axis=0)
    out = {}
    for i, name in enumerate(("top", "bottom", "left", "right")):
        out[name] = ((which == i) & (zone > 0)).astype(np.uint8) * 255
    return out


def _reference_v(v, masks, k=15, q=50):
    """Per randpixel de typische helderheid van de randkleur NET achter de rand (dieper in de kaart).
    Holo-strepen lopen door tot daar en vallen dus niet op; echte witte slijtage wel."""
    h, w = v.shape
    d0, d1 = WHITE_REF_DEPTH
    vf = v.astype(np.float32)
    def smooth(a):
        pad = np.pad(a, k // 2, mode="edge")
        return np.percentile(np.lib.stride_tricks.sliding_window_view(pad, k), q, axis=1)
    ref_l = smooth(np.percentile(vf[:, d0:d1], q, axis=1))
    ref_r = smooth(np.percentile(vf[:, w - d1:w - d0], q, axis=1))
    ref_t = smooth(np.percentile(vf[d0:d1, :], q, axis=0))
    ref_b = smooth(np.percentile(vf[h - d1:h - d0, :], q, axis=0))
    ref = np.zeros((h, w), np.float32)
    ref[:, :] = 0
    ref[masks["left"] > 0] = np.broadcast_to(ref_l[:, None], (h, w))[masks["left"] > 0]
    ref[masks["right"] > 0] = np.broadcast_to(ref_r[:, None], (h, w))[masks["right"] > 0]
    ref[masks["top"] > 0] = np.broadcast_to(ref_t[None, :], (h, w))[masks["top"] > 0]
    ref[masks["bottom"] > 0] = np.broadcast_to(ref_b[None, :], (h, w))[masks["bottom"] > 0]
    return ref


def detect_white_edges(card, margin=BORDER_MARGIN):
    """
    Retourneert:
      - white_mask: binair beeld met witte slijtage in de randzone
      - per_side: dict met per zijde het percentage witte pixels in die randzone
      - boxes: lijst van (x, y, w, h) bounding boxes van gedetecteerde vlekken
    """
    h, w = card.shape[:2]
    hsv = cv2.cvtColor(card, cv2.COLOR_BGR2HSV)
    s, v = hsv[:, :, 1], hsv[:, :, 2]

    masks = _side_masks(h, w, margin)
    ref_v = _reference_v(v, masks)

    # 1. Wit = lage verzadiging EN hoge helderheid EN duidelijk helderder dan de randkleur erachter
    white = ((s < WHITE_S_MAX) & (v > WHITE_V_MIN) &
             (v.astype(np.float32) - ref_v > WHITE_CONTRAST))
    # 1b. Gekleurde rand (geel, blauw...): wit is daar niet per se helderder dan de rand (zeker bij lage
    #     belichting), maar wel duidelijk ONVERZADIGD terwijl de rand erachter sterk gekleurd is.
    # randkleur-verzadiging robuust schatten (breed venster, hoog percentiel): een kreuk of slijtplek vlak
    # naast de rand mag de referentie niet omlaag trekken
    ref_s = _reference_v(s, masks, k=61, q=75)
    ref_s_lo = _reference_v(s, masks, k=121, q=25)
    uniform = ref_s_lo > 0.6 * ref_s                   # alleen effen gekleurde randen (geen holo/patroonrand)
    rc = int(1.6 * CARD_CORNER_RADIUS * w)             # hoeken: afronding/achtergrond mengt -> niet met dit criterium
    yy, xx = np.mgrid[0:h, 0:w]
    corner = ((np.minimum(xx, w - 1 - xx) < rc) & (np.minimum(yy, h - 1 - yy) < rc))
    white |= ((ref_s > WHITE_SAT_REF_MIN) & uniform & ~corner &
              (s.astype(np.float32) < WHITE_SAT_FRAC * ref_s) &
              (v.astype(np.float32) > WHITE_SAT_V_FRAC * ref_v))
    white = white.astype(np.uint8) * 255

    # 2. Alleen de smalle randzone van het afgeronde kaartvlak (geen hoeken-achtergrond)
    border_zone = np.zeros((h, w), np.uint8)
    for m in masks.values():
        border_zone = cv2.bitwise_or(border_zone, m)
    white = cv2.bitwise_and(white, border_zone)

    # 3. Ruis wegfilteren
    white = cv2.morphologyEx(white, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))

    # 4. Vlekken filteren op oppervlakte + bounding boxes verzamelen
    contours, _ = cv2.findContours(white, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    clean = np.zeros_like(white)
    boxes = []
    # Buitenste strook van de kaartrand: echte witte slijtage begint hier; kenmerken van de print
    # (cirkel van de pre-evolutie, holo-strepen) raken de buitenrand niet.
    outer_ring = cv2.subtract(_rounded_card_mask(h, w, EDGE_INSET),
                              _rounded_card_mask(h, w, EDGE_INSET + WHITE_OUTER_TOUCH))
    for c in contours:
        if cv2.contourArea(c) < WHITE_MIN_AREA:
            continue
        blob = np.zeros_like(white)
        cv2.drawContours(blob, [c], -1, 255, -1)
        if not cv2.bitwise_and(blob, outer_ring).any():
            continue
        cv2.drawContours(clean, [c], -1, 255, -1)
        boxes.append(cv2.boundingRect(c))

    # 5. Score per zijde (percentage van de werkelijke randzone-oppervlakte)
    per_side = {}
    for side, m in masks.items():
        area = max(int((m > 0).sum()), 1)
        cnt = int((cv2.bitwise_and(clean, m) > 0).sum())
        per_side[side] = float(round(cnt / area * 100, 3))

    return clean, per_side, boxes


def detect_white_edges_multi(cards, margin=BORDER_MARGIN, min_frac=0.4):
    """Witte randen over meerdere uitgelijnde opnames (verschillende kantelhoeken/LED's). Glans van een LED
    lijkt op wit maar verschuift per lichtrichting; echte slijtage blijft. Een pixel telt als wit als hij in
    minstens min_frac van de opnames (min. 2) wit is."""
    if len(cards) < 3:
        return detect_white_edges(cards[0], margin)
    h, w = cards[0].shape[:2]
    k = np.ones((5, 5), np.uint8)
    votes = np.zeros((h, w), np.int16)
    anyw = np.zeros((h, w), bool)
    for c in cards:
        m, _, _ = detect_white_edges(c, margin)
        votes += (cv2.dilate(m, k) > 0)
        anyw |= m > 0
    need = max(2, int(np.ceil(min_frac * len(cards))))
    voted = ((votes >= need) & anyw).astype(np.uint8) * 255
    voted = cv2.morphologyEx(voted, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    masks = _side_masks(h, w, margin)
    contours, _ = cv2.findContours(voted, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    clean = np.zeros_like(voted)
    boxes = []
    for c in contours:
        if cv2.contourArea(c) < WHITE_MIN_AREA:
            continue
        cv2.drawContours(clean, [c], -1, 255, -1)
        boxes.append(cv2.boundingRect(c))
    per_side = {}
    for side, m in masks.items():
        area = max(int((m > 0).sum()), 1)
        per_side[side] = float(round(int((cv2.bitwise_and(clean, m) > 0).sum()) / area * 100, 3))
    return clean, per_side, boxes


def draw_white_edges(card, white_mask, boxes):
    """Geannoteerde weergave: randzone (blauw), witte vlekken in rood omkaderd."""
    out = card.copy()
    h, w = card.shape[:2]
    zone = _border_zone(h, w, BORDER_MARGIN)
    cnts, _ = cv2.findContours(zone, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, cnts, -1, (255, 128, 0), 1)
    overlay = out.copy()
    overlay[white_mask > 0] = (0, 0, 255)
    out = cv2.addWeighted(overlay, 0.5, out, 0.5, 0)
    for (x, y, bw, bh) in boxes:
        cv2.rectangle(out, (x - 2, y - 2), (x + bw + 2, y + bh + 2), (0, 255, 255), 1)
    return out
