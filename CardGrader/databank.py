"""
Databank met perfecte kaarten: kaart herkennen, gevonden fouten controleren en schade zoeken als verschil.

Indeling (map naast scans/ en reports/, naam in config.DATABANK_DIR):
  database/POR_en/POR_en-039 hippopotas.png      -> set "POR_en", nummer "039", naam "hippopotas"
De map is de set; de bestandsnaam is "<set>-<nummer> <naam>.png". Andere sets: gewoon een nieuwe map ernaast.
De eerste keer wordt een index gemaakt (database/_index.npz); daarna worden alleen nieuwe of gewijzigde
bestanden opnieuw ingelezen.

1. Herkenning: snelle voorselectie op miniatuurbeelden, daarna een exacte controle met beeldkenmerken (SIFT +
   homografie). Twijfelt die, dan helpt OCR (Tesseract, optioneel) met kaartnummer, setcode en naam.
2. Validatie: wat ook in de perfecte print staat (gedrukte lijnen, sterretjes, glanzende randen) is geen schade.
3. Verschil: wat in de scan anders is dan de print, maar nog niet gevonden werd (kreuk, deuk, kras, witte rand).
"""
import difflib
import glob
import os
import re
import threading

import cv2
import numpy as np

from kaart import _rect_from_pts, _refine_rect, align_to_reference, order_corners
from randen import _border_zone, _side_masks
from schade import _abs_ridge, _is_frame_line, _line_kernels

import config as C


INDEX_NAME = "_index.npz"


INDEX_VERSION = 2


TH_G = (30, 42)            # miniatuur grijs (b, h)


TH_C = (15, 21)            # miniatuur kleur (a, b in Lab)


_lock = threading.Lock()


_index = {"key": None, "data": None}


_ref_cache = {}            # pad -> (genormaliseerde kaart, sift-kenmerken)


# --------------------------------------------------------------------------------------------------------------
# Hulpfuncties + index
# --------------------------------------------------------------------------------------------------------------


def imread_any(path, flags=cv2.IMREAD_COLOR):
    """cv2.imread dat ook werkt met speciale tekens in het pad (é in Pokémon-namen) op Windows."""
    data = np.fromfile(path, np.uint8)
    return cv2.imdecode(data, flags) if data.size else None


def parse_name(path, root):
    """'database/POR_en/POR_en-039 hippopotas.png' -> ('POR_en', '039', 'hippopotas')."""
    rel = os.path.relpath(path, root)
    parts = rel.replace("\\", "/").split("/")
    folder = parts[0] if len(parts) > 1 else ""
    stem = os.path.splitext(parts[-1])[0]
    m = re.match(r"^\s*(?P<set>[^\s]+?)[-_ ](?P<num>[A-Za-z]{0,4}\d{1,4}[A-Za-z]?)(?:[\s_-]+(?P<name>.*))?$", stem)
    if m:
        s, num, name = m.group("set"), m.group("num"), (m.group("name") or "").strip()
    else:
        d = re.search(r"\d{1,4}", stem)
        s, num, name = folder, d.group(0) if d else "", stem
    return (folder or s), num, name.replace("_", " ").strip()


def norm_num(num):
    """'039' -> '39', 'TG05' -> 'TG5': voor vergelijken (voorloopnullen en hoofdletters tellen niet)."""
    m = re.match(r"^([A-Za-z]*)0*(\d+)([A-Za-z]?)$", str(num).strip())
    return (m.group(1).upper() + m.group(2) + m.group(3).upper()) if m else str(num).strip().upper()


def set_code(s):
    """'POR_en' -> 'POR' (taalcode weg)."""
    return re.sub(r"[_-](en|nl|de|fr|it|es|pt|jp|ja)$", "", s, flags=re.I).upper()


def prepare_reference(img):
    """Databankbeeld (BGR) -> kaart van CARD_W x CARD_H."""
    if img is None:
        return None
    return cv2.resize(img, (C.CARD_W, C.CARD_H), interpolation=cv2.INTER_AREA)


def _thumbs(card):
    """Kleine, belichtingsonafhankelijke miniaturen voor de voorselectie."""
    g = cv2.cvtColor(card, cv2.COLOR_BGR2GRAY).astype(np.float32)
    g = g / (cv2.GaussianBlur(g, (0, 0), 40) + 10)
    tg = cv2.resize(cv2.GaussianBlur(g, (0, 0), 3), TH_G, interpolation=cv2.INTER_AREA).ravel()
    lab = cv2.cvtColor(card, cv2.COLOR_BGR2LAB).astype(np.float32)
    tc = cv2.resize(cv2.GaussianBlur(lab[:, :, 1:], (0, 0), 6), TH_C, interpolation=cv2.INTER_AREA).ravel()

    def z(v):
        v = v - v.mean()
        return (v / (np.linalg.norm(v) + 1e-6)).astype(np.float32)
    return z(tg), z(tc)


def _db_dir():
    """Databankmap (config.DATABANK_DIR, standaard 'database' in de map van waaruit je het programma start)."""
    return C.DATABANK_DIR


def databank_status():
    """Korte tekst: welke databank wordt gebruikt (voor bij het opstarten)."""
    d = load_index(log=lambda *a: None)
    if d is None:
        return (f"databank niet gevonden: geen map '{os.path.abspath(_db_dir())}' met "
                "<set>/<set>-<nummer> <naam>.png")
    return f"databank: {os.path.abspath(d['root'])} - {len(d['files'])} kaarten in {len(set(d['sets']))} set(s)"


def list_files(root=None):
    root = root or _db_dir()
    return sorted(p for p in glob.glob(os.path.join(root, "*", "*.png")) if not os.path.basename(p).startswith("_"))


def load_index(root=None, rebuild=False, log=print):
    """Laadt (en werkt bij) de index van de databank. Retourneert dict of None als er geen databank is."""
    root = root or _db_dir()
    if not os.path.isdir(root):
        return None
    files = list_files(root)
    key = (root, tuple((f, os.path.getmtime(f)) for f in files))
    with _lock:
        if not rebuild and _index["key"] == key:
            return _index["data"]
        idx_path = os.path.join(root, INDEX_NAME)
        old = {}
        if not rebuild and os.path.exists(idx_path):
            try:
                d = np.load(idx_path, allow_pickle=False)
                if int(d["version"]) == INDEX_VERSION:
                    for i, f in enumerate(d["files"]):
                        old[(str(f), float(d["mtimes"][i]))] = (d["tg"][i], d["tc"][i])
            except Exception:  # noqa: BLE001 - kapotte index: gewoon opnieuw opbouwen
                old = {}
        rows, new = [], 0
        for f in files:
            rel = os.path.relpath(f, root)
            mt = os.path.getmtime(f)
            if (rel, mt) in old:
                tg, tc = old[(rel, mt)]
            else:
                card = prepare_reference(imread_any(f))
                if card is None:
                    log(f"  (databank) kan niet lezen: {rel}")
                    continue
                tg, tc = _thumbs(card)
                new += 1
                if new % 50 == 0:
                    log(f"  (databank) {new} kaarten ingelezen...")
            s, num, name = parse_name(f, root)
            rows.append((rel, mt, s, num, name, tg, tc))
        if not rows:
            return None
        data = {
            "root": root,
            "files": [r[0] for r in rows], "sets": [r[2] for r in rows], "nums": [r[3] for r in rows],
            "names": [r[4] for r in rows],
            "tg": np.stack([r[5] for r in rows]), "tc": np.stack([r[6] for r in rows]),
        }
        if new or len(old) != len(rows):
            try:
                np.savez(idx_path, version=INDEX_VERSION, files=np.array(data["files"]),
                         mtimes=np.array([r[1] for r in rows]), tg=data["tg"], tc=data["tc"])
            except OSError:
                pass
            if new:
                log(f"  (databank) index bijgewerkt: {len(rows)} kaarten ({new} nieuw)")
        _index["key"], _index["data"] = key, data
        return data


# --------------------------------------------------------------------------------------------------------------
# OCR (alleen als de beeldvergelijking twijfelt)
# --------------------------------------------------------------------------------------------------------------


def _tesseract():
    try:
        import pytesseract
    except ImportError:
        return None
    cmd = C.TESSERACT_CMD
    if not cmd:
        for p in (r"C:\Program Files\Tesseract-OCR\tesseract.exe", r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"):
            if os.path.exists(p):
                cmd = p
                break
    if cmd:
        pytesseract.pytesseract.tesseract_cmd = cmd
    try:
        pytesseract.get_tesseract_version()
    except Exception:  # noqa: BLE001 - programma niet gevonden
        return None
    return pytesseract


def _crop(card, box, scale=3.0):
    h, w = card.shape[:2]
    x0, y0, x1, y1 = box
    c = card[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)]
    return cv2.resize(c, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)


def _ocr_variants(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    g = cv2.createCLAHE(2.0, (8, 8)).apply(g)
    yield g
    _, b = cv2.threshold(cv2.GaussianBlur(g, (0, 0), 1.0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    yield b
    yield 255 - b


def read_text(card):
    """OCR van nummer/setcode (onderaan) en naam (bovenaan). Retourneert dict (lege velden als niet leesbaar)."""
    out = {"available": False, "number": None, "total": None, "set": None, "name": None, "raw": {}}
    tess = _tesseract()
    if tess is None:
        return out
    out["available"] = True
    # ---- nummer + set: hele onderstrook (nieuwe kaarten links, oudere rechts)
    best = None
    texts = []
    for v in _ocr_variants(_crop(card, getattr(C, "OCR_NUMBER_BOX", (0.02, 0.915, 0.98, 0.985)))):
        try:
            t = tess.image_to_string(v, config="--psm 6")
        except Exception:  # noqa: BLE001
            continue
        texts.append(t)
        t2 = t.replace("O", "0").replace("o", "0") if re.search(r"\d", t) else t
        m = re.search(r"(?<![\d])(\d{1,3})\s*/\s*(\d{2,3})(?!\d)", t2) or re.search(r"(?<![\d])(\d{3})\s*/()", t2)
        if m:
            # setcode: het woord vlak voor het nummer (2-5 tekens, geen losse regulatieletter of taalcode)
            before = re.findall(r"[A-Za-z0-9]{2,5}", t[:t.find(m.group(1)) if m.group(1) in t else len(t)])
            before = [w for w in before if w.upper() not in ("EN", "NL", "DE", "FR") and not w.isdigit()]
            cand = (m.group(1), m.group(2) or None, before[-1].upper() if before else None)
            if best is None or (cand[2] and not best[2]):
                best = cand
    hits = [ln.strip() for t in texts for ln in t.splitlines() if re.search(r"\d{2,3}\s*/", ln)]
    out["raw"]["onder"] = (hits[0] if hits else "")[:80]
    if best:
        out["number"], out["total"], out["set"] = best
    # ---- naam
    lines = []
    skip = {"ENERGY", "BASIC", "STAGE", "STAGE1", "STAGE2", "HP", "ITEM", "TRAINER", "SUPPORTER", "TOOL", "STADIUM",
            "EVOLVES", "FROM", "POKEMON", "BASIS"}
    g = cv2.cvtColor(_crop(card, getattr(C, "OCR_NAME_BOX", (0.04, 0.03, 0.72, 0.12))), cv2.COLOR_BGR2GRAY)
    g = cv2.GaussianBlur(g, (0, 0), 1.2)
    # donkere naam op een lichte/gekleurde (vaak verlopende) achtergrond: lokale drempel i.p.v. een globale
    for bs, cc in ((81, 30), (51, 25)):
        v = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, bs, cc)
        try:
            t = tess.image_to_string(v, config="--psm 6")
        except Exception:  # noqa: BLE001
            continue
        for ln in t.splitlines():
            ln = re.sub(r"[^A-Za-zÀ-ÿ' -]", " ", ln)
            words = [w for w in ln.split() if len(w) >= 3 and w.upper().strip("'-") not in skip
                     and sum(ch.isalpha() for ch in w) >= 0.8 * len(w)]
            if words and sum(len(w) for w in words) >= 4:
                lines.append(" ".join(words))
    out["raw"]["boven"] = " | ".join(lines)
    if lines:
        # naam = langste reeks woorden met een hoofdletter vooraan ("Aurora Energy", "Rowlet", "Pikachu ex");
        # OCR-ruis is meestal een brij kleine letters
        runs = []
        for ln in lines:
            cur = []
            for w in ln.split() + [""]:
                if re.match(r"^[A-ZÀ-Ý][a-zà-ÿ'-]{2,11}$", w) or (cur and w in ("ex", "EX", "V", "VMAX", "VSTAR", "GX")):
                    cur.append(w)
                else:
                    if cur:
                        runs.append(" ".join(cur))
                    cur = []
        out["name"] = max(runs, key=len) if runs else None
        out["name_lines"] = lines
    return out


def name_similarity(ocr, name):
    """0..1: hoe goed past een databanknaam bij de gelezen regels bovenaan (OCR-fouten toegestaan)."""
    lines = (ocr or {}).get("name_lines") or ([ocr["name"]] if (ocr or {}).get("name") else [])
    name = name.lower()
    best = 0.0
    for ln in lines:
        ln = ln.lower()
        best = max(best, difflib.SequenceMatcher(None, name, ln).ratio())
        for w in range(len(name) - 2, len(name) + 3):          # naam als stuk van een langere regel
            for i in range(0, max(1, len(ln) - w + 1)):
                best = max(best, difflib.SequenceMatcher(None, name, ln[i:i + w]).ratio())
    return best


# --------------------------------------------------------------------------------------------------------------
# Herkenning
# --------------------------------------------------------------------------------------------------------------


def _sift_gray(card):
    g = cv2.cvtColor(card, cv2.COLOR_BGR2GRAY)
    return cv2.createCLAHE(2.0, (8, 8)).apply(g)


def _sift(card):
    sift = cv2.SIFT_create(nfeatures=3000)
    return sift.detectAndCompute(_sift_gray(card), None)


def _reference(path):
    """Genormaliseerde databankkaart + SIFT-kenmerken (in het geheugen bewaard)."""
    with _lock:
        if path in _ref_cache:
            return _ref_cache[path]
    card = prepare_reference(imread_any(path))
    if card is None:
        return None
    kp, des = _sift(card)
    with _lock:
        if len(_ref_cache) > 64:
            _ref_cache.pop(next(iter(_ref_cache)))
        _ref_cache[path] = (card, kp, des)
    return card, kp, des


def _verify(scan_kp, scan_des, ref_kp, ref_des):
    """Geometrisch consistente overeenkomsten databank -> scan. Retourneert (aantal, spreiding 0..1, homografie).
    'spreiding' = deel van een 4x6-raster over de kaart met overeenkomsten: de echte kaart klopt overal, een
    andere kaart uit dezelfde set hoogstens in het kader/de tekstvakken."""
    if scan_des is None or ref_des is None or len(ref_kp) < 10 or len(scan_kp) < 10:
        return 0, 0.0, None
    matches = cv2.BFMatcher(cv2.NORM_L2).knnMatch(ref_des, scan_des, k=2)
    good = [m for m, n in (p for p in matches if len(p) == 2) if m.distance < 0.75 * n.distance]
    if len(good) < 8:
        return len(good) // 2, 0.0, None
    src = np.float32([ref_kp[m.queryIdx].pt for m in good])
    dst = np.float32([scan_kp[m.trainIdx].pt for m in good])
    H, inl = cv2.findHomography(src, dst, cv2.RANSAC, 4.0)
    if H is None:
        return 0, 0.0, None
    n = int(inl.sum())
    p = dst[inl.ravel() > 0]
    gx = np.clip((p[:, 0] / C.CARD_W * 4).astype(int), 0, 3)
    gy = np.clip((p[:, 1] / C.CARD_H * 6).astype(int), 0, 5)
    cov = float((np.bincount(gy * 4 + gx, minlength=24) >= 2).mean())
    # zinnige homografie: de databankkaart moet ongeveer op de scankaart vallen (geen spiegeling/vervorming)
    corners = np.float32([[0, 0], [C.CARD_W, 0], [C.CARD_W, C.CARD_H], [0, C.CARD_H]]).reshape(-1, 1, 2)
    moved = cv2.perspectiveTransform(corners, H).reshape(-1, 2)
    if np.abs(moved - corners.reshape(-1, 2)).max() > 0.15 * C.CARD_W:
        return n // 3, cov, None
    return n, cov, H


def identify(card, log=print, use_ocr=None):
    """
    card: genormaliseerde BGR-kaart (CARD_W x CARD_H) uit kaart.normalize_card.
    use_ocr: True (altijd tekst lezen), False (nooit), "auto" (alleen als de beeldvergelijking niet overtuigt).
    Retourneert dict: found, set, number, name, path, inliers, confidence ('hoog'/'laag'), H (databank -> scan),
    ocr (wat er van de kaart gelezen is), candidates (top 5).
    """
    if use_ocr is None:
        use_ocr = C.USE_OCR
    db = load_index(log=log)
    if db is None:
        return {"found": False, "set": None, "number": None, "name": None, "path": None, "inliers": 0,
                "confidence": None, "H": None, "ocr": None, "candidates": [],
                "error": f"geen databank gevonden in '{_db_dir()}'"}
    if use_ocr == "auto":
        res = _match(card, db, {"available": False})
        if res["found"] and res["confidence"] == "hoog":
            return res
        use_ocr = True
    return _match(card, db, read_text(card) if use_ocr else {"available": False})


def _match(card, db, ocr):
    res = {"found": False, "set": None, "number": None, "name": None, "path": None, "inliers": 0,
           "confidence": None, "H": None, "ocr": None, "candidates": []}
    if ocr.get("available"):
        res["ocr"] = {k: v for k, v in ocr.items() if k not in ("raw", "name_lines", "available")}
        res["ocr"]["gelezen"] = ocr.get("raw", {})

    # --- voorselectie: miniatuurgelijkenis + OCR-hints
    tg, tc = _thumbs(card)
    sim = 0.6 * (db["tg"] @ tg) + 0.4 * (db["tc"] @ tc)              # -1 .. 1
    score = sim.copy()
    n_db = len(db["files"])
    if ocr.get("number"):
        num_ok = np.array([norm_num(n) == norm_num(ocr["number"]) for n in db["nums"]])
        score += 0.25 * num_ok
    if ocr.get("set"):
        set_ok = np.array([set_code(s) == ocr["set"].upper() for s in db["sets"]])
        score += 0.15 * set_ok
    if ocr.get("name"):
        score += 0.2 * np.array([name_similarity(ocr, n) for n in db["names"]])
    k = min(n_db, C.ID_SHORTLIST)
    order = list(np.argsort(-score)[:k])
    if ocr.get("number"):                                                # alle kaarten met dit nummer ook proberen
        extra = [i for i in np.nonzero(num_ok)[0] if i not in order]
        order += sorted(extra, key=lambda i: -score[i])[:6]

    # --- controle met beeldkenmerken
    skp, sdes = _sift(card)
    cands = []
    for i in order:
        ref = _reference(os.path.join(db["root"], db["files"][i]))
        if ref is None:
            continue
        n, cov, H = _verify(skp, sdes, ref[1], ref[2])
        cands.append((n, float(score[i]), i, H, cov))
        if n >= 4 * C.ID_MIN_INLIERS and len(cands) >= 2:
            break                                                        # overduidelijk: niet verder zoeken
    cands.sort(key=lambda c: (-c[0] * c[4], -c[1]))
    res["candidates"] = [{"set": db["sets"][i], "number": db["nums"][i], "name": db["names"][i],
                          "inliers": int(n), "spreiding": round(cv, 2), "gelijkenis": round(s, 3)}
                         for n, s, i, _, cv in cands[:5]]
    if not cands:
        return res
    n, s, i, H, cov = cands[0]
    second = cands[1][0] if len(cands) > 1 else 0
    min_inl = C.ID_MIN_INLIERS
    if n >= min_inl and H is not None and cov >= C.ID_MIN_COVERAGE:
        res.update(found=True, set=db["sets"][i], number=db["nums"][i], name=db["names"][i],
                   path=os.path.join(db["root"], db["files"][i]), inliers=int(n), H=H,
                   confidence="hoog" if n >= 2 * min_inl and n >= 1.5 * second else "laag")
    return res


def match_reference(card, path):
    """Snelle hercontrole tegen één bekende databankkaart: (overeenkomsten, spreiding, homografie)."""
    ref = _reference(path)
    if ref is None:
        return 0, 0.0, None
    skp, sdes = _sift(card)
    return _verify(skp, sdes, ref[1], ref[2])


def correct_corners(frame, corners, ident, max_frac=None):
    """
    Kaartranden corrigeren met de databankkaart. De databankkaart is de kaart precies tot aan de rand; via de
    herkenning (homografie databank -> rechtgezette scan) weten we dus waar de echte kaartrand in de scan ligt.
    Handig als de randzoeker de rand van de plaat of een glimmende rand ernaast pakte.
    frame: (rechtgezet) camerabeeld; corners: de gebruikte hoekpunten (LB, RB, RO, LO) in dat beeld.
    Retourneert (nieuwe hoekpunten, nieuwe homografie, max. verschuiving in px van de kaart) of None.
    """
    if not ident or not ident.get("found") or ident.get("H") is None or ident.get("confidence") != "hoog":
        return None
    W, Hh = C.CARD_W, C.CARD_H
    dst = np.float32([[0, 0], [W - 1, 0], [W - 1, Hh - 1], [0, Hh - 1]])
    # alleen met een databankbeeld dat echt de hele kaart is (kaartverhouding 63:88)
    raw = imread_any(ident["path"])
    if raw is None:
        return None
    rh, rw = raw.shape[:2]
    if rw > rh:
        rw, rh = rh, rw
    if abs(rw / rh - 63 / 88) > 0.02:
        return None
    H = np.asarray(ident["H"], np.float64)
    q = cv2.perspectiveTransform(dst.reshape(-1, 1, 2), H).reshape(-1, 2)     # echte hoeken in de scankaart
    shift = float(np.abs(q - dst).max())
    if shift < getattr(C, "DB_EDGE_MIN_PX", 3.0) or shift > (max_frac or getattr(C, "DB_EDGE_MAX_FRAC", 0.06)) * Hh:
        return None
    c_old = order_corners(corners).astype(np.float32)
    M_old = cv2.getPerspectiveTransform(c_old, dst)
    new = cv2.perspectiveTransform(q.reshape(-1, 1, 2).astype(np.float64), np.linalg.inv(M_old)).reshape(-1, 2)
    # nog even fijn op de echte rand leggen (smalle band: de plaatrand ligt te ver weg om gekozen te worden)
    try:
        out = _refine_rect(frame, _rect_from_pts(new), bands=(0.008, 0.005))
        if out is not None and out[0] is not None:
            fine = order_corners(out[0])
            if np.abs(fine - order_corners(new)).max() <= 0.008 * max(Hh, np.ptp(new[:, 1])):
                new = fine
    except (cv2.error, np.linalg.LinAlgError):
        pass
    new = order_corners(new).astype(np.float32)
    M_new = cv2.getPerspectiveTransform(new, dst)
    H_new = M_new @ np.linalg.inv(M_old) @ H
    return new, H_new, shift


def reference_card(path):
    """Genormaliseerde databankkaart (BGR) voor een pad uit identify()."""
    r = _reference(path)
    return None if r is None else r[0]


def report_entry(ident):
    """Herkenning als JSON-vriendelijke dict voor het rapport (zonder homografie)."""
    if not ident:
        return {"gevonden": False}
    e = {"gevonden": bool(ident.get("found")), "set": ident.get("set"), "nummer": ident.get("number"),
         "naam": ident.get("name"), "databankbestand": ident.get("path"), "zekerheid": ident.get("confidence"),
         "overeenkomsten": int(ident.get("inliers") or 0)}
    if ident.get("error"):
        e["fout"] = ident["error"]
    if ident.get("ocr"):
        e["gelezen_op_kaart"] = ident["ocr"]
    if ident.get("candidates"):
        e["kandidaten"] = ident["candidates"][:3]
    return e


def summary(ident):
    """Korte tekst voor het rapport/venster."""
    if not ident:
        return "kaart: niet herkend"
    if ident.get("error"):
        return f"kaart: {ident['error']}"
    if not ident.get("found"):
        o = ident.get("ocr") or {}
        read = " ".join(str(x) for x in (o.get("set"), o.get("number"), o.get("name")) if x)
        return "kaart: niet in de databank gevonden" + (f" (gelezen: {read})" if read else "")
    return f"kaart: {ident['name']} ({ident['set']} {ident['number']}, zekerheid {ident['confidence']})"


# --------------------------------------------------------------------------------------------------------------
# Validatie: gevonden fouten tegen de print controleren
# --------------------------------------------------------------------------------------------------------------


def align_reference(card, ident):
    """Databankkaart -> beeld op dezelfde plek als de scan. Retourneert (beeld, geldig-masker, info) of None."""
    if not ident or not ident.get("found") or ident.get("H") is None:
        return None
    ref = reference_card(ident["path"])
    if ref is None:
        return None
    h, w = card.shape[:2]
    H = np.asarray(ident["H"], np.float64)
    warped = cv2.warpPerspective(ref, H, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    valid = cv2.warpPerspective(np.full(ref.shape[:2], 255, np.uint8), H, (w, h), flags=cv2.INTER_NEAREST)
    fine, info = align_to_reference(card, warped, max_shift=15.0)
    if info["ok"]:
        # dezelfde fijne correctie ook op het geldig-masker (zelfde pijplijn: affien + perspectief)
        warped = fine
    valid = cv2.erode(valid, np.ones((5, 5), np.uint8)) > 0
    return warped, valid, info


def _photometric(card, ref, mask):
    """Per kleurkanaal een lineaire afbeelding print -> scan (andere lamp/camera), via kwantielen op 'mask'."""
    out = np.empty_like(ref, dtype=np.float32)
    cb = cv2.GaussianBlur(card, (0, 0), 2).astype(np.float32)
    rb = cv2.GaussianBlur(ref, (0, 0), 2).astype(np.float32)
    qs = np.arange(10, 91, 10)
    for ch in range(3):
        a = np.percentile(rb[..., ch][mask], qs)
        b = np.percentile(cb[..., ch][mask], qs)
        if np.ptp(a) < 5:
            k, o = 1.0, float(np.median(b - a))
        else:
            k, o = np.polyfit(a, b, 1)
        out[..., ch] = ref[..., ch].astype(np.float32) * k + o
    return np.clip(out, 0, 255)


def _lum(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return g / (cv2.GaussianBlur(g, (0, 0), 25) + 5)


def _line_map(img):
    """Lijn-/randsterkte van de print (dunne lijn licht of donker + stap), met 2 px uitlijntolerantie."""
    L = _lum(img)
    r = _abs_ridge(L, 1.5)
    b = cv2.GaussianBlur(L, (0, 0), 1.0)
    g = cv2.magnitude(cv2.Sobel(b, cv2.CV_32F, 1, 0), cv2.Sobel(b, cv2.CV_32F, 0, 1)) / 8.0
    s = r + 0.5 * g
    return cv2.dilate(s, np.ones((5, 5), np.uint8))


def _blob_map(img):
    L = _lum(img)
    d = np.abs(cv2.GaussianBlur(L, (0, 0), 2.5) - cv2.GaussianBlur(L, (0, 0), 8.0))
    return cv2.dilate(d, np.ones((5, 5), np.uint8))


def _line_in_print(S, gmed, mask_band, valid, strong_check=True):
    """True als de print op deze lijn zelf een lijn heeft. Retourneert (is_print, verhouding)."""
    ring = (cv2.dilate(mask_band, np.ones((31, 31), np.uint8)) > 0) & ~(cv2.dilate(mask_band, np.ones((11, 11), np.uint8)) > 0)
    on_px = (mask_band > 0) & valid
    ring &= valid
    if on_px.sum() < 10 or ring.sum() < 10:
        return False, 0.0
    on = float(np.percentile(S[on_px], 60))
    off = float(np.median(S[ring])) + 1e-6
    ratio = on / off
    # of: de print heeft daar zelf een heel sterke lijn (druk gebied met veel lijnen: verhouding zegt dan weinig)
    strong = strong_check and on >= getattr(C, "VAL_LINE_ABS_STRONG", 6.0) * gmed
    return (ratio >= C.VAL_LINE_RATIO and on >= C.VAL_LINE_ABS * gmed) or strong, ratio


def validate(card, ident, scratches=(), dents=(), creases=(), white_mask=None, log=print):
    """
    card: genormaliseerde scan (referentieopname). ident: resultaat van identify().
    scratches: lijst contouren; dents/creases: lijsten dicts (contour, center, long_side, path).
    Retourneert dict met de gefilterde lijsten, het nieuwe witmasker (+ per zijde, boxes) en info.
    Zonder databankkaart: alles ongewijzigd, info['ok'] = False.
    """
    res = {"scratches": list(scratches), "dents": list(dents), "creases": list(creases),
           "white_mask": white_mask, "white_per_side": None, "white_boxes": None,
           "info": {"ok": False}, "reference": None, "removed": {"scratches": [], "dents": [], "creases": [], "white": []}}
    al = align_reference(card, ident)
    if al is None:
        res["info"]["reason"] = "geen databankkaart" if not (ident or {}).get("found") else "uitlijnen mislukt"
        return res
    ref, valid, ainfo = al
    res["reference"] = ref
    res["valid"] = valid
    h, w = card.shape[:2]
    info = {"ok": True, "databank": ident["path"], "uitlijning_cc": round(float(ainfo.get("cc", 0.0)), 3),
            "fijn_uitgelijnd": bool(ainfo.get("ok"))}

    # ---- krassen en kreuken: lijn in de print?
    S = _line_map(ref)
    gmed = float(np.median(S[valid])) + 1e-6
    kept = []
    for c in scratches:
        band = np.zeros((h, w), np.uint8)
        cv2.drawContours(band, [c], -1, 255, -1)
        is_print, ratio = _line_in_print(S, gmed, band, valid)
        (kept if not is_print else res["removed"]["scratches"]).append(c)
    res["scratches"] = kept
    kept = []
    for k in creases:
        band = np.zeros((h, w), np.uint8)
        if k.get("path") is not None:
            cv2.polylines(band, [np.asarray(k["path"]).astype(np.int32).reshape(-1, 1, 2)], False, 255, 5)
        else:
            cv2.drawContours(band, [k["contour"]], -1, 255, -1)
        is_print, ratio = _line_in_print(S, gmed, band, valid, strong_check=False)
        k["print_ratio"] = round(ratio, 2)
        (kept if not is_print else res["removed"]["creases"]).append(k)
    res["creases"] = kept

    # ---- deuken: stip/vlek in de print?
    B = _blob_map(ref)
    bmed = float(np.median(B[valid])) + 1e-6
    yy, xx = np.mgrid[0:h, 0:w]
    kept = []
    for d in dents:
        cx, cy = d["center"]
        r = max(6.0, 0.5 * float(d.get("long_side", 12)))
        dist = np.hypot(xx - cx, yy - cy)
        disk, ring = (dist <= r) & valid, (dist > r + 5) & (dist <= r + 25) & valid
        if disk.sum() < 5 or ring.sum() < 10:
            kept.append(d)
            continue
        on, off = float(B[disk].max()), float(np.median(B[ring])) + 1e-6
        d["print_ratio"] = round(on / off, 2)
        is_print = on / off >= C.VAL_BLOB_RATIO and on >= C.VAL_BLOB_ABS * bmed
        (kept if not is_print else res["removed"]["dents"]).append(d)
    res["dents"] = kept

    # ---- witte randen: is de print daar zelf al licht/onverzadigd?
    if white_mask is not None and white_mask.any():
        sides = _side_masks(h, w, C.BORDER_MARGIN)
        zone = np.zeros((h, w), bool)
        for m in sides.values():
            zone |= m > 0
        fitm = zone & valid & ~(cv2.dilate(white_mask, np.ones((9, 9), np.uint8)) > 0)
        if fitm.sum() < 500:
            fitm = valid
        exp = _photometric(card, ref, fitm).astype(np.uint8)
        hsv_e = cv2.cvtColor(exp, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv_s = cv2.cvtColor(card, cv2.COLOR_BGR2HSV).astype(np.float32)
        k3 = np.ones((5, 5), np.uint8)
        v_exp_max = cv2.dilate(hsv_e[..., 2], k3)                  # 2 px uitlijntolerantie
        s_exp_min = cv2.erode(hsv_e[..., 1], k3)
        wear = (hsv_s[..., 2] > v_exp_max + C.VAL_WHITE_DV) | \
               ((s_exp_min > 60) & (hsv_s[..., 1] < C.VAL_WHITE_SAT_FRAC * s_exp_min))
        n, lab, st, cen = cv2.connectedComponentsWithStats((white_mask > 0).astype(np.uint8), connectivity=8)
        clean = np.zeros((h, w), np.uint8)
        boxes = []
        for i in range(1, n):
            comp = lab == i
            frac = float(wear[comp].mean())
            x, y, bw, bh = st[i, :4]
            if frac >= C.VAL_WHITE_FRAC:
                clean[comp] = 255
                boxes.append((int(x), int(y), int(bw), int(bh)))
            else:
                res["removed"]["white"].append((int(x), int(y), int(bw), int(bh)))
        per_side = {}
        for side, m in sides.items():
            area = max(int((m > 0).sum()), 1)
            per_side[side] = float(round(int((cv2.bitwise_and(clean, m) > 0).sum()) / area * 100, 3))
        res["white_mask"], res["white_per_side"], res["white_boxes"] = clean, per_side, boxes

    info["weggefilterd"] = {k: len(v) for k, v in res["removed"].items()}
    res["info"] = info
    if any(info["weggefilterd"].values()):
        log("  Databank: als print herkend en weggefilterd: " +
            ", ".join(f"{v} {k}" for k, v in info["weggefilterd"].items() if v))
    return res


def draw_validation(card, val, scratches, dents):
    """Debugbeeld: links de scan (rood = echte fout, grijs = weggefilterd als print), rechts de databankkaart."""
    out = card.copy()
    rem = val["removed"]
    cv2.drawContours(out, rem["scratches"], -1, (110, 110, 110), 2)
    for d in rem["dents"] + rem["creases"]:
        cv2.drawContours(out, [d["contour"]], -1, (110, 110, 110), 2)
    for (x, y, bw, bh) in rem["white"]:
        cv2.rectangle(out, (x - 3, y - 3), (x + bw + 3, y + bh + 3), (110, 110, 110), 2)
    cv2.drawContours(out, list(scratches), -1, (0, 0, 255), 2)
    for d in dents or []:
        cv2.drawContours(out, [d["contour"]], -1, (255, 200, 0), 2)
    ref = val.get("reference")
    if ref is None:
        return out
    cv2.putText(out, "scan: rood/blauw = schade, grijs = print", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
    r = ref.copy()
    cv2.putText(r, "databank (uitgelijnd)", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
    return np.hstack([out, r])


# --------------------------------------------------------------------------------------------------------------
# Verschil met de print: schade die nog niet gevonden werd
# --------------------------------------------------------------------------------------------------------------


def _log_hp(img, sig=12.0):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) if img.ndim == 3 else img.astype(np.float32)
    lg = np.log(g + 6.0)
    return lg - cv2.GaussianBlur(lg, (0, 0), sig)


def residual_stack(cards, ref, valid, tol=2):
    """Per opname |scan - print| (log, hoogdoorlaat, contrast per opname aangepast, 'tol' px uitlijntolerantie).
    Retourneert array (F, H, W)."""
    # de databankkaart is scherper dan de camera: zelfde onscherpte geven (beste overeenkomst met de mediaanopname)
    med = np.median(np.stack([cv2.GaussianBlur(_log_hp(c), (0, 0), 0.8) for c in cards[:7]]), axis=0)
    base = _log_hp(ref)
    best = None
    for sg in (0.8, 1.2, 1.7, 2.3, 3.0):
        bb = cv2.GaussianBlur(base, (0, 0), sg)
        cc = float(np.corrcoef(bb[valid][::7], med[valid][::7])[0, 1])
        if best is None or cc > best[0]:
            best = (cc, bb)
    b = best[1]
    se = np.ones((2 * tol + 1, 2 * tol + 1), np.uint8)
    m = valid & (np.abs(b) < np.percentile(np.abs(b[valid]), 99))
    out = []
    for c in cards:
        a = cv2.GaussianBlur(_log_hp(c), (0, 0), 0.8)
        k = float(np.sum(a[m] * b[m]) / (np.sum(b[m] * b[m]) + 1e-6))      # contrast van deze opname t.o.v. de print
        k = float(np.clip(k, 0.3, 2.0))
        lo, hi = cv2.erode(k * b, se), cv2.dilate(k * b, se)
        r = np.maximum(a - hi, 0) + np.maximum(lo - a, 0)
        r[~valid] = 0
        out.append(r)
    return np.stack(out), b


def _z(M, valid, sig=60):
    """Score in eenheden lokale ruis (zoals bij de krassen/deuken)."""
    vals = M[valid]
    med = float(np.median(vals))
    mad = max(float(np.median(np.abs(vals - med))) * 1.4826, float(np.percentile(vals, 75)) - med,
              getattr(C, "DIFF_ABS_NOISE", 0.03))                # vaste ondergrens (log-eenheden): rustige kaart niet opblazen
    dev = np.where(valid, np.minimum(np.abs(M - med), 2.5 * mad), 0).astype(np.float32)
    wg = cv2.GaussianBlur(valid.astype(np.float32), (0, 0), sig) + 1e-3
    loc = cv2.GaussianBlur(dev, (0, 0), sig) / wg * 1.25
    z = (M - med) / np.maximum(loc, mad)
    z[~valid] = 0
    return z.astype(np.float32)


def _line_response(z, L=41, n=16):
    """Gemiddelde van z langs lijnstukken (max over richtingen): lijnen steken boven ruis/puntjes uit."""
    return np.max([cv2.filter2D(z, -1, k) for k in _line_kernels(L, n)], axis=0)


def find_differences(cards, ref, valid, exclude=None, log=print, crease_pct=None, white=True, debug=False):
    """
    cards: uitgelijnde opnames (BGR, CARD_W x CARD_H); ref: uitgelijnde databankkaart; valid: bool-masker.
    exclude: masker (255) van al gevonden krassen/kreuken/deuken (die worden niet dubbel geteld).
    Retourneert dict: creases (lijst dicts zoals detect_creases), dents (lijst dicts), white_mask, maps.
    """
    h, w = ref.shape[:2]
    m = int(getattr(C, "DIFF_EDGE_MARGIN", 0.03) * w)
    inner = np.zeros((h, w), bool)
    inner[m:h - m, m:w - m] = True
    v_in = valid & inner
    R, b = residual_stack(cards, ref, valid)
    # sterke printranden (tekst, kaders) wegen minder: daar geeft een halve pixel uitlijnverschil al een 'verschil'
    E = cv2.magnitude(cv2.Sobel(b, cv2.CV_32F, 1, 0), cv2.Sobel(b, cv2.CV_32F, 0, 1))
    E = cv2.dilate(E, np.ones((5, 5), np.uint8))
    e0 = float(np.percentile(E[valid], 80)) + 1e-6
    wgt = 1.0 / (1.0 + (E / e0) ** 2)
    e_edge = float(np.percentile(E[valid], getattr(C, "DIFF_EDGE_PCT", 92)))
    e_mark = float(np.percentile(E[valid], getattr(C, "DIFF_MARK_EDGE_PCT", 75)))
    # in veel opnames anders dan de print (kreuk/vouw: een vouw is overal zichtbaar) vs. in enkele (deuk)
    # vouw/kreuk glimt vaak maar in een paar opnames: hoog percentiel (2e hoogste bij 15 opnames)
    if crease_pct is None:
        crease_pct = getattr(C, "DIFF_CREASE_PCT", 90 if len(cards) >= 6 else 50)
    many = np.percentile(R, crease_pct, axis=0)
    some = np.percentile(R, 85, axis=0)
    zm = _z(cv2.GaussianBlur(many, (0, 0), 1.0), v_in) * wgt
    zs = _z(cv2.GaussianBlur(some, (0, 0), 1.5), v_in) * wgt
    # holo/glanzende vlakken: de opnames verschillen daar onderling overal sterk -> daar strenger zijn voor plekjes
    Ls = np.stack([cv2.GaussianBlur(_log_hp(c), (0, 0), 1.5) for c in cards])
    var = cv2.GaussianBlur(Ls.std(axis=0), (0, 0), 25)
    holo = np.clip(var / (float(np.median(var[v_in])) + 1e-6), 1.0, 4.0) if len(cards) >= 3 else np.ones((h, w), np.float32)
    zs = zs / holo
    excl = np.zeros((h, w), bool) if exclude is None else (cv2.dilate(exclude, np.ones((15, 15), np.uint8)) > 0)
    excl_wide = None if exclude is None else (cv2.dilate(exclude, np.ones((31, 31), np.uint8)) > 0)

    # ---- kreuken: rechte lijn (mag schuin lopen) die in veel opnames afwijkt van de print
    creases = []
    gref = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY).astype(np.float32)
    S_ref = _line_map(ref)
    s_med = float(np.median(S_ref[valid])) + 1e-6
    Lref = cv2.GaussianBlur(gref / (cv2.GaussianBlur(gref, (0, 0), 25) + 5), (0, 0), 2.0)
    lr = _line_response(np.where(excl, 0, np.clip(zm, 0, 10)), L=getattr(C, "DIFF_LINE_LEN", 61))
    thr = getattr(C, "DIFF_CREASE_THR", 1.0)
    binm = ((lr > thr * 0.8) & v_in & ~excl).astype(np.uint8) * 255
    # HoughLinesP trekt willekeurige punten: met vaste startwaarden (drie rondes samen) hangt het resultaat niet meer
    # af van toeval (anders werd een kreuk de ene run wel en de andere niet gevonden)
    segs = []
    for seed in (1, 2, 3):
        cv2.setRNGSeed(seed)
        s_ = cv2.HoughLinesP(binm, 1, np.pi / 180, 40, minLineLength=int(0.12 * w), maxLineGap=30)
        if s_ is not None:
            segs.append(s_.reshape(-1, 4))
    segs = np.unique(np.vstack(segs), axis=0) if segs else np.zeros((0, 4), np.int32)
    groups = []
    for x1, y1, x2, y2 in segs:
        u = np.array([x2 - x1, y2 - y1], np.float32)
        u /= np.linalg.norm(u) + 1e-6
        if u[0] < 0 or (u[0] == 0 and u[1] < 0):
            u = -u
        nrm = np.array([-u[1], u[0]])
        off = float(np.array([x1, y1]) @ nrm)
        for g in groups:
            if abs(float(g["u"] @ u)) > np.cos(np.radians(4)) and abs(off - float(g["p"][0] @ g["nrm"])) < 12:
                g["pts"] += [(x1, y1), (x2, y2)]
                break
        else:
            groups.append({"u": u, "nrm": nrm, "p": [np.array([x1, y1], np.float32)], "pts": [(x1, y1), (x2, y2)]})
    for g in groups:
        P_ = np.array(g["pts"], np.float32)
        vx, vy, x0, y0 = cv2.fitLine(P_.reshape(-1, 1, 2), cv2.DIST_L2, 0, 0.01, 0.01).ravel()
        u, c0 = np.array([vx, vy]), np.array([x0, y0])
        t = (P_ - c0) @ u
        p0, p1 = c0 + t.min() * u, c0 + t.max() * u
        L = float(np.linalg.norm(p1 - p0))
        if debug:
            print("  kandidaat", p0.round(), p1.round(), int(L))
        if L < getattr(C, "DIFF_CREASE_MIN_FRAC", 0.2) * w:
            continue
        # langste aaneengesloten stuk waar de lijn echt aanwezig is (de rest van de Hough-lijn is ruis)
        full_ = np.linspace(p0, p1, max(2, int(L))).astype(np.float32)
        fx = np.clip(full_[:, 0].astype(int), 0, w - 1)
        fy = np.clip(full_[:, 1].astype(int), 0, h - 1)
        pres = np.convolve((lr[fy, fx] > thr * 0.7).astype(np.float32), np.ones(31) / 31, mode="same") > 0.5
        if not pres.any():
            continue
        runs = np.split(np.arange(len(pres)), np.where(np.diff(pres.astype(int)) != 0)[0] + 1)
        run = max((r_ for r_ in runs if pres[r_[0]]), key=len)
        p0, p1 = full_[run[0]], full_[run[-1]]
        L = float(np.linalg.norm(p1 - p0))
        if debug:
            print("    stuk", p0.round(), p1.round(), int(L))
        if L < getattr(C, "DIFF_CREASE_MIN_FRAC", 0.2) * w:
            continue
        if L < 0.5 * w:
            # korte vouw: loopt vanaf een kaartrand naar binnen (in het verlengde ligt de rand dichtbij)
            dvec = (p1 - p0) / (L + 1e-6)
            reach = []
            for pe, dv in ((p1, dvec), (p0, -dvec)):
                ts = []
                for k_, lim in ((0, w - 1), (1, h - 1)):
                    if dv[k_] > 1e-6:
                        ts.append((lim - pe[k_]) / dv[k_])
                    elif dv[k_] < -1e-6:
                        ts.append(-pe[k_] / dv[k_])
                reach.append(min(ts) if ts else 1e9)
            if min(reach) > 0.14 * w:
                continue
        path = full_[run[0]:run[-1] + 1]
        xi = np.clip(path[:, 0].astype(int), 0, w - 1)
        yi = np.clip(path[:, 1].astype(int), 0, h - 1)
        # echte lijn: duidelijk sterker dan evenwijdige lijnen ernaast (geen drukke/glanzende strook)
        nrm_ = np.array([-u[1], u[0]])
        on = float(np.median(lr[yi, xi]))
        offv = []
        for dd in (-16, -11, 11, 16):
            q = path + dd * nrm_
            offv.append(float(np.median(lr[np.clip(q[:, 1].astype(int), 0, h - 1), np.clip(q[:, 0].astype(int), 0, w - 1)])))
        if debug:
            print("    on %.2f naast %.2f" % (on, np.median(offv)), "aanwezig %.2f" % float(np.mean(lr[yi, xi] > thr * 0.7)))
        if on < getattr(C, "DIFF_CREASE_CONTRAST", 2.0) * max(np.median(offv), 1e-3):
            continue
        if exclude is not None and float(np.mean(excl_wide[yi, xi])) > 0.4:
            continue                                            # al gevonden als kras/kreuk
        edge_d = np.minimum(np.minimum(path[:, 0], w - 1 - path[:, 0]), np.minimum(path[:, 1], h - 1 - path[:, 1]))
        if float(np.mean(edge_d)) < 0.07 * w:
            continue                                            # loopt langs de kaartrand: glans/rand, geen vouw
        # een vouw ligt OP een vlak van de print; een printrand (kader, tekstvak) scheidt twee verschillende vlakken
        nrm = np.array([-u[1], u[0]])
        asym = 0.0
        for dd in (5, 9, 14, 20):                              # ook een printrand die er vlak naast loopt
            side = []
            for sgn in (1, -1):
                q = path + sgn * dd * nrm
                side.append(Lref[np.clip(q[:, 1].astype(int), 0, h - 1), np.clip(q[:, 0].astype(int), 0, w - 1)])
            asym = max(asym, float(np.median(np.abs(side[0] - side[1]))))
        if debug:
            print("    asym %.2f" % asym)
        if asym > getattr(C, "DIFF_CREASE_MAX_ASYM", 0.42):
            continue
        # kaarsrechte lijn exact langs de kaartas = printrand (kader, zilveren vlak); een vouw golft altijd een beetje
        if min(abs(float(u[0])), abs(float(u[1]))) < 0.02:
            offs = np.arange(-6, 7)
            prof = np.stack([lr[np.clip((path[:, 1] + o * nrm[1]).astype(int), 0, h - 1),
                                np.clip((path[:, 0] + o * nrm[0]).astype(int), 0, w - 1)] for o in offs], 1)
            ridge = offs[np.argmax(cv2.GaussianBlur(prof, (1, 0), 5) if len(prof) > 1 else prof, axis=1)]
            if float(np.std(ridge)) < 2.0:
                if debug:
                    print("    kaarsrecht langs de kaartas")
                continue
        # loopt de lijn evenwijdig langs een sterke printrand (kader, balk)? dan is het uitlijnrest, geen vouw
        near = np.max([E[np.clip((path[:, 1] + dd * nrm_[1]).astype(int), 0, h - 1),
                         np.clip((path[:, 0] + dd * nrm_[0]).astype(int), 0, w - 1)] for dd in range(-10, 11, 2)], axis=0)
        if float(np.median(near)) > e_edge:
            if debug:
                print("    langs printrand")
            continue
        band = np.zeros((h, w), np.uint8)
        cv2.polylines(band, [path.astype(np.int32).reshape(-1, 1, 2)], False, 255, 5)
        if _line_in_print(S_ref, s_med, band, valid, strong_check=False)[0]:
            continue                                            # de print heeft hier zelf een lijn/rand
        score = float(np.median(lr[yi, xi]))
        canvas = np.zeros((h, w), np.uint8)
        cv2.polylines(canvas, [path.astype(np.int32).reshape(-1, 1, 2)], False, 255, 7)
        cc, _ = cv2.findContours(canvas, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cx, cy = path.mean(axis=0)
        creases.append({"score": score * L, "asym": round(asym, 3), "contour": max(cc, key=cv2.contourArea), "path": path, "kind": "kreuk",
                        "length_mm": L / C.PX_PER_MM, "long_side": L, "center": (float(cx), float(cy)),
                        "area_px": L * 3, "area_mm2": L * 3 / C.PX_PER_MM ** 2, "bron": "databank"})
    # dubbels (stukken van dezelfde vouw) weg: sterkste eerst, de rest alleen als ze ergens anders liggen
    kept = []
    for k in sorted(creases, key=lambda k: -k["score"]):
        band = np.zeros((h, w), np.uint8)
        for o in kept:
            cv2.polylines(band, [o["path"].astype(np.int32).reshape(-1, 1, 2)], False, 255, 61)
        xi = np.clip(k["path"][:, 0].astype(int), 0, w - 1)
        yi = np.clip(k["path"][:, 1].astype(int), 0, h - 1)
        if float((band[yi, xi] > 0).mean()) < 0.5:
            kept.append(k)
    creases = kept
    cz = np.zeros((h, w), np.uint8)
    for k in creases:
        cv2.polylines(cz, [k["path"].astype(np.int32).reshape(-1, 1, 2)], False, 255, 25)

    # ---- deuken: compacte plekjes in 'some' (niet op een stip/ster van de print zelf)
    B = _blob_map(ref)
    bmed = float(np.median(B[valid])) + 1e-6
    yy, xx = np.mgrid[0:h, 0:w]
    dents = []
    dthr = getattr(C, "DIFF_DENT_THR", 7.0)
    grow = ((zs > dthr * 0.5) & v_in).astype(np.uint8)
    seed = (zs > dthr) & v_in
    n, lab, st, cen = cv2.connectedComponentsWithStats(grow, connectivity=8)
    for i in np.unique(lab[seed]):
        if i == 0:
            continue
        comp = lab == i
        if (excl & comp).mean() > 0 or (cz[comp] > 0).mean() > 0.3:
            continue
        if excl_wide is not None and excl_wide[int(cen[i][1]), int(cen[i][0])]:
            continue                                           # midden op een al gevonden kras/kreuk: hoort daarbij
        cs, _ = cv2.findContours(comp.astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        c = max(cs, key=cv2.contourArea)
        (_, _), (a, b), _ = cv2.minAreaRect(c)
        lo_, sh = max(a, b), max(min(a, b), 1.0)
        if lo_ < getattr(C, "DIFF_DENT_MIN", 8) or lo_ > getattr(C, "DIFF_DENT_MAX", 60) or lo_ / sh > 3.5:
            continue
        dist = np.hypot(xx - cen[i][0], yy - cen[i][1])
        r = max(6.0, lo_ / 2)
        disk, ring = (dist <= r) & valid, (dist > r + 5) & (dist <= r + 25) & valid
        if disk.any() and ring.any() and B[disk].max() / (np.median(B[ring]) + 1e-6) >= C.VAL_BLOB_RATIO \
                and B[disk].max() >= C.VAL_BLOB_ABS * bmed:
            continue                                           # de print heeft hier zelf een stip
        area = float(comp.sum())
        dents.append({"contour": c, "area_px": area, "area_mm2": area / C.PX_PER_MM ** 2,
                      "center": (float(cen[i][0]), float(cen[i][1])), "long_side": float(lo_), "kind": "deuk",
                      "score": float(zs[comp].max()), "bron": "databank"})

    # ---- markeringen: plekjes/streepjes die in de MEESTE opnames anders zijn dan de print (deukje met witte
    #      rand, ingedrukt kruisje). Zonder databank lijken die op print, omdat ze overal zichtbaar zijn.
    marks = []
    z50 = _z(cv2.GaussianBlur(np.percentile(R, 50, axis=0), (0, 0), 1.0), v_in) * wgt / holo
    mthr = getattr(C, "DIFF_MARK_THR", 4.5)
    taken = excl | (cz > 0) | (cv2.dilate(_mask_of(dents, h, w), np.ones((15, 15), np.uint8)) > 0)
    grow = ((z50 > mthr * 0.45) & v_in).astype(np.uint8)
    grow = cv2.morphologyEx(grow, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    seed = (z50 > mthr) & v_in
    n, lab, st, cen = cv2.connectedComponentsWithStats(grow, connectivity=8)
    for i in np.unique(lab[seed]):
        if i == 0:
            continue
        comp = lab == i
        if (taken & comp).mean() > 0.2:
            continue
        cs, _ = cv2.findContours(comp.astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        c = max(cs, key=cv2.contourArea)
        (_, _), (a, b2), _ = cv2.minAreaRect(c)
        lo_, sh = max(a, b2), max(min(a, b2), 1.0)
        if lo_ < getattr(C, "DIFF_MARK_MIN", 20) or lo_ > 0.4 * w:
            continue
        on_known = (excl_wide is not None and excl_wide[int(cen[i][1]), int(cen[i][0])]) or cz[int(cen[i][1]), int(cen[i][0])] > 0
        ys_, xs_ = np.nonzero(comp)
        ed = np.minimum(np.minimum(xs_, w - 1 - xs_), np.minimum(ys_, h - 1 - ys_))
        if lo_ / sh >= 3 and float(np.median(ed)) < 0.07 * w:
            continue                                           # streep langs de kaartrand: glans/printrand, geen schade
        band = (comp.astype(np.uint8) * 255)
        if _is_frame_line(c, max_angle_deg=3.0, max_dev_px=3.0, min_len=40):
            continue                                            # kaarsrecht horizontaal/verticaal: rand van een balk/kader
        if _line_in_print(S_ref, s_med, band, valid)[0]:
            continue                                            # gedrukte lijn/rand (icoon, letter, kader)
        if float(np.median(E[cv2.dilate(band, np.ones((7, 7), np.uint8)) > 0])) > e_mark:
            continue                                            # ligt op een (zachte) printrand: schaduw, omtrek
        dist = np.hypot(xx - cen[i][0], yy - cen[i][1])
        r = max(6.0, lo_ / 2)
        disk, ring = (dist <= r) & valid, (dist > r + 5) & (dist <= r + 25) & valid
        if disk.any() and ring.any() and B[disk].max() / (np.median(B[ring]) + 1e-6) >= C.VAL_BLOB_RATIO \
                and B[disk].max() >= C.VAL_BLOB_ABS * bmed and lo_ / sh < 3:
            continue                                            # gedrukte stip/cirkel
        kind = "kras" if lo_ / sh >= 3 and lo_ >= 40 else "deuk"
        if kind == "kras":
            # gebogen streep (halve maan) = indruk/deukje, geen kras: krassen zijn (bijna) recht
            pp = np.column_stack(np.nonzero(comp)[::-1]).astype(np.float32)
            vx, vy, x0, y0 = cv2.fitLine(pp.reshape(-1, 1, 2), cv2.DIST_L2, 0, 0.01, 0.01).ravel()
            dev = np.abs((pp[:, 0] - x0) * vy - (pp[:, 1] - y0) * vx)
            if float(np.percentile(dev, 95)) > 0.08 * lo_:
                kind = "deuk"
                if comp.sum() / max(lo_, 1) > getattr(C, "DIFF_MARK_MAX_WIDTH", 8):
                    continue                                    # brede vlek (schaduw/kleurverschil), geen indruk
        elif float(z50[comp].max()) < getattr(C, "DIFF_MARK_DENT_THR", 7.5):
            continue                                            # los plekje: strengere drempel (print/glans)
        if on_known and kind == "deuk":
            continue                                           # plekje midden op een al gevonden kras/kreuk: hoort daarbij
        area = float(comp.sum())
        marks.append({"contour": c, "area_px": area, "area_mm2": area / C.PX_PER_MM ** 2, "kind": kind,
                      "center": (float(cen[i][0]), float(cen[i][1])), "long_side": float(lo_),
                      "score": float(z50[comp].max()), "bron": "databank"})

    # ---- witte rand: buitenste strook lichter dan de print, in de meeste opnames
    white = _white_vs_print(cards, ref, valid) if white else np.zeros((h, w), np.uint8)
    log(f"  Databankvergelijking: {len(creases)} kreuk(en), {len(dents) + sum(m['kind'] == 'deuk' for m in marks)} deuk(en), "
        f"{sum(m['kind'] == 'kras' for m in marks)} kras(sen), "
        f"{int((white > 0).sum())} px witte rand extra")
    return {"creases": creases, "dents": dents + [m for m in marks if m["kind"] == "deuk"],
            "scratches": [m["contour"] for m in marks if m["kind"] == "kras"],
            "white_mask": white, "zm": zm, "zs": zs, "line": lr}


def _mask_of(items, h, w):
    m = np.zeros((h, w), np.uint8)
    for d in items:
        cv2.drawContours(m, [d["contour"]], -1, 255, -1)
    return m


def _white_vs_print(cards, ref, valid):
    """Witte slijtage aan de kaartrand: in de buitenste strook duidelijk lichter (en minder verzadigd) dan de print.
    Mediaan over de opnames: een glimp van een LED telt niet."""
    h, w = ref.shape[:2]
    zone = _border_zone(h, w, getattr(C, "DIFF_WHITE_ZONE", 0.02)) > 0
    zone_edge = zone.copy()
    zone &= cv2.erode(valid.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    rv0 = cv2.cvtColor(ref, cv2.COLOR_BGR2HSV)[..., 2]
    zone_edge &= rv0 > 40                              # voor inkepingen: tot aan de kaartrand zelf
    zone &= cv2.erode((rv0 > 40).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0   # alleen waar de print kaart is
    if zone.sum() < 100:
        return np.zeros((h, w), np.uint8)
    se = np.ones((5, 5), np.uint8)
    rv = cv2.cvtColor(ref, cv2.COLOR_BGR2HSV)[..., 2].astype(np.float32)
    votes = np.zeros((h, w), np.float32)
    dark_votes = np.zeros((h, w), np.float32)
    votes_loc = np.zeros((h, w), np.float32)
    sides = _side_masks(h, w, getattr(C, "DIFF_WHITE_ZONE", 0.02))
    horiz = (sides["top"] > 0) | (sides["bottom"] > 0)
    ref_loc = np.where(horiz, cv2.blur(rv, (121, 1)), cv2.blur(rv, (1, 121)))
    ref_flat = (rv - ref_loc) < 15
    for c in cards:
        hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV)
        cv_ = hsv[..., 2].astype(np.float32)
        whiteish = hsv[..., 1] < getattr(C, "DIFF_WHITE_SAT_MAX", 60)       # slijtage is wit/grijs, niet gekleurd
        # helderheid van de print afbeelden op deze opname (kwantielen in de randstrook)
        qs = np.arange(10, 91, 10)
        a, b = np.percentile(rv[zone], qs), np.percentile(cv_[zone], qs)
        k, o = np.polyfit(a, b, 1) if np.ptp(a) > 5 else (1.0, float(np.median(b - a)))
        exp = cv2.dilate(rv * k + o, se)                    # 2 px uitlijntolerantie
        # glans op een (zilveren) rand is breed en loopt langs de hele zijde; slijtage is een plaatselijk plekje.
        # Daarom: verschil met de print min het plaatselijke gemiddelde verschil (venster van ~5 mm)
        diff = cv_ - exp
        base = cv2.medianBlur(np.clip(diff + 128, 0, 255).astype(np.uint8), 61).astype(np.float32) - 128
        votes += ((diff - np.maximum(base, 0) > getattr(C, "DIFF_WHITE_DV", 30)) & whiteish).astype(np.float32)
        # matte witte slijtage blijft licht in opnames waarin de glanzende (zilveren) rand donker is:
        # plaatselijk lichter dan de rand ernaast, terwijl de print daar geen lichter plekje heeft
        # plaatselijk niveau LANGS de rand (niet dwars: daar ligt de plaat en het binnenste van de kaart)
        loc = np.where(horiz, cv2.blur(cv_, (121, 1)), cv2.blur(cv_, (1, 121)))
        votes_loc += ((cv_ - loc > getattr(C, "DIFF_WHITE_DV", 30)) & whiteish & ref_flat).astype(np.float32)
        # inkeping/scheur in de rand: daar is de (donkere) plaat te zien waar de print kaart is
        exp_c = rv * k + o
        dark_votes += ((cv_ < 0.45 * exp_c) & (exp_c > 60)).astype(np.float32)
    need = max(2, int(np.ceil(getattr(C, "DIFF_WHITE_FRAC", 0.6) * len(cards))))
    need_loc = max(2, int(np.ceil(getattr(C, "DIFF_WHITE_LOC_FRAC", 0.5) * len(cards))))
    # alleen aaneengesloten plekken (geen glinsterende spikkeltjes van een folie-/zilverrand)
    loc_m = cv2.morphologyEx(((votes_loc >= need_loc) & zone).astype(np.uint8), cv2.MORPH_OPEN, np.ones((4, 4), np.uint8)) > 0
    wm = (((votes >= need) & zone) | loc_m | ((dark_votes >= need) & zone_edge)).astype(np.uint8) * 255
    wm = cv2.morphologyEx(wm, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(wm, connectivity=8)
    out = np.zeros_like(wm)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] >= C.WHITE_MIN_AREA:
            out[lab == i] = 255
    return out


def debug_view(card, res):
    """Verschilbeeld voor debug/: links score 'in veel opnames' (kreuken), rechts 'in enkele' (deuken)."""
    def heat(z, vmax):
        return cv2.applyColorMap(np.clip(z / vmax * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    a = heat(res["line"], getattr(C, "DIFF_CREASE_THR", 2.5) * 1.5)
    b = heat(res["zs"], getattr(C, "DIFF_DENT_THR", 7.0) * 1.5)
    for k in res["creases"]:
        cv2.polylines(a, [k["path"].astype(np.int32).reshape(-1, 1, 2)], False, (255, 0, 255), 2)
    for d in res["dents"]:
        cv2.circle(b, (int(d["center"][0]), int(d["center"][1])), int(max(14, d["long_side"])), (255, 255, 0), 2)
    wm = res["white_mask"] > 0
    a[wm] = (0, 255, 0)
    cv2.putText(a, "verschil met databank: lijnen (kreuk)", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    cv2.putText(b, "verschil met databank: plekjes (deuk)", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    return np.hstack([a, b])
