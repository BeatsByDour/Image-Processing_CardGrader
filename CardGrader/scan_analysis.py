"""Analyse van een rig-scan (map met meta.json en opnames): centrering, witte randen, krassen en deuken."""
import json
import os

import cv2
import numpy as np

import config as C
import preprocessing as P
from alignment import align_to_reference
from centering import compute_centering, draw_centering
from dents import detect_dents
from edges import detect_white_edges, detect_white_edges_multi, draw_white_edges
from report import build_report, build_summary_image, save_report
from scratches import detect_scratches_stack, detect_scratches_variation, detect_creases, draw_scratches, _axis as _scr_axis
from dents import slope_map, _highpass

DENT_COLOR = {"deuk": (255, 200, 0), "kreuk": (255, 0, 255)}


def _draw_overlay(card, scratches, dents, white_mask=None):
    out = card.copy()
    if white_mask is not None and white_mask.any():
        cs_, _ = cv2.findContours(white_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cs_:
            x, y, w_, h_ = cv2.boundingRect(c)
            cv2.rectangle(out, (x - 4, y - 4), (x + w_ + 4, y + h_ + 4), (0, 165, 255), 2)
        x, y, _, hh = cv2.boundingRect(np.vstack(cs_))
        cv2.putText(out, "whitening", (max(0, x - 110), min(out.shape[0] - 5, y + hh + 25)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2, cv2.LINE_AA)
    if scratches:
        kept = np.zeros(card.shape[:2], np.uint8)
        cv2.drawContours(kept, scratches, -1, 255, -1)
        ov = out.copy()
        ov[kept > 0] = (0, 0, 255)
        out = cv2.addWeighted(ov, 0.5, out, 0.5, 0)
        cv2.drawContours(out, scratches, -1, (0, 0, 255), 2)
    for d in dents or []:
        col = DENT_COLOR[d["kind"]]
        cv2.drawContours(out, [d["contour"]], -1, col, 2)
        x, y = int(d["center"][0]), int(d["center"][1])
        cv2.putText(out, d["kind"], (x + 12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(out, d["kind"], (x + 12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 1, cv2.LINE_AA)
    return out


def _scratch_view(sinfo, scratches, creases):
    """Krasbeeld: helderheid = hoe sterk een dunne lijn per opname verandert (variatie), met de gevonden
    krassen (rood) en kreuken (paars) erover. Ook in de bol zichtbaar (geen ruisnormalisatie)."""
    v = sinfo["variation"]
    g = np.clip(v / (np.percentile(v, 99.5) + 1e-6) * 255, 0, 255).astype(np.uint8)
    out = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
    cv2.drawContours(out, scratches, -1, (0, 0, 255), 1)
    for k in creases:
        cv2.polylines(out, [k["path"].astype(np.int32).reshape(-1, 1, 2)], False, (255, 0, 255), 1)
    cv2.putText(out, "variatie (licht = verandert per hoek)", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)
    return out


def _dent_view(card, led_cards, dents):
    """Deukbeeld: hellingsbeeld links/rechts-LED (grijs = vlak, licht/donker = helling naar links/rechts),
    ongeldige pixels (te donker/verzadigd) gedimd, gevonden deuken in cyaan."""
    if "left" in led_cards and "right" in led_cards:
        s, valid = slope_map(led_cards["left"], led_cards["right"])
    else:
        s, valid = slope_map(led_cards["top"], led_cards["bottom"])
    hp = _highpass(s, valid)
    sc = np.percentile(np.abs(hp[valid]), 98) + 1e-6 if valid.any() else 1.0
    g = np.clip(hp / sc * 110 + 128, 0, 255).astype(np.uint8)
    out = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
    out[~valid] = (40, 40, 40)
    for d in dents or []:
        cv2.drawContours(out, [d["contour"]], -1, (255, 255, 0), 2)
    cv2.putText(out, "helling L/R (grijs = vlak)", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)
    return out


def _heat(a, vmax):
    return cv2.applyColorMap(np.clip(a / vmax * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)


def _trace_crease(d, z, band=40, max_step=1):
    """Legt een kreuk op de echte lijn met dynamisch programmeren: het pad (1 punt per kolom, max 1 px
    verspringen per kolom) met de hoogste totale lijnscore binnen +-band px rond de gevonden kreuk, over de
    hele kaartbreedte. Daarna worden de uiteinden zonder steun weggeknipt."""
    pts = d["contour"].reshape(-1, 2).astype(np.float32)
    vx, vy, x0, y0 = cv2.fitLine(pts.reshape(-1, 1, 2), cv2.DIST_L2, 0, 0.01, 0.01).ravel()
    horiz = abs(vx) >= abs(vy)
    Z = cv2.GaussianBlur(z.astype(np.float32), (0, 0), 1.2)
    if not horiz:
        Z = Z.T
        vx, vy, x0, y0 = vy, vx, y0, x0
    H, W = Z.shape
    cols = np.arange(W)
    center = y0 + (cols - x0) * vy / vx
    offs = np.arange(-band, band + 1)
    rows = np.clip(np.round(center[:, None] + offs[None, :]).astype(int), 0, H - 1)   # (W, 2band+1)
    S = np.clip(Z[rows, cols[:, None]], -2, None)       # score per kolom/offset
    S = np.minimum(S, C.VAR_SCORE_THR * 2)               # sterretjes mogen het pad niet wegtrekken
    acc = S[0].copy()
    back = np.zeros(S.shape, np.int16)
    K = len(offs)
    for c in range(1, W):
        prev = np.full((2 * max_step + 1, K), -1e9, np.float32)
        for i, sh in enumerate(range(-max_step, max_step + 1)):
            lo, hi = max(0, sh), K + min(0, sh)
            prev[i, lo:hi] = acc[lo - sh:hi - sh] - 0.6 * abs(sh)    # verspringen kost iets: recht pad
        k = np.argmax(prev, 0)
        acc = prev[k, np.arange(K)] + S[c]
        back[c] = k - max_step
    path = np.zeros(W, int)
    path[-1] = int(np.argmax(acc))
    for c in range(W - 1, 0, -1):
        path[c - 1] = path[c] - back[c, path[c]]
    ys = rows[cols, path].astype(np.float32)
    zp = Z[ys.astype(int), cols]
    # steun: glijdend gemiddelde van de score langs het pad; uiteinden zonder steun weg
    win = 31
    sup = np.convolve(zp, np.ones(win) / win, mode="same")
    ok = np.where(sup >= C.VAR_SCORE_THR * C.VAR_TRACE_FRAC)[0]
    if len(ok) < 30:
        return
    lo, hi = int(ok.min()), int(ok.max())
    if lo < 0.06 * W:
        lo = 0
    if hi > 0.94 * W:
        hi = W - 1
    xs = cols[lo:hi + 1].astype(np.float32)
    ys = cv2.GaussianBlur(ys[lo:hi + 1].reshape(-1, 1), (1, 0), 6).ravel()
    path = np.stack([xs, ys], 1) if horiz else np.stack([ys, xs], 1)
    h, w = z.shape
    canvas = np.zeros((h, w), np.uint8)
    cv2.polylines(canvas, [path.astype(np.int32).reshape(-1, 1, 2)], False, 255, 7)
    cnts, _ = cv2.findContours(canvas, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    d["contour"] = max(cnts, key=cv2.contourArea)
    d["center"] = (float(path[:, 0].mean()), float(path[:, 1].mean()))
    L = float(np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1)))
    d["long_side"] = L
    d["length_mm"] = L / C.PX_PER_MM


def analyze_scan(scan_dir, out_prefix=None, verbose=True):
    log = print if verbose else (lambda *a, **k: None)
    with open(os.path.join(scan_dir, "meta.json"), encoding="utf-8") as f:
        meta = json.load(f)
    frames = meta["frames"]
    prefix = out_prefix or os.path.basename(os.path.normpath(scan_dir))
    warnings = []
    log(f"\n--- Scan analyseren: {scan_dir} ({len(frames)} opnames) ---")

    # ---------- referentie: kaart bij kantelhoek 0 onder diffuus licht ----------
    ref = next((e for e in frames if e["kind"] == "ref"), None)
    if ref is None:
        raise RuntimeError("meta.json bevat geen referentieopname (kind='ref')")
    ref_path = os.path.join(scan_dir, ref["file"])
    ref_img = cv2.imread(ref_path)
    # camera 90 graden gedraaid? (oude scans: automatisch; nieuwe scans zijn al rechtgezet bij het opnemen)
    rot = "none" if meta.get("rotation_applied") else P.camera_rotation_for(ref_img)
    if rot != "none":
        ref_img = P.rotate_frame(ref_img, rot)
        import tempfile
        ref_path = os.path.join(tempfile.gettempdir(), f"cardgrader_rot_{os.getpid()}_{ref['file']}")
        cv2.imwrite(ref_path, ref_img)
    card_ref, corners_ref = P.normalize_card(ref_path)
    flat = P.LAST_INFO.get("flatness", 0.0)
    flat_ok = flat <= C.FLATNESS_WARN
    if not flat_ok:
        warnings.append(f"kaart lijkt niet plat (randafwijking {flat * 100:.2f}% van de breedte)")
    light_bg, _ = P.background_is_light(ref_img, corners_ref)
    if light_bg:
        warnings.append("lichte achtergrond: witte-randscore onbetrouwbaar")

    centering = compute_centering(card_ref)
    white_mask, white_per_side, white_boxes = detect_white_edges(card_ref)
    log("  Centrering:", centering)
    log("  Witte randen:", white_per_side)

    # ---------- overige opnames warpen en uitlijnen ----------
    solved = {0.0: corners_ref}
    stack, led_cards, used_tilts, used_leds = [card_ref], {}, [0.0], []
    others = [e for e in frames if e is not ref]
    others.sort(key=lambda e: (abs(e.get("tilt", 0.0)), e["kind"] != "tilt"))   # eerst kanteling, van klein naar groot
    for e in others:
        if e["kind"] == "led" and abs(e.get("tilt", 0.0)) > 1e-6:
            continue            # LED bij kanteling: (nog) niet gebruikt in de analyse -> niet uitlijnen (tijdwinst)
        path = os.path.join(scan_dir, e["file"])
        img = cv2.imread(path)
        if img is not None and rot != "none":
            img = P.rotate_frame(img, rot)
        if img is None:
            warnings.append(f"{e['file']} niet te lezen; overgeslagen")
            continue
        if abs(e.get("tilt", 0.0)) < 1e-6:
            corners = corners_ref                       # zelfde stand van de plaat -> exact dezelfde hoekpunten
        else:
            # 1) beeldkenmerken (SIFT) binnen de kaart: referentie -> gekantelde opname is een homografie.
            #    Werkt ook met strijklicht, holo en slecht zichtbare kaartranden.
            if e["tilt"] in solved:
                corners = solved[e["tilt"]]             # zelfde kanteling (andere LED): plaat stond identiek
            else:
                corners, n_inl = P.corners_by_homography(ref_img, corners_ref, img)
            if corners is None:
                nearest = min(solved, key=lambda t: abs(t - e["tilt"]))
                corners, _ = P.corners_from_prior(img, solved[nearest])
            if corners is None:
                warnings.append(f"kaart niet gevonden in {e['file']}; overgeslagen")
                continue
            solved[e["tilt"]] = corners
        card = P.warp_card(img, corners)
        card, info = align_to_reference(card_ref, card)
        if not info["ok"]:
            warnings.append(f"uitlijning mislukt voor {e['file']} (verschuiving {info['dx']:.1f},{info['dy']:.1f} px, "
                            f"cc={info['cc']:.2f}); overgeslagen")
            continue
        if e["kind"] == "tilt":
            stack.append(card)
            used_tilts.append(float(e["tilt"]))
        elif abs(e.get("tilt", 0.0)) > 1e-6:
            continue                            # LED bij een kanteling: verlaagt de krasscore (holo varieert te sterk)
        else:
            led_cards[e["led"]] = card

    # ---------- witte randen over alle opnames (LED-glans eruit, echte slijtage blijft) ----------
    wcards = stack + [c for c in led_cards.values()]
    if len(wcards) >= 3:
        white_mask, white_per_side, white_boxes = detect_white_edges_multi(wcards)
        log("  Witte randen (meerdere opnames):", white_per_side)

    # ---------- LED-opnames controleren: ze moeten echt verschillende belichting geven ----------
    def _lum(c):
        return cv2.GaussianBlur(cv2.cvtColor(c, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 8)[100:-100, 100:-100]

    def _differs(a, b):
        A, B = _lum(a), _lum(b)
        return float(np.abs(A - B).mean() / ((A.mean() + B.mean()) / 2 + 1e-6)) >= C.LED_MIN_DIFFERENCE

    if led_cards and not C.LEDS_PRESENT:
        warnings.append("LEDS_PRESENT = False in config.py: LED-opnames genegeerd")
        led_cards = {}
    for a, b in (("left", "right"), ("top", "bottom")):
        if a in led_cards and b in led_cards and not _differs(led_cards[a], led_cards[b]):
            warnings.append(f"LED's {a}/{b} geven geen verschillend licht (niet aangesloten of te zwak): genegeerd")
            led_cards.pop(a)
            led_cards.pop(b)
    used_leds = list(led_cards)
    if C.SCRATCH_USE_LED_FRAMES:
        stack.extend(led_cards.values())

    # ---------- krassen (meerhoeken) ----------
    scratches, smask, sinfo, scratches_skipped = [], None, None, True
    if len(stack) >= 3:
        if getattr(C, "SCRATCH_METHOD", "variation") == "variation":
            scratches, smask, sinfo = detect_scratches_variation(stack)
        else:
            scratches, smask, sinfo = detect_scratches_stack(stack)
        scratches_skipped = False
        log(f"  Krassen (meerhoeken, {len(stack)} opnames): {len(scratches)}")
    else:
        warnings.append(f"te weinig opnames voor krasdetectie ({len(stack)}; minimaal 3)")

    # ---------- deuken ----------
    dents, dscore = None, None
    has_pair = ("left" in led_cards and "right" in led_cards) or ("top" in led_cards and "bottom" in led_cards)
    if has_pair:
        dents, dscore = detect_dents(led_cards)
        log(f"  Deuken/kreuken: {len(dents)}")
    else:
        warnings.append("geen tegenoverliggend LED-paar beschikbaar: deuken niet gemeten")

    # ---------- kreuken (vouwen): lange lijn tot aan de kaartrand ----------
    creases = []
    if sinfo is not None and "crease_score" in sinfo:
        creases = detect_creases(sinfo)
        pairs = [(x, y) for x, y in (("left", "right"), ("top", "bottom")) if x in led_cards and y in led_cards]
        if pairs and creases:
            # een vouw kantelt het oppervlak: in minstens een LED-hellingsbeeld (L/R of B/O) moet de lijn duidelijk
            # sterker zijn dan de achtergrond. Gedrukte lijnen (balken, kaders) zijn vlak -> weg.
            maps = []
            for x, y in pairs:
                sl, sv = slope_map(led_cards[x], led_cards[y])
                hp = sl - cv2.GaussianBlur(sl, (0, 0), 8)
                hp[~sv] = 0
                maps.append((hp, sv, float(np.median(np.abs(hp[sv]))) + 1e-9 if sv.any() else 1.0))
            kept = []
            for k in creases:
                p = k["path"].astype(int)
                best, measured = 0.0, False
                for hp, sv, bg in maps:
                    hh, ww = hp.shape
                    xs = np.clip(p[:, 0], 0, ww - 1)
                    on = np.max([np.abs(hp[np.clip(p[:, 1] + o, 0, hh - 1), xs]) for o in range(-3, 4)], 0)
                    ok = np.max([sv[np.clip(p[:, 1] + o, 0, hh - 1), xs] for o in range(-3, 4)], 0) > 0
                    if ok.mean() >= 0.25:            # genoeg meetbare punten langs de lijn
                        measured = True
                        best = max(best, float(np.median(on[ok]) / bg))
                k["slope_ratio"] = best
                if not measured or best >= C.CREASE_MIN_SLOPE:
                    kept.append(k)
            creases = kept
        log(f"  Kreuken: {len(creases)}")
    if dents is not None:
        # kreuken komen uit de lijnzoeker; deukjes OP een kreuk zijn die kreuk
        cz = np.zeros(card_ref.shape[:2], np.uint8)
        for k in creases:
            cv2.drawContours(cz, [k["contour"]], -1, 255, -1)
        cz = cv2.dilate(cz, np.ones((41, 41), np.uint8))
        dents = [d for d in dents if d["kind"] == "deuk"
                 and cz[int(min(max(d["center"][1], 0), cz.shape[0] - 1)), int(min(max(d["center"][0], 0), cz.shape[1] - 1))] == 0]
    # een 'kras' die op (of strak evenwijdig naast) een kreuk ligt, hoort bij die kreuk
    if creases and scratches:
        kept = []
        for c in scratches:
            m = np.zeros(card_ref.shape[:2], np.uint8)
            cv2.drawContours(m, [c], -1, 255, -1)
            _, _, u = _scr_axis(c)
            drop = False
            for k in creases:
                band = np.zeros_like(m)
                cv2.polylines(band, [k["path"].astype(np.int32).reshape(-1, 1, 2)], False, 255, 21)
                if cv2.countNonZero(m & band) >= 0.5 * max(cv2.countNonZero(m), 1):
                    drop = True
                    break
                kp = k["path"]
                ku = kp[-1] - kp[0]
                ku = ku / (np.linalg.norm(ku) + 1e-9)
                near = np.zeros_like(m)
                cv2.polylines(near, [kp.astype(np.int32).reshape(-1, 1, 2)], False, 255, 91)
                if abs(float(u @ ku)) > np.cos(np.deg2rad(15)) and cv2.countNonZero(m & near) >= 0.8 * cv2.countNonZero(m):
                    drop = True
                    break
            if not drop:
                kept.append(c)
        scratches = kept
    all_dents = (dents or []) + creases if (dents is not None or creases) else None

    # ---------- rapport + beelden ----------
    scan_info = {"frames_total": len(frames), "frames_used": len(stack) + (0 if C.SCRATCH_USE_LED_FRAMES else len(led_cards)),
                 "tilts": sorted(used_tilts), "leds": used_leds, "warnings": warnings}
    report = build_report(centering, white_per_side, scratches, scratches_skipped=scratches_skipped,
                          dents=all_dents, scan_info=scan_info)
    report["white_edges"]["reliable"] = not light_bg
    report["geometry"] = {"flatness_pct": round(flat * 100, 2), "flat_ok": bool(flat_ok)}
    save_report(report, prefix=prefix)

    os.makedirs("debug", exist_ok=True)
    centering_img = draw_centering(card_ref, centering)
    white_img = draw_white_edges(card_ref, white_mask, white_boxes)
    overlay = _draw_overlay(card_ref, scratches, all_dents, white_mask)
    cv2.imwrite(f"debug/{prefix}_card.jpg", card_ref)
    cv2.imwrite(f"debug/{prefix}_defects.jpg", overlay)
    cv2.imwrite(f"debug/{prefix}_summary.jpg", build_summary_image(card_ref, centering_img, white_img, overlay))
    if sinfo is not None:
        cv2.imwrite(f"debug/{prefix}_scratch_score.png", _scratch_view(sinfo, scratches, creases))
    if dscore is not None:
        cv2.imwrite(f"debug/{prefix}_dent_score.png", _dent_view(card_ref, led_cards, dents))

    for w in warnings:
        log("  !", w)
    log(f"  Totaalscore: {report['overall_0_10']}/10  " + str({k: v for k, v in report['scores_0_10'].items()}))
    return report
