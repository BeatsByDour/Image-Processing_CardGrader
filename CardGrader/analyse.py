"""
Analyse van een rig-scan (map met meta.json en opnames) en het rapport: centrering, witte randen, krassen,
kreuken en deuken, gecontroleerd tegen de databankkaart. Schrijft reports/<scan>_report.json/.txt en debugbeelden.
"""
import json
import os

import cv2
import numpy as np

import databank as DB
import kaart as K
from kaart import align_to_reference
from randen import (compute_centering, detect_white_edges, detect_white_edges_multi, draw_centering,
                    draw_white_edges, _side_masks)
from schade import detect_creases, detect_dents_blob, detect_scratches_variation, _axis as _scr_axis


import config as C
from config import (
    CARD_H,
    CARD_W,
    PX_PER_MM,
    REPORT_DIR,
)


DENT_COLOR = {"deuk": (255, 200, 0), "kreuk": (255, 0, 255)}


# --------------------------------------------------------------------------------------------------------------
# Scan analyseren
# --------------------------------------------------------------------------------------------------------------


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


def _dent_blob_view(card, Z, dents):
    """Deukbeeld (nieuw): licht = plekje dat onder sommige licht-/kanteljhoeken anders oplicht dan de print
    (eenheden lokale ruis, vol wit = 1.5x de deukdrempel), over een gedimde kaart. Deuken in cyaan omcirkeld."""
    thr = C.DENT_BLOB_THR
    heat = _heat(np.clip(Z, 0, None), thr * 1.5)
    base = cv2.cvtColor(cv2.cvtColor(card, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    a = np.clip(Z / thr, 0, 1)[..., None] * 0.85
    out = (base * (0.35 * (1 - a)) + heat * (a + 0.15)).clip(0, 255).astype(np.uint8)
    for d in dents or []:
        x, y = int(d["center"][0]), int(d["center"][1])
        r = int(max(18, d["long_side"] * 0.7))
        cv2.circle(out, (x, y), r, (255, 255, 0), 2)
        cv2.putText(out, f"deuk {d.get('score', 0):.0f}", (x + r + 4, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 1, cv2.LINE_AA)
    cv2.putText(out, "deukfilter: plekjes die per hoek anders oplichten dan de print", (10, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)
    return out


def _heat(a, vmax):
    return cv2.applyColorMap(np.clip(a / vmax * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)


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
    if ref_img is None:
        raise RuntimeError(f"{ref_path} niet te lezen")
    try:
        card_ref, corners_ref = K.normalize_card(ref_img)
    except RuntimeError:
        # randzoeker twijfelt: met een redelijke detectie toch doorgaan; de databankkaart stelt de rand daarna bij
        pts, conf, _ = K.find_corners(ref_img)
        if conf < 0.55:
            raise
        corners_ref = K.order_corners(pts)
        card_ref = K.warp_card(ref_img, corners_ref)
        warnings.append(f"kaartrand onzeker gevonden (zekerheid {conf:.2f}); controleer de centrering")
    flat = K.LAST_INFO.get("flatness", 0.0)
    flat_ok = flat <= C.FLATNESS_WARN
    if not flat_ok:
        warnings.append(f"kaart lijkt niet plat (randafwijking {flat * 100:.2f}% van de breedte)")

    # fijne-detailcontrole: verhouding hoogfrequent (halftoonraster, fijne krasjes) / middenfrequent detail.
    # Daalt sterk bij onscherpte of camera-ruisonderdrukking (bv. andere CAM_FOCUS/CAM_EXPOSURE).
    _g = cv2.cvtColor(card_ref, cv2.COLOR_BGR2GRAY).astype(np.float32)[60:-60, 40:-40]
    detail = float(np.abs(_g - cv2.GaussianBlur(_g, (0, 0), 0.8)).mean() /
                   (np.abs(cv2.GaussianBlur(_g, (0, 0), 1.6) - cv2.GaussianBlur(_g, (0, 0), 3.2)).mean() + 1e-6))
    if detail < C.DETAIL_WARN:
        warnings.append(f"weinig fijn detail (scherpte-index {detail:.2f}, goed is ~1.5): kleine krasjes/deukjes "
                        "zijn dan onzichtbaar; controleer focus en belichting (CAM_FOCUS/CAM_EXPOSURE)")

    # ---------- kaart herkennen in de databank (set, nummer, naam) ----------
    ident = None
    if C.USE_DATABANK:
        try:
            ident = DB.identify(card_ref, log=log)
            log("  " + DB.summary(ident))
            if ident.get("error"):
                warnings.append(ident["error"])
            elif ident.get("found") and ident.get("confidence") == "laag":
                warnings.append("kaart herkend met lage zekerheid: controleer set/nummer in het rapport")
            elif not ident.get("found"):
                warnings.append("kaart niet in de databank gevonden: fouten niet tegen de print gecontroleerd")
            # kaartrand corrigeren met de databankkaart (randzoeker pakte soms de plaatrand)
            fix = DB.correct_corners(ref_img, corners_ref, ident)
            if fix is not None:
                corners_ref, ident["H"], moved = fix
                card_ref = K.warp_card(ref_img, corners_ref)
                log(f"  Kaartrand bijgesteld met de databankkaart (max. {moved:.0f} px verschoven)")
        except Exception as e:  # noqa: BLE001 - herkenning mag de analyse nooit laten mislukken
            warnings.append(f"kaartherkenning mislukt: {e}")
            ident = None

    centering = compute_centering(card_ref)
    white_mask, white_per_side, white_boxes = detect_white_edges(card_ref)
    log("  Centrering:", centering)
    log("  Witte randen:", white_per_side)

    # ---------- overige opnames warpen en uitlijnen ----------
    solved = {0.0: corners_ref}
    stack, led_cards, used_tilts, used_leds = [card_ref], {}, [0.0], []
    tilt_leds = []
    others = [e for e in frames if e is not ref]
    others.sort(key=lambda e: (abs(e.get("tilt", 0.0)), e["kind"] != "tilt"))   # eerst kanteling, van klein naar groot
    for e in others:
        path = os.path.join(scan_dir, e["file"])
        img = cv2.imread(path)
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
                corners, n_inl = K.corners_by_homography(ref_img, corners_ref, img)
            if corners is None:
                nearest = min(solved, key=lambda t: abs(t - e["tilt"]))
                corners, _ = K.corners_from_prior(img, solved[nearest])
            if corners is None:
                warnings.append(f"kaart niet gevonden in {e['file']}; overgeslagen")
                continue
            solved[e["tilt"]] = corners
        card = K.warp_card(img, corners)
        card, info = align_to_reference(card_ref, card)
        if not info["ok"]:
            # plaat/kaart staat na het kantelen niet meer exact op dezelfde plek: opnieuw zoeken met beeldkenmerken
            c2, _ = K.corners_by_homography(ref_img, corners_ref, img)
            if c2 is not None:
                card2, info2 = align_to_reference(card_ref, K.warp_card(img, c2))
                if info2["ok"]:
                    card, info = card2, info2
        if not info["ok"]:
            warnings.append(f"uitlijning mislukt voor {e['file']} (verschuiving {info['dx']:.1f},{info['dy']:.1f} px, "
                            f"cc={info['cc']:.2f}); overgeslagen")
            continue
        if e["kind"] == "tilt":
            stack.append(card)
            used_tilts.append(float(e["tilt"]))
        elif abs(e.get("tilt", 0.0)) > 1e-6:
            tilt_leds.append(card)              # LED bij een kanteling: extra licht-/kijkhoek voor krassen en deuken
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

    for a, b in (("left", "right"), ("top", "bottom")):
        if a in led_cards and b in led_cards and not _differs(led_cards[a], led_cards[b]):
            warnings.append(f"LED's {a}/{b} geven geen verschillend licht (niet aangesloten of te zwak): genegeerd")
            led_cards.pop(a)
            led_cards.pop(b)
    used_leds = list(led_cards)
    # te veel omgevingslicht (kap open/lamp aan): de LED's maken dan weinig verschil -> krassen/deuken onbetrouwbaar
    contr = []
    for a, b in (("left", "right"), ("top", "bottom")):
        if a in led_cards and b in led_cards:
            A_, B_ = _lum(led_cards[a]), _lum(led_cards[b])
            contr.append(float(np.abs(A_ - B_).mean() / ((A_.mean() + B_.mean()) / 2 + 1e-6)))
    ambient = bool(contr) and float(np.mean(contr)) < C.AMBIENT_MIN_LED_CONTRAST
    if ambient:
        warnings.append(f"veel omgevingslicht (LED-contrast {np.mean(contr):.2f}): kap sluiten/lamp uit en opnieuw "
                        "scannen; krassen/deuken minder betrouwbaar")
    stack.extend(led_cards.values())

    # alle uitgelijnde opnames samen (referentie, kantelingen, LED's, LED's bij kanteling)
    full = list(stack) + tilt_leds

    # ---------- krassen (meerhoeken) ----------
    scratches, smask, sinfo, scratches_skipped = [], None, None, True
    sinfo_full = None
    if len(stack) >= 3:
        use = full if len(full) >= C.VAR_DEV_MIN_FRAMES else stack
        scratches, smask, sinfo = detect_scratches_variation(use)
        if use is not stack:
            # kreuken: de vertrouwde lijnzoeker op de basisopnames (ref + kantelingen + LED's) blijft het best
            _, _, sinfo_crease = detect_scratches_variation(stack)
            sinfo_full = sinfo
            sinfo = dict(sinfo, score=sinfo_crease["score"], crease_score=sinfo_crease["crease_score"],
                         median=sinfo_crease["median"])
        scratches_skipped = False
        log(f"  Krassen (meerhoeken, {len(stack)} opnames): {len(scratches)}")
    else:
        warnings.append(f"te weinig opnames voor krasdetectie ({len(stack)}; minimaal 3)")

    # ---------- deuken ----------
    dents, dscore = None, None
    blob = len(full) >= C.DENT_BLOB_MIN_FRAMES      # deuken worden na de kreuken gezocht (die mogen geen deuk worden)
    if not blob:
        warnings.append(f"te weinig opnames voor deukdetectie ({len(full)}; minimaal {C.DENT_BLOB_MIN_FRAMES})")

    # ---------- kreuken (vouwen): lange lijn tot aan de kaartrand ----------
    creases = []
    if sinfo is not None and "crease_score" in sinfo:
        creases = detect_creases(sinfo)
        if sinfo_full is not None and creases:
            # alle opnames beschikbaar: een echte vouw verandert langs haar hele lengte per licht-/kanteljhoek
            # (sterk in de krasfilter); een gedrukte boog/rand niet.
            z = sinfo_full["score"]
            hh, ww = z.shape
            kept = []
            for k in creases:
                p = k["path"].astype(int)
                on = np.max([z[np.clip(p[:, 1] + o, 0, hh - 1), np.clip(p[:, 0], 0, ww - 1)] for o in range(-3, 4)], 0)
                k["dev_score"] = float(np.median(on))
                if k["dev_score"] >= C.CREASE_MIN_DEV:
                    kept.append(k)
            creases = kept
        log(f"  Kreuken: {len(creases)}")
    if blob:
        lm = np.zeros(card_ref.shape[:2], np.uint8)
        short = [c for c in scratches if max(cv2.minAreaRect(c)[1]) < C.DENT_SHORT_SCRATCH]
        long_ = [c for c in scratches if max(cv2.minAreaRect(c)[1]) >= C.DENT_SHORT_SCRATCH]
        if long_:
            cv2.drawContours(lm, long_, -1, 255, -1)
        for k in creases:
            cv2.polylines(lm, [k["path"].astype(np.int32).reshape(-1, 1, 2)], False, 255, 9)
        dents, dscore = detect_dents_blob(full, lm)
        # een kort 'krasje' dwars door een deuk is de rand van die deuk, geen aparte kras
        drop = set()
        for i, c in enumerate(short):
            m = cv2.dilate(cv2.drawContours(np.zeros(card_ref.shape[:2], np.uint8), [c], -1, 255, -1), np.ones((15, 15), np.uint8))
            if any(m[int(d["center"][1]), int(d["center"][0])] for d in dents):
                drop.add(i)
        if drop:
            scratches = long_ + [c for i, c in enumerate(short) if i not in drop]
        log(f"  Deuken ({len(full)} opnames): {len(dents)}")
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
    # ---------- fouten controleren tegen de databankversie (print is geen schade) ----------
    val = None
    if ident is not None and ident.get("found"):
        try:
            val = DB.validate(card_ref, ident, scratches, dents or [], creases, white_mask, log=log)
            if val["info"].get("ok"):
                scratches, creases = val["scratches"], val["creases"]
                if dents is not None:
                    dents = val["dents"]
                if val["white_per_side"] is not None:
                    white_mask, white_per_side, white_boxes = val["white_mask"], val["white_per_side"], val["white_boxes"]
                # ---- omgekeerd: wat in de scan anders is dan de print, maar nog niet gevonden werd
                if getattr(C, "USE_DB_DIFF", True) and val.get("valid") is not None:
                    ex = np.zeros(card_ref.shape[:2], np.uint8)
                    if scratches:
                        cv2.drawContours(ex, scratches, -1, 255, -1)
                    for k in creases:
                        cv2.polylines(ex, [np.asarray(k["path"]).astype(np.int32).reshape(-1, 1, 2)], False, 255, 41)
                    for d in dents or []:
                        cv2.drawContours(ex, [d["contour"]], -1, 255, -1)
                    diff = DB.find_differences(full, val["reference"], val["valid"], exclude=ex, log=log)
                    creases = creases + diff["creases"]
                    scratches = list(scratches) + diff.get("scratches", [])
                    if diff["dents"]:
                        dents = (dents or []) + diff["dents"]
                    if diff["white_mask"].any():
                        white_mask = cv2.bitwise_or(white_mask, diff["white_mask"])
                        sides = _side_masks(*white_mask.shape, C.BORDER_MARGIN)
                        white_per_side = {k: float(round(int((cv2.bitwise_and(white_mask, m) > 0).sum()) /
                                                         max(int((m > 0).sum()), 1) * 100, 3)) for k, m in sides.items()}
                        cs_, _ = cv2.findContours(white_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                        white_boxes = [cv2.boundingRect(c) for c in cs_]
                    val["info"]["extra_gevonden"] = {"kreuken": len(diff["creases"]), "deuken": len(diff["dents"]),
                                                     "krassen": len(diff.get("scratches", [])),
                                                     "witte_rand_px": int((diff["white_mask"] > 0).sum())}
                    os.makedirs("debug", exist_ok=True)
                    cv2.imwrite(f"debug/{prefix}_databank_verschil.jpg", DB.debug_view(card_ref, diff))
            else:
                warnings.append(f"databankcontrole niet gelukt ({val['info'].get('reason', '?')})")
        except Exception as e:  # noqa: BLE001
            warnings.append(f"databankcontrole mislukt: {e}")
            val = None
    all_dents = (dents or []) + creases if (dents is not None or creases) else None

    # ---------- rapport + beelden ----------
    scan_info = {"frames_total": len(frames), "frames_used": len(full), "detail_index": round(detail, 2),
                 "tilts": sorted(used_tilts), "leds": used_leds, "warnings": warnings}
    report = build_report(centering, white_per_side, scratches, scratches_skipped=scratches_skipped,
                          dents=all_dents, scan_info=scan_info)
    report["geometry"] = {"flatness_pct": round(flat * 100, 2), "flat_ok": bool(flat_ok)}
    if ident is not None:
        report["kaart"] = DB.report_entry(ident)
    if val is not None:
        report["databank_validatie"] = val["info"]
    save_report(report, prefix=prefix)

    os.makedirs("debug", exist_ok=True)
    centering_img = draw_centering(card_ref, centering)
    white_img = draw_white_edges(card_ref, white_mask, white_boxes)
    overlay = _draw_overlay(card_ref, scratches, all_dents, white_mask)
    cv2.imwrite(f"debug/{prefix}_card.jpg", card_ref)
    cv2.imwrite(f"debug/{prefix}_defects.jpg", overlay)
    cv2.imwrite(f"debug/{prefix}_summary.jpg", build_summary_image(card_ref, centering_img, white_img, overlay))
    if val is not None and val.get("reference") is not None:
        cv2.imwrite(f"debug/{prefix}_databank.jpg", DB.draw_validation(card_ref, val, scratches, all_dents))
    if sinfo is not None:
        cv2.imwrite(f"debug/{prefix}_scratch_score.png", _scratch_view(sinfo, scratches, creases))
    if dscore is not None:
        cv2.imwrite(f"debug/{prefix}_dent_score.png", _dent_blob_view(card_ref, dscore, dents))

    for w in warnings:
        log("  !", w)
    log(f"  Totaalscore: {report['overall_0_10']}/10  " + str({k: v for k, v in report['scores_0_10'].items()}))
    return report


# --------------------------------------------------------------------------------------------------------------
# Rapport
# --------------------------------------------------------------------------------------------------------------


def _centering_score(lr_ratio, tb_ratio, centering_data):
    """
    Hoe dichter bij 50/50, hoe hoger de score.
    Als de meting mislukt is (alles 0), geven we een 0.0 in plaats van een 10.0.
    """
    # Vangnet: als de detectie faalde (geen randen gevonden)
    if not centering_data.get("ok", True) or (centering_data["left"] == 0 and centering_data["right"] == 0):
        return 0.0

    def side_score(r):
        dev = abs(r - 50.0)                 # 0 = perfect
        return max(0.0, 10.0 - (dev / 5.0) * 2.0)

    return round((side_score(lr_ratio) + side_score(tb_ratio)) / 2, 1)


def _white_score(per_side_pct):
    """Witte rand: 0% = 10, >=5% op een zijde = 0 (lineair)."""
    worst = max(per_side_pct.values()) if per_side_pct else 0.0
    return round(max(0.0, 10.0 - (worst / 5.0) * 10.0), 1)


def _scratch_score(n_scratches, total_len_mm):
    """Vuistregel: 0 krassen = 10; per kras 0,8 punt + 1 punt per 10 mm totale kraslengte."""
    penalty = min(10.0, n_scratches * 0.8 + total_len_mm / 10.0)
    return round(max(0.0, 10.0 - penalty), 1)


def _dent_score(n_dents, total_area_mm2):
    """Vuistregel (niet gekalibreerd): 0 deuken = 10; elke deuk en elke mm2 kost punten."""
    penalty = min(10.0, n_dents * 1.5 + total_area_mm2 / 4.0)
    return round(max(0.0, 10.0 - penalty), 1)


def build_report(centering, white_per_side, scratches, scratches_skipped=False,
                 dents=None, scan_info=None):
    """dents: lijst dicts (deuken + kreuken) of None = niet gemeten."""
    # Krassen-totaaloppervlak
    scratch_area = sum(cv2.contourArea(c) for c in scratches)
    scratch_len_mm = sum(max(cv2.minAreaRect(c)[1]) for c in scratches) / PX_PER_MM

    scores = {
        # We geven 'centering' nu mee aan de functie
        "centering": float(_centering_score(
            centering["lr_ratio"], 
            centering["tb_ratio"], 
            centering
        )),
        "white_edges": float(_white_score(white_per_side)),
    }
    if not scratches_skipped:
        scores["scratches"] = float(_scratch_score(len(scratches), scratch_len_mm))
    dent_area = sum(d["area_mm2"] for d in dents) if dents else 0.0
    if dents is not None:
        scores["dents"] = float(_dent_score(len(dents), dent_area))

    # Overgeslagen onderdelen tellen niet mee (anders trekt een nep-10 het gemiddelde omhoog)
    overall = float(round(np.mean(list(scores.values())), 1))

    dents_report = {"skipped": True}
    if dents is not None:
        dents_report = {
            "skipped": False,
            "count": int(len(dents)),
            "total_area_mm2": float(round(dent_area, 1)),
            "items": [{"kind": d["kind"], "area_mm2": float(round(d["area_mm2"], 1)),
                       "center_px": [int(d["center"][0]), int(d["center"][1])]} for d in dents],
        }
    out = {
        "centering": centering,
        "white_edges": {
            "per_side_pct": white_per_side,
            "worst_side": max(white_per_side, key=white_per_side.get)
                           if white_per_side else None,
        },
        "scratches": {
            "count": int(len(scratches)),
            "total_area": float(round(scratch_area, 1)),
            "total_length_mm": float(round(scratch_len_mm, 1)),
            "skipped": bool(scratches_skipped),
        },
        "dents": dents_report,
        "scores_0_10": scores,
        "overall_0_10": overall,
    }
    if scan_info:
        out["scan"] = scan_info
    return out


def save_report(report, out_dir=REPORT_DIR, prefix="kaart"):
    os.makedirs(out_dir, exist_ok=True)

    json_path = os.path.join(out_dir, f"{prefix}_report.json")
    txt_path = os.path.join(out_dir, f"{prefix}_report.txt")

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("=== TCG Kaart Conditierapport ===\n\n")
        k = report.get("kaart")
        if k:
            if k.get("gevonden"):
                f.write(f"Kaart: {k['naam']}  (set {k['set']}, nummer {k['nummer']})\n")
                f.write(f"  databank: {k['databankbestand']}  (zekerheid {k['zekerheid']}, "
                        f"{k['overeenkomsten']} overeenkomende beeldpunten)\n")
            else:
                f.write(f"Kaart: niet herkend{(' - ' + k['fout']) if k.get('fout') else ''}\n")
            o = k.get("gelezen_op_kaart") or {}
            read = ", ".join(f"{lbl} {o[key]}" for key, lbl in (("set", "set"), ("number", "nummer"), ("name", "naam"))
                             if o.get(key))
            if read:
                f.write(f"  gelezen op de kaart (OCR): {read}\n")
            v = report.get("databank_validatie")
            if v and v.get("ok"):
                w = v.get("weggefilterd", {})
                names = {"scratches": "krassen", "dents": "deuken", "creases": "kreuken", "white": "witte vlekken"}
                gone = ", ".join(f"{n} {names[key]}" for key, n in w.items() if n)
                f.write(f"  gecontroleerd tegen de databank: {('als print weggefilterd: ' + gone) if gone else 'alle fouten bevestigd'}\n")
                x = v.get("extra_gevonden")
                if x and any(x.values()):
                    f.write(f"  extra gevonden door vergelijking met de databank: {x['kreuken']} kreuk(en), "
                            f"{x['deuken']} deuk(en), {x.get('krassen', 0)} kras(sen), witte rand {x['witte_rand_px']} px\n")
            f.write("\n")
        c = report["centering"]
        f.write(f"Centrering: L/R = {c['lr_ratio']} / "
                f"{round(100 - c['lr_ratio'], 1)}, "
                f"T/B = {c['tb_ratio']} / "
                f"{round(100 - c['tb_ratio'], 1)}\n")
        f.write(f"  -> score: {report['scores_0_10']['centering']}/10\n\n")

        w = report["white_edges"]
        f.write("Witte randen (per zijde %):\n")
        for side, val in w["per_side_pct"].items():
            f.write(f"  {side:7s}: {val}%\n")
        f.write(f"  -> score: {report['scores_0_10']['white_edges']}/10\n\n")

        s = report["scratches"]
        if s.get("skipped"):
            f.write("Krassen: niet gemeten (te weinig opnames)\n\n")
        else:
            f.write(f"Krassen: {s['count']} gedetecteerd, "
                    f"totale lengte = {s.get('total_length_mm', 0)} mm\n")
            f.write(f"  -> score: {report['scores_0_10']['scratches']}/10\n\n")

        d = report.get("dents", {"skipped": True})
        if d.get("skipped"):
            f.write("Deuken/kreuken: niet gemeten (te weinig opnames)\n\n")
        else:
            f.write(f"Deuken/kreuken: {d['count']} gedetecteerd, totaal {d['total_area_mm2']} mm2\n")
            for it in d["items"]:
                f.write(f"  {it['kind']:6s} {it['area_mm2']:6.1f} mm2 op x={it['center_px'][0]}, y={it['center_px'][1]}\n")
            f.write(f"  -> score: {report['scores_0_10']['dents']}/10\n\n")

        sc = report.get("scan")
        if sc:
            f.write(f"Scan: {sc['frames_used']} van {sc['frames_total']} opnames gebruikt "
                    f"(kantelhoeken {sc['tilts']}, LED's {sc['leds']})\n")
            for w_ in sc.get("warnings", []):
                f.write(f"  ! {w_}\n")
            f.write("\n")

        g = report.get("geometry")
        if g and not g["flat_ok"]:
            f.write(f"WAARSCHUWING: kaart niet plat (randafwijking {g['flatness_pct']}%); centrering/randen minder betrouwbaar\n\n")
        f.write(f"TOTAALSCORE: {report['overall_0_10']}/10\n")

    return json_path, txt_path


def build_summary_image(card, centering_img, white_img, scratch_img):
    """Maakt een 2x2 overzicht voor visuele inspectie."""
    tiles = [card, centering_img, white_img, scratch_img]
    tiles = [cv2.resize(t, (CARD_W // 2, CARD_H // 2)) for t in tiles]
    top = np.hstack([tiles[0], tiles[1]])
    bottom = np.hstack([tiles[2], tiles[3]])
    return np.vstack([top, bottom])
