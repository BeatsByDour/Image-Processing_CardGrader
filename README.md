# Card Grading Rig

Automatische beoordeling van Pokémon-kaarten met Python en OpenCV. Het systeem meet:

- **Centrering**: hoe mooi de illustratie in het midden van de kaart staat;
- **Witte randen (whitening)**: beschadigde, wit geworden randen;
- **Krassen**: dunne lijnen in het oppervlak;
- **Kreuken / plooien**: een vouw die over de kaart loopt;
- **Deuken**: kleine plekjes waar het oppervlak ingedrukt is.

De kaart ligt op een kantelbare zwarte plaat onder een camera. Ze wordt onder meerdere kantelhoeken en lichtrichtingen gefotografeerd, en de software vergelijkt die opnames om beschadigingen te vinden die op één foto onzichtbaar zijn. Staat de kaart in de **databank met perfecte kaarten**, dan wordt ze herkend (set, nummer, naam) en wordt elke gevonden fout gecontroleerd tegen de perfecte print.

📓 **Elke hardware- en software-update wordt in detail beschreven in het [technisch logboek](LOGBOEK.md).**

Project voor het vak *Image Processing*, Elektronica-ICT, Hogeschool PXL.

---

## Inhoud

- [Card Grading Rig](#card-grading-rig)
  - [Inhoud](#inhoud)
  - [1. Evolutie van het project: van foto naar camera naar rig](#1-evolutie-van-het-project-van-foto-naar-camera-naar-rig)
    - [Fase 1 – Analyse van losse foto's (november 2026)](#fase-1--analyse-van-losse-fotos-november-2026)
    - [Fase 2 – Live camera (eind november 2026)](#fase-2--live-camera-eind-november-2026)
    - [Fase 3 – Eigen scan-rig met kantelplaat en LED's (begin december 2026)](#fase-3--eigen-scan-rig-met-kantelplaat-en-leds-begin-december-2026)
    - [Fase 4 – Databank met perfecte kaarten en opgeschoonde code \& 4 LED's (december 2026)](#fase-4--databank-met-perfecte-kaarten-en-opgeschoonde-code--4-leds-december-2026)
  - [2. Hardware](#2-hardware)
  - [3. Installatie](#3-installatie)
  - [4. Gebruik](#4-gebruik)
  - [5. De databank met perfecte kaarten](#5-de-databank-met-perfecte-kaarten)
  - [6. Hoe de analyse werkt](#6-hoe-de-analyse-werkt)
  - [7. Bestanden en mappen](#7-bestanden-en-mappen)
  - [8. Belangrijkste instellingen (`config.py`)](#8-belangrijkste-instellingen-configpy)
  - [9. Testresultaten](#9-testresultaten)
  - [10. Bekende beperkingen](#10-bekende-beperkingen)

---

## 1. Evolutie van het project: van foto naar camera naar rig

Het project is in vier fasen gegroeid. Elke fase loste een probleem op dat in de vorige fase niet op te lossen was.

### Fase 1 – Analyse van losse foto's (november 2026)
- Invoer: foto's van een kaart die vooraf genomen zijn (map `samples/`). Testkaarten waren onder meer Archaludon en Pikachu ex.
- **Normalisatie:** de kaart wordt in de foto gezocht en met een perspectiefcorrectie omgezet naar een vaste rechthoek van **750×1050 px** (63×88 mm). Alle metingen gebeuren op dat genormaliseerde beeld.
- Centrering via de breedte van de rand, witte randen via helderheid en verzadiging, krassen met één of twee extra "glare"-foto's.

**Beperking:** de kwaliteit hing volledig af van hoe de foto genomen was; krassen waren alleen zichtbaar als de glare-foto toevallig goed lag.

### Fase 2 – Live camera (eind november 2026)
- Overstap naar een **Razer Kiyo**-webcam (1920×1080, MJPG) die rechtstreeks door het programma wordt aangestuurd, met vaste focus en belichting.
- **Lenskalibratie** met een schaakbord (`calibrateLens.py`, resultaat `calibration.npz`) om de vervorming van de brede lens weg te werken.

**Beperking:** de camera zag de kaart maar onder één hoek en met omgevingslicht. Krassen, kreuken en deuken op glanzende en holo-kaarten bleven grotendeels onzichtbaar.

![Image](./Images/Fase2.jpg)

### Fase 3 – Eigen scan-rig met kantelplaat en LED's (begin december 2026)
- Een **servo kantelt de plaat** met de kaart (−20°, 0°, +20°), en **2 LED's** belichten de kaart elk vanuit een andere richting. Een afdekkap houdt het omgevingslicht buiten. Alles wordt aangestuurd door een **Arduino Nano** via USB.
- Per kaart een reeks van **15 opnames**. De analyse vergelijkt die opnames met elkaar: print staat in elke opname op dezelfde plek, een beschadiging verandert met de licht- en kijkhoek.
- Nieuw: detectie van **kreuken** en **deuken**, en controles op omgevingslicht en scherpte.

![Image](./Images/Fase3.jpg)

### Fase 4 – Databank met perfecte kaarten en opgeschoonde code & 4 LED's (december 2026)
- **Kaartherkenning:** de kaart wordt opgezocht in een databank met PNG's van perfecte kaarten (beeldvergelijking met SIFT, eventueel aangevuld met tekstherkenning). Het live beeld toont naam, set en nummer.
- **Controle tegen de perfecte print:** wat ook in de print staat (gedrukte lijnen, sterretjes, glanzende randen), is geen schade. Omgekeerd vindt de vergelijking schade die anders gemist werd.
- **Opgeschoonde code:** alles wat bij de rig niet meer gebruikt werd (simulatie, analyse van losse foto's, oude reservemethodes), is verwijderd. Van 20 naar **8 Python-bestanden**.
- **Afdekkap** over de opstelling: geen omgevingslicht meer, alleen eigen verlichting.

![Image](./Images/Fase4.jpg)

De afzonderlijke stappen van fase 3 en 4 staan uitgewerkt in het **[logboek](LOGBOEK.md)**.

---

## 2. Hardware

| Onderdeel | Details |
|---|---|
| Camera | Razer Kiyo, 1920×1080 MJPG, **90° gedraaid** gemonteerd (de software zet het beeld recht: `CAMERA_ROTATION`), vaste focus en belichting |
| Kantelplaat | Zwarte plaat op een **SG90-servo**; vlak bij servohoek **75°** + correctie **4°**; kantelhoeken −20° / 0° / +20°; veiligheidsgrenzen 40–140° |
| Microcontroller | **Arduino Nano**, USB-serieel 115200 baud |
| Verlichting | 4 LED's via logic-level MOSFET's |
| Afdekkap | Houdt omgevingslicht buiten; nodig voor betrouwbare resultaten |

**Pinnen (Arduino Nano)**

| Functie | Pin | Kant van de kaart (rechtgezet camerabeeld) |
|---|---|---|
| Servo-signaal | D9 | – |
| LED-uitgang 1 | D3 | onder |
| LED-uitgang 2 | D5 | links |
| LED-uitgang 3 | D6 | boven |
| LED-uitgang 4 | D10 | rechts |

De kant per uitgang staat in `LED_NAMES` in `config.py`. Controle: toets `l` in het live beeld, het licht moet van de getoonde kant komen.
Voed de servo met een **aparte 5 V-voeding** en verbind de massa's met elkaar.

**Serieel protocol van de firmware** (`firmware/rig_firmware.ino`):
```
PING                 -> PONG rig 1
MOVE <hoek>          -> OK <hoek> | ERR range
LEDS <1> <2> <3> <4> -> OK        (0-255 per LED-uitgang)
OFF                  -> OK
DETACH               -> OK        (servo-pulsen stoppen)
SPEED <ms_per_graad> -> OK
```

---

## 3. Installatie

```bash
pip install opencv-python numpy pyserial
```
- Upload `firmware/rig_firmware.ino` naar de Arduino Nano. Voor de Nano is de standaardbibliotheek `Servo` voldoende.
- Optioneel, voor tekstherkenning (alleen gebruikt als de beeldvergelijking twijfelt): `pip install pytesseract` en het programma [Tesseract](https://github.com/UB-Mannheim/tesseract/wiki). Staat Tesseract niet op de standaardplek, vul dan `TESSERACT_CMD` in `config.py` in.
- Optioneel: lenskalibratie met `python calibrateLens.py --live --cam 1`.
- Maak de map `database/` aan met de perfecte kaarten (zie [hoofdstuk 5](#5-de-databank-met-perfecte-kaarten)).

---

## 4. Gebruik

Start alles vanuit de projectmap (daar staan ook `database/`, `scans/` en `reports/`).

```bash
# rig testen
python hardware.py --rig serial:COM9 --servo 75       # ruwe servohoek (zoek zo SERVO_FLAT_DEG)
python hardware.py --rig serial:COM9 --test           # kantel- en LED-test

# live beeld + scannen
python main.py --cam 1 --rig serial:COM9

# een bestaande scan opnieuw analyseren (zonder camera en rig)
python main.py --analyse scans/20261207_184105
```
De COM-poort verschilt per pc. Optioneel: `--focus`, `--exposure` (overschrijven `config.py`), `--calib` (lenscorrectie), `--out` (map voor scans).

**Live beeld**
- Het **gele kader** is het zoekgebied van de kaart (`DETECT_ROI`). De kaart moet erbinnen liggen.
- Bovenaan: scherpte, focus, belichting, kantelhoek, zekerheid van de detectie, centrering en de herkende kaart ("in databank" of "NIET in databank").
- Het venster "Kaart live" toont de rechtgezette kaart met centrering en witte randen, en de databankkaart.

**Toetsen**

| Toets | Functie |
|---|---|
| SPATIE | scannen (15 opnames) en analyseren op de achtergrond |
| `[` / `]` | plaat 2° kantelen |
| `0` | plaat vlak |
| `l` | licht wisselen (alle LED's / één LED / uit) |
| `f` / `F` | focus − / + (stel in op de hoogste "scherpte") |
| `e` / `E` | belichting − / + |
| `s` | focus en belichting opslaan in `config.py` |
| `v` | na een scan: door de opnames bladeren |
| `q` / Esc | stoppen |

**Uitvoer**
- `scans/<datum_tijd>/`: de 15 opnames plus `meta.json`;
- `reports/<naam>_report.txt` en `.json`: het rapport, met de herkende kaart en de controle tegen de databank;
- `debug/<naam>_*`, met daarin:

| Bestand | Inhoud |
|---|---|
| `_card.jpg` | de rechtgezette kaart |
| `_defects.jpg` | overzicht: krassen rood, kreuken paars, deuken cyaan, witte randen oranje |
| `_summary.jpg` | samenvatting (kaart, centrering, witte randen, fouten) |
| `_scratch_score.png` | krasfilter ("variatiebeeld") |
| `_dent_score.png` | deukfilter, als heatmap |
| `_databank.jpg` | scan naast de uitgelijnde databankkaart; grijs = weggefilterd als print |
| `_databank_verschil.jpg` | verschil met de databankkaart (lijnen en plekjes) |

---

## 5. De databank met perfecte kaarten

```
database/
├── POR_en/
│   ├── POR_en-010 rowlet.png
│   ├── POR_en-039 hippopotas.png
│   └── ...
└── <andere set>/
    └── <set>-<nummer> <naam>.png
```
- De **map** is de set; de **bestandsnaam** is `<set>-<nummer> <naam>.png`.
- Gebruik een beeld van de volledige kaart (verhouding 63:88), rechtop, zonder marge.
- De eerste keer wordt een index gemaakt (`database/_index.npz`); daarna worden alleen nieuwe of gewijzigde kaarten opnieuw ingelezen.
- Een kaart die niet in de databank staat, wordt nog altijd geanalyseerd, maar zonder controle tegen de print. Het rapport vermeldt dat.

---

## 6. Hoe de analyse werkt

1. **Kaart zoeken** binnen het zoekgebied op de zwarte plaat en rechtzetten naar 750×1050 px. Per zijde wint de buitenste goed ondersteunde randlijn; de plaatrand en een grijze kaartrand worden gecorrigeerd. Gekantelde opnames worden teruggevonden met SIFT-kenmerken en daarna met ECC exact op de referentie uitgelijnd.
2. **Kaart herkennen** in de databank: voorselectie op miniaturen, daarna SIFT + homografie. Met de databankkaart wordt de kaartrand nog bijgesteld.
3. **Kwaliteitscontroles:** waarschuwing bij te veel omgevingslicht (de LED's maken te weinig verschil) en bij te weinig fijn detail (onscherp beeld).
4. **Centrering en witte randen** op de referentie. Witte randen worden bevestigd over meerdere opnames, zodat LED-reflecties niet meetellen.
5. **Krassen (filter `frame_dev`):** per opname een lijnfilter, vergeleken met de mediaan over alle opnames. Print valt weg; een kras die maar onder enkele hoeken oplicht, blijft over. Daarna filters tegen gekleurde holo-lijnen, printranden, kaderlijnen en te korte stukjes.
6. **Kreuken:** het beste pad van rand tot rand, bevestigd doordat het langs zijn hele lengte in de krasfilter oplicht.
7. **Deuken:** kleine plekjes van 1 à 4 mm die in sommige opnames anders oplichten dan de print. Plekken op een kras of kreuk tellen niet.
8. **Controle tegen de databank:** krassen, kreuken, deuken en witte plekken die ook in de perfecte print staan, worden weggefilterd.
9. **Verschil met de databank:** wat in de scan anders is dan de print maar nog niet gevonden werd (kreuk, deuk, kras, witte rand of inkeping), wordt toegevoegd.
10. **Rapport** met alle metingen, scores, waarschuwingen en debugbeelden.

Met minder dan 9 bruikbare opnames gebruikt de krasfilter een eenvoudigere variant, en worden deuken niet gemeten. Meer uitleg per methode staat in het [logboek](LOGBOEK.md).

---

## 7. Bestanden en mappen

| Bestand / map | Functie |
|---|---|
| `main.py` | starten: live beeld, scan opnemen, `--analyse` voor een bestaande scan |
| `config.py` | alle instellingen, per onderwerp gegroepeerd |
| `hardware.py` | rig (servo + LED's via USB-serieel), camera, vensters; rigtest vanaf de opdrachtregel |
| `kaart.py` | kaart vinden, rechtzetten en opnames uitlijnen |
| `databank.py` | kaartherkenning (SIFT, OCR), controle tegen de print, verschil met de print |
| `randen.py` | centrering en witte randen |
| `schade.py` | krassen, kreuken en deuken |
| `analyse.py` | analyse van een volledige scan en het rapport |
| `calibrateLens.py` | lenskalibratie met een schaakbord (apart hulpprogramma) |
| `firmware/rig_firmware.ino` | Arduino-firmware |
| `database/` | perfecte kaarten (invoer) |
| `scans/`, `reports/`, `debug/` | uitvoer |
| `README.md` / `LOGBOEK.md` | deze uitleg / technisch logboek |

---

## 8. Belangrijkste instellingen (`config.py`)

| Instelling | Betekenis |
|---|---|
| `CAM_FOCUS`, `CAM_EXPOSURE` | vaste focus en belichting (beste tot nu toe: **185 / −5**) |
| `CAMERA_ROTATION = "cw"` | camerabeeld rechtzetten (`"none"`, `"cw"`, `"ccw"`, `"180"`) |
| `DETECT_ROI` | zoekgebied van de kaart (het gele kader), als fractie van het beeld |
| `LIVE_SCALE` | vergroting van het live venster |
| `SERVO_FLAT_DEG = 75`, `TILT_OFFSET_DEG = 4.0` | servohoek waarbij de plaat vlak ligt, plus correctie |
| `TILT_ANGLES = (-20, 0, 20)` | kantelhoeken van de scan |
| `LED_NAMES` | kant van de kaart per LED-uitgang 1..4 |
| `LED_DIFFUSE_LEVEL` / `LED_DIRECTIONAL_LEVEL` | helderheid van alle LED's samen / van één LED |
| `DATABANK_DIR = "database"` | map met de perfecte kaarten |
| `USE_DATABANK`, `USE_OCR` | herkenning aan/uit; tekstherkenning `"auto"` (alleen bij twijfel), `True` of `False` |
| `ID_MIN_INLIERS`, `ID_MIN_COVERAGE` | wanneer een databankkaart aanvaard wordt |
| `VAR_DEV_SCORE_THR`, `VAR_DEV_MIN_FINAL_LEN` | gevoeligheid en minimale lengte van een kras |
| `VAR_FRAME_MIN_ASYM` | rechte lijn telt pas als printkader als beide kanten zoveel verschillen |
| `CREASE_MIN_RIDGE`, `CREASE_MIN_DEV` | drempels om een kreuk te vinden en te bevestigen |
| `DENT_BLOB_THR` | gevoeligheid van de deukdetectie |
| `VAL_*` | wanneer een gevonden fout als print weggefilterd wordt |
| `AMBIENT_MIN_LED_CONTRAST`, `DETAIL_WARN` | grenzen voor de waarschuwingen over omgevingslicht en scherpte |

---

## 9. Testresultaten

| Kaart | Toestand | In databank | Resultaat |
|---|---|---|---|
| Rowlet (POR_en-010) | gaaf | ja | 9,8/10, niets gemeld |
| Hawlucha | gaaf | ja | 9,9/10, niets gemeld |
| Hippopotas (POR_en-039) | beschadigd | ja | kreuk, halvemaan-deukje, 6 krassen: 6,2/10 |
| Aurora Energy (s1H 060/060) | beschadigd, holo | nee | kreuk + 3 krassen; de 2 deukjes in de bol nog niet |

Elke run op dezelfde scan geeft hetzelfde resultaat.

---

## 10. Bekende beperkingen

- **Scherpte is cruciaal:** bij een onscherpe of overbelichte opname verdwijnen kleine krasjes en deukjes. Stel de focus in met `f`/`F` en let op de waarschuwing "weinig fijn detail" (scherpe scans hebben een scherpte-index ≈1,4–1,55; onder 1,2 volgt een waarschuwing).
- **Afdekkap dicht houden:** omgevingslicht maakt de detectie van krassen, deuken en kreuken onbetrouwbaar.
- **Deukjes op holo-vlakken** zijn moeilijk: glinsteringen van de holo lijken op een deukje dat maar in één opname zichtbaar is.
- **Diepe witte krassen**, die onder elk licht even zichtbaar zijn, zijn zonder databankkaart moeilijk te onderscheiden van gedrukte witte lijnen en sterretjes.
- **Zeer kleine beschadigingen** (< ±1 mm, een inkeping van 1–2 px, een plekje helemaal in een hoek) zijn met de huidige resolutie nog niet betrouwbaar meetbaar.
- Zonder databankkaart is er geen controle tegen de print; met databankkaart zijn holo-kaarten nog weinig getest.
- Centrering is niet zinvol bij full-art kaarten; witte randen worden alleen op gekleurde randen gemeten.
