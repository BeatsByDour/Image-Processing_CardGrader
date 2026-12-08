# Technisch logboek – Card Grading Rig

In dit logboek wordt **elke hardware- en software-update** van het project toegelicht, in chronologische volgorde (oudste eerst).
Een overzicht van het project, de installatie en het gebruik staat in de [README](README.md).

Het logboek begint bij de bouw van de scan-rig (fase 3). De eerdere fasen, analyse van losse foto's (fase 1) en de live camera (fase 2), staan kort beschreven in de [README](README.md#1-evolutie-van-het-project-van-foto-naar-camera-naar-rig).

| # | Datum | Type | Update |
|---|---|---|---|
| 1 | 2026-12-01 | hardware + firmware + software | Kantelrig met servo en Arduino Nano |
| 2 | 2026-12-02 | software | Meerhoekenscan, live beeld en camerabesturing |
| 3 | 2026-12-02 | software | Krassen- en kreukdetectie op basis van variatie |
| 4 | 2026-12-02 | hardware + software | Camera 90° gedraaid, ±20° en SIFT-lokalisatie |
| 5 | 2026-12-03 | hardware + firmware + software | Afdekkap en 4 LED's, scan van 15 opnames |
| 6 | 2026-12-03 | software | Nieuwe kras-/deukdetectie en kwaliteitscontroles |
| 7 | 2026-12-03 – 04 | hardware + software | Kaartdetectie in de rig, live venster, LED-namen en plaatcorrectie |
| 8 | 2026-12-04 – 05 | software | Kaartherkenning met een databank van perfecte kaarten |
| 9 | 2026-12-05 | software | Fouten controleren tegen de databank en schade zoeken als verschil |
| 10 | 2026-12-06 | software | Afstemming op een beschadigde en twee gave kaarten |
| 11 | 2026-12-06 | software | Code opgeschoond: van 20 naar 8 bestanden |
| 12 | 2026-12-07 | software | Stabielere detectie: herhaalbare resultaten, kreuk en verticale kras op de Aurora |

---

### 1. Kantelrig met servo en Arduino Nano
**Datum:** 2026-12-01  **Type:** hardware + firmware + software

**Wat**
- SG90-servo toegevoegd die de plaat met de kaart kantelt, zodat krassen en kreuken onder verschillende hoeken oplichten.
- Eerst geprobeerd met een ESP32 (3,3 V, pin D18). Het bord en de bibliotheek `ESP32Servo` gaven compileerfouten, daarom overgestapt op een **Arduino Nano** (servo op **D9**).
- Firmware `firmware/rig_firmware.ino` met een eenvoudig serieel protocol (115200 baud): `PING`, `MOVE <hoek>`, `LEDS a b c d`, `OFF`, `DETACH`, `SPEED`.
- `rig.py`: één interface voor een echte rig (`serial:COMx`), een dummy en een simulatie (`sim_rig.py`), met de functies `tilt()`, `leds()`, `diffuse()` en `only()`.
- Servohoek waarbij de plaat vlak ligt gemeten: **75°** (`SERVO_FLAT_DEG`), met veiligheidsgrenzen 40–140°.

**Waarom:** met één vlakke foto zijn krassen en deuken op glanzende of holo-kaarten bijna onzichtbaar. Ze tonen zich pas wanneer de lichthoek verandert.

**Aandachtspunten:** voed de servo apart met 5 V en verbind de massa's. Voor `rig.py` moet `pyserial` geïnstalleerd zijn.

---

### 2. Meerhoekenscan, live beeld en camerabesturing
**Datum:** 2026-12-02  **Type:** software

**Wat**
- `scan_card.py`: neemt een volledige scanreeks op (referentie plus kantelingen) en bewaart de PNG's met een `meta.json` in `scans/<datum_tijd>/`.
- `live_scan.py`: live camerabeeld met de analyse in een achtergrondthread, zodat het venster niet meer vastloopt.
  Toetsen: SPATIE scannen, `a` analyseren, `[` `]` kantelen, `0` vlak, `f`/`F` focus, `e`/`E` belichting, `l` licht wisselen, `s` opslaan, `v` resultaat bekijken, `q` stoppen.
- Camera op vaste **manuele focus en belichting** (`CAM_FOCUS`, `CAM_EXPOSURE`), want de autofocus gaf onscherpe scans. Camera kiezen gebeurt via index (`--cam 1`), omdat `pygrabber` niet installeerde.
- Kaartdetectie op de **zwarte plaat** (`_dark_plate_rect` met een adaptieve drempel), perspectiefcorrectie naar een vaste kaart van **750×1050 px** (63×88 mm), en onderlinge uitlijning van de opnames met **ECC** (`alignment.py`).
- `display.py`: vensters worden aangepast aan het scherm (2560×1600 bij 150 % schaal).

**Waarom:** een vaste, herhaalbare scanprocedure is nodig om opnames onder verschillende hoeken pixel voor pixel te vergelijken.

---

### 3. Krassen- en kreukdetectie op basis van variatie tussen opnames
**Datum:** 2026-12-02  **Type:** software

**Wat**
- Krassen: per opname een lijnfilter (Hessiaan, σ 1,5 px), daarna het verschil tussen de hoogste en de laagste respons over alle opnames (`absridge_range`). Dat verschil wordt opgeteld langs een lijn van 41 px in 24 richtingen en geschaald op de lokale ruis.
- Filters tegen print:
  - kleur (`VAR_MAX_CHROMA`): holo-bogen zijn gekleurd, krassen niet;
  - asymmetrie (`VAR_MAX_ASYM_SCRATCH`): de rand van de bol of het kader is maar aan één kant licht;
  - kaderlijnen worden genegeerd;
  - een kras moet in minstens één opname oplichten (glint).
- Krassen worden **nagetrokken** tot hun volledige lengte, en onderbroken stukken van dezelfde kras worden samengevoegd.
- Kreuken: het beste pad over de hele kaartbreedte via dynamisch programmeren. Daarna een RANSAC-rechte met een smalle zoekband, zodat het pad de rand van de bol niet meer volgt. Een kreuk moet een kaartrand raken en minstens 75 % van de kaart overspannen.
- Witte randen: stemming over meerdere opnames (`detect_white_edges_multi`), zodat LED-reflecties geen nep-whitening geven.
- Debugbeeld `*_scratch_score.png` (het "variatiebeeld"): toont krassen, kreuk en deuk duidelijk.

**Resultaat:** op de Aurora Energy werden 2 à 3 van de 3 krassen gevonden en de kreuk van rand tot rand, zonder valse meldingen op de schone kaarten (Shaymin, Barraskewda).

---

### 4. Camera 90° gedraaid, kantelhoek ±20° en lokalisatie met beeldkenmerken
**Datum:** 2026-12-02  **Type:** hardware + software

**Wat**
- De camera is **90° gedraaid en dichter bij de kaart** gemonteerd, zodat de kaart een groter deel van het beeld vult en er meer detail is.
  Software: `CAMERA_ROTATION = "auto"` zet elk beeld recht (staand 1080×1920), en in `meta.json` staat `rotation_applied`.
- Kantelhoeken vereenvoudigd tot **−20°, 0° en +20°** (de tussenstappen van 7° zijn weg).
- Bij +20° lag de kaart soms tegen de rand van de geribbelde plaat en werd ze niet gevonden. Daarom worden gekantelde opnames nu gelokaliseerd met **SIFT-kenmerken en een homografie** vanuit de referentie (`corners_by_homography`).
- Robuustere plaatdetectie (inkepingen in de plaat, donkere full-art kaarten).

**Waarom:** meer pixels per mm geeft fijnere krassen, en ±20° geeft het grootste verschil in reflectie.

---

### 5. Afdekkap en 4 richtings-LED's: scan van 15 opnames
**Datum:** 2026-12-03 (ochtend)  **Type:** hardware + firmware + software

**Wat**
- **Afdekkap** over de opstelling: geen omgevingslicht meer, alleen eigen verlichting.
- **4 LED's** via Digital outs op de Nano: **links D3, rechts D5, boven D6, onder D10**. De namen verwijzen naar de kant van de kaart in het rechtgezette camerabeeld.
  - Alle LED's samen op 160 (`LED_DIFFUSE_LEVEL`) voor het live beeld, de referentie en de kantelreeks.
  - Eén LED apart op 255 voor strijklicht.
  - LED's staan altijd aan tijdens het live beeld (`LED_LIVE_ON`), en `LED_GAIN` corrigeert per LED.
- `LED_AT_TILTS = True`: elke LED wordt ook bij elke kantelhoek apart gefotografeerd. Een scan bestaat nu uit **15 opnames**:
  `ref, tilt_-20, tilt_+20, led_{left,right,top,bottom}_tilt_-20, led_{…}_tilt_+20, led_left, led_right, led_top, led_bottom`.
- Eerste deukdetectie op basis van de LED-helling ((I_links − I_rechts)/(I_links + I_rechts)).

**Beperking:** de deukmethode met LED-helling gaat uit van een mat oppervlak. Op glanzende en holo-kaarten klopt dat niet, en het deukbeeld bleef leeg.

> **Correctie (zie update 7):** de toewijzing van de LED-namen aan de uitgangen bleek niet te kloppen.

---

### 6. Nieuwe kras- en deukdetectie over alle 15 opnames, plus kwaliteitscontroles
**Datum:** 2026-12-03  **Type:** software

**Wat**
- **Nieuwe krasfilter `frame_dev`** (gebruikt vanaf 9 opnames, anders automatisch de oude):
  1. Per opname en per richting een lijnfilter.
  2. Daarna het verschil met de **mediaan over alle opnames**, met 2 px uitlijntolerantie. Print staat in elke opname op dezelfde plek en valt weg; een kras glimt of schaduwt maar onder enkele hoeken.
  3. Ruisschaal per opname met een vaste ondergrens, zodat matte kaarten niet opgeblazen worden.
  4. Rechte kaderlijnen worden weggeknipt. Krassen moeten na het natrekken minstens 80 px (≈6,7 mm) lang zijn.
  5. De LED-opnames bij gekantelde plaat worden nu ook gebruikt. Kras B is alleen daarin goed zichtbaar.
- **Nieuwe deukdetectie (blob):** per opname een bandfilter voor plekjes van 1 à 4 mm, het verschil met de mediaan over alle opnames, en geschaald op de lokale ruis (drempel 16). Plekken op een kras of kreuk en lijnvormige plekken tellen niet. Er wordt niets aangenomen over hoe het oppervlak licht weerkaatst, dus het werkt ook op holo.
  Debugbeeld `*_dent_score.png` is nu een heatmap met de deuken omcirkeld.
- **Kreukbevestiging:** een kandidaat-kreuk moet langs haar hele lengte in de nieuwe krasfilter oplichten (echte vouw ≈3,2, printboog ≈1,3, drempel 2,2). Dat vervangt de LED-hellingtest, die in donkere holo-vlakken niet meetbaar is.
- **Uitlijning:** mislukt de uitlijning van een opname, dan wordt de kaart opnieuw gezocht met SIFT. De plaat komt na het kantelen niet altijd op exact dezelfde plek terug; in één scan was dat 41 px.
- **Kwaliteitscontroles in het rapport:**
  - waarschuwing bij **te veel omgevingslicht** (LED-contrast < 0,24, bv. kap open);
  - waarschuwing bij **te weinig fijn detail** (scherpte-index < 1,2; scherpe scans ≈1,55).
  - Bij een fel verlichte, grijze plaat probeert de kaartdetectie hogere drempels.
- Het filter dat lijnen wegwierp die in elke opname even fel zijn, staat uit: diepe witte krassen (waar het zilverlaagje weg is) zien er onder elk licht hetzelfde uit en werden daardoor ten onrechte weggegooid.

**Resultaat (8 scans van de Aurora Energy):**
- de 3 bekende krassen, de kreuk van rand tot rand en de deuk in de bol worden gevonden;
- de verticale kras van het nieuwe "kruis" wordt gevonden;
- 0 valse krassen en geen valse deuken.

**Open punten**
- De horizontale kras van het kruis en de mini-deuk (≈ x 460, y 350) zijn in de huidige scans niet meetbaar.
- Oorzaak: de camera-instelling focus 190 / belichting −10 halveerde het fijne detail tegenover 185 / −6. Opnieuw scannen met 185 / −6 en de kap dicht.
- Statische witte krassen onderscheiden van gedrukte witte lijnen en sterretjes is nog niet opgelost.
- Schone kaarten opnieuw scannen met 15 opnames om valse meldingen te controleren.

---

### 7. Kaartdetectie in de rig, live venster, LED-namen en plaatcorrectie
**Datum:** 2026-12-03 – 04  **Type:** hardware + software

**Wat**
- **Camerarotatie vast:** `CAMERA_ROTATION = "auto"` koos soms per run een andere richting, waardoor het beeld ineens 90° of 180° gedraaid stond. De rotatie staat nu vast in `config.py` (`"cw"`; met `"ccw"` of `"180"` draai je hem om).
- **Groter live venster zonder uitrekken:** `LIVE_SCALE = 2.0`. Het venster gebruikt `WINDOW_AUTOSIZE` en wordt nooit groter dan het scherm, zodat de beeldverhouding altijd klopt (met `WINDOW_NORMAL` werd het beeld uitgerekt).
- **Zoekgebied voor de kaart (`DETECT_ROI`):** de kaart wordt alleen gezocht binnen een vast gebied rond de plaat. Dat gebied wordt als geel kader in het live beeld getoond. Zo kunnen de witte servohouder en andere lichte dingen buiten de plaat niet meer als kaart(rand) gekozen worden.
- **Betrouwbaardere kaartrand:**
  - startrechthoeken met kaartverhouding 63:88 in verschillende groottes en hoeken (0°, ±2°) midden in het zoekgebied;
  - per zijde stemmen meetpunten op een randlijn; de **buitenste** goed ondersteunde lijn wint, zodat de binnenrand van een gekleurde of holo-rand niet gekozen wordt;
  - `_shrink_to_card`: als de rand van de plaat (de opstaande lip) mee gepakt werd, wordt de rechthoek naar de echte kaartrand teruggezet;
  - `_extend_to_plate`: nieuwere kaarten met een **grijze/zilveren rand** werden te klein gedetecteerd (de grijze rand lijkt op de plaat); de rand wordt nu tot aan de plaat uitgebreid;
  - de live detectie werkt op 960 px in plaats van 640 px (`LIVE_DETECT_SIDE`).
- **Opname zonder perfecte rand toch analyseren:** als de randzoeker twijfelt maar de detectie redelijk is (zekerheid ≥ 0,55), gaat de analyse door met een waarschuwing in plaats van "kaartcontour niet betrouwbaar".
- **LED-namen gecorrigeerd:** met toets `l` in het live beeld bleek het licht van een andere kant te komen dan de naam zei. Gemeten op de scan van 3/12:

  | Firmware-uitgang | Oude naam | Werkelijke kant |
  |---|---|---|
  | 1 | left | **bottom** |
  | 2 | right | **left** |
  | 3 | top | **top** |
  | 4 | bottom | **right** |

  Opgelost in de software: `LED_NAMES = ("bottom", "left", "top", "right")`. De firmware en de bedrading zijn ongewijzigd.
- **Plaat niet waterpas:** bij `SERVO_FLAT_DEG` lag de plaat nog niet vlak. `TILT_OFFSET_DEG = 4.0` telt 4° bij elke kantelhoek op, ook bij de vlakke stand bij het opstarten.
- **Beste camera-instellingen:** focus **185**, belichting **−5**.

**Waarom:** de analyse meldde te vaak "kaartcontour niet betrouwbaar", en met verkeerde LED-namen klopten de lichtrichtingen in de analyse niet.

**Gewijzigde bestanden / instellingen:** `preprocessing.py`, `camera.py`, `live_scan.py`, `rig.py`, `config.py` (`CAMERA_ROTATION`, `LIVE_SCALE`, `DETECT_ROI`, `LIVE_DETECT_SIDE`, `LED_NAMES`, `TILT_OFFSET_DEG`)

---

### 8. Kaartherkenning met een databank van perfecte kaarten
**Datum:** 2026-12-04 – 05  **Type:** software

**Wat**
- **Databank:** een map `database/` naast `scans/` en `reports/`, met per set een submap en per kaart een PNG van de perfecte print:
  `database/POR_en/POR_en-039 hippopotas.png` → set `POR_en`, nummer `039`, naam `hippopotas`.
- **Herkenning (`card_id.py`):**
  1. **Voorselectie** op kleine, belichtingsonafhankelijke miniaturen (grijs + kleur): de 8 meest gelijkende databankkaarten.
  2. **Exacte controle** met SIFT-beeldkenmerken en een homografie (RANSAC). Een kaart wordt aanvaard bij minstens 40 overeenkomende punten (`ID_MIN_INLIERS`), verspreid over minstens de helft van de kaart (`ID_MIN_COVERAGE`). Dat laatste voorkomt dat een andere kaart uit dezelfde set wint op alleen het kader en de tekstvakken.
  3. **OCR** (Tesseract, optioneel) leest kaartnummer, setcode en naam, maar alleen als de beeldvergelijking twijfelt (`USE_OCR = "auto"`). De OCR helpt bij de voorselectie; de beeldvergelijking beslist.
- **Index:** de miniaturen worden bewaard in `database/_index.npz`. Alleen nieuwe of gewijzigde kaarten worden opnieuw ingelezen.
- **Live beeld:** naam, set en nummer van de kaart worden getoond, met "in databank" of "NIET in databank". Het venster "Kaart live" toont de databankkaart naast de scan.
- **Kaartrand bijstellen met de databankkaart:** de homografie zegt precies waar de echte kaartrand in de scan ligt. Pakte de randzoeker de plaatrand of een glimmende rand ernaast, dan worden de hoekpunten gecorrigeerd (tussen 3 px en 6 % van de kaarthoogte, alleen bij hoge zekerheid).
- Het rapport vermeldt de herkende kaart, de zekerheid en eventueel wat er op de kaart gelezen werd.

**Waarom:** met de perfecte print als referentie kan de software print (gedrukte lijnen, sterretjes, glanzende randen) onderscheiden van echte schade.

**Gewijzigde bestanden / instellingen:** nieuw `card_id.py`; `scan_analysis.py`, `live_scan.py`, `report.py`, `config.py` (`DATABANK_DIR`, `USE_DATABANK`, `USE_OCR`, `TESSERACT_CMD`, `OCR_*_BOX`, `ID_*`)

---

### 9. Fouten controleren tegen de databank en schade zoeken als verschil
**Datum:** 2026-12-05  **Type:** software

**Wat**
- **Validatie (`reference_check.py`):** de databankkaart wordt op de scan gelegd (homografie + fijne ECC-uitlijning). Daarna wordt elke gevonden fout gecontroleerd:
  - **kras of kreuk:** staat er op dezelfde plek een lijn in de print? Dan is het print, geen kras;
  - **deuk:** staat er een stip of vlek in de print? Dan is het print;
  - **witte rand:** is de print daar zelf al licht of onverzadigd? Dan is het geen slijtage.
- **Verschil met de print (`db_diff.py`):** omgekeerd zoekt de software ook wat in de scan anders is dan de print, maar nog niet gevonden werd.
  - Per opname: log-helderheid, gladde belichting eruit, het contrast gelijkgetrokken met de print, de print even onscherp gemaakt als de camera, 2 px uitlijntolerantie. Wat overblijft, is het verschil.
  - **Kreuk:** een (bijna) rechte lijn die in veel opnames afwijkt. Ze mag schuin lopen; een korte vouw moet vanaf een kaartrand vertrekken. Lijnen langs een printrand of een kaartrand en lijnen die aan beide kanten een ander vlak hebben, tellen niet.
  - **Deuk:** een klein, compact plekje dat onder sommige licht- of kanteljhoeken afwijkt. Een gebogen streepje (halve maan) is een indruk, een rechte streep is een kras.
  - **Witte rand:** de buitenste strook is in de meeste opnames duidelijk lichter dan de print. Een inkeping in de rand (waar de zwarte plaat te zien is) telt ook.
  - Glanzende of holo-vlakken krijgen een strengere drempel, omdat de opnames daar onderling sterk verschillen.
- Debugbeelden `*_databank.jpg` (scan naast uitgelijnde databankkaart; grijs = weggefilterd als print) en `*_databank_verschil.jpg` (verschilbeelden).

**Waarom:** de gebruiker duidde op de Hippopotas een kreuk, deuken en whitening aan die de bestaande filters niet vonden. Vergeleken met de perfecte print zijn ze wel zichtbaar.

**Gewijzigde bestanden / instellingen:** nieuw `reference_check.py`, `db_diff.py`; `scan_analysis.py`, `report.py`, `config.py` (`VAL_*`, `USE_DB_DIFF`)

---

### 10. Afstemming op een beschadigde en twee gave kaarten
**Datum:** 2026-12-06  **Type:** software

**Wat**
- Testset: **Hippopotas** (POR_en-039, beschadigd), **Hawlucha** en **Rowlet** (POR_en-010, beide gaaf), telkens met de databankkaart.
- Valse meldingen op de gave kaarten opgelost:
  - **Glans op de zilveren rand** van de Rowlet werd als witte rand gemeld (5,2 %). Een glanzende rand is afhankelijk van de lichthoek over een hele zijde wit. Nu wordt elk plekje vergeleken met de rand ernaast, alleen *langs* de rand; matte slijtage blijft wel licht in opnames waarin de zilveren rand donker is; glinsterende spikkeltjes van de folie tellen niet (morfologische opening).
  - **Valse kreuken** op de metalen balk en strepen in de illustratie: hogere contrasteis tegenover evenwijdige lijnen ernaast (`DIFF_CREASE_CONTRAST = 2.0`).
  - **Schaduw als deuk:** brede, gebogen vlekken zijn geen indruk; een vlek op een zachte printrand telt niet.
  - Een kras die op een sterke printlijn ligt, wordt als print weggefilterd.

**Resultaat:**

| Kaart | Voor | Na |
|---|---|---|
| Rowlet (gaaf) | 6,8/10: witte rand rechts 5,2 % + 1 kras | **9,8/10**, niets gemeld |
| Hawlucha (gaaf) | 7,7/10 | **9,9/10**, niets gemeld |
| Hippopotas (beschadigd) | enkel een paar krassen | kreuk, halvemaan-deukje, 6 krassen: **6,2/10** |

Een nagebootste witte plek van ≈2,5 mm op de rechterrand wordt gevonden.

**Open punten:** het kruisje bij "60" en de minieme inkeping op de Hippopotas worden gemist; een plekje helemaal tegen de buitenste rand of in een hoek wordt slecht opgepikt; holo-kaarten met databankkaart nog niet getest.

---

### 11. Code opgeschoond: van 20 naar 8 bestanden
**Datum:** 2026-12-06  **Type:** software

**Wat**
- Alle functionaliteit die bij de rig niet meer gebruikt wordt, is verwijderd:
  - **simulatie** (`sim_rig.py`, `--sim`);
  - **analyse van losse foto's en webcam zonder rig** (`camera.py` als los programma, map `samples/`, toets `a`, hoeken handmatig aanklikken);
  - **oude reservemethodes:** krassen via glare-foto's, de oude "residual"-krasmethode, deuken via LED-helling, automatisch camera draaien, rechtzetten van oude scans, de algemene kaartzoeker voor foto's op een willekeurige achtergrond en de waarschuwing voor een lichte achtergrond;
  - **flexibiliteit die niet nodig is:** alleen nog de map `database` met `.png`-bestanden, geen dummy- of Raspberry Pi-rig, geen aan/uit-instellingen die altijd aan stonden (`LEDS_PRESENT`, `SCRATCH_METHOD`, `LED_AT_TILTS`, …).
- Nieuwe indeling:

  | Nieuw bestand | Vervangt |
  |---|---|
  | `main.py` | `live_scan.py`, `scan_card.py`, `main.py` |
  | `hardware.py` | `rig.py`, `camera.py`, `display.py` |
  | `kaart.py` | `preprocessing.py`, `alignment.py` |
  | `databank.py` | `card_id.py`, `reference_check.py`, `db_diff.py` |
  | `randen.py` | `centering.py`, `edges.py` |
  | `schade.py` | `scratches.py`, `dents.py` |
  | `analyse.py` | `scan_analysis.py`, `report.py` |
  | `config.py` | `config.py` (108 van de 147 instellingen over, per onderwerp gegroepeerd) |

  `calibrateLens.py` blijft een apart hulpprogramma.
- Nieuwe commando's: `python main.py --cam 1 --rig serial:COM9` (live + scan) en `python main.py --analyse scans/<map>` (opnieuw analyseren); `python hardware.py --rig serial:COM9 --test` (rig testen).
- Ongeveer 4 700 regels in plaats van 6 600.

**Controle:** de rapporten van de drie testscans zijn voor en na het opschonen identiek (op het weggevallen veld `reliable` na). Het live programma is van begin tot einde getest met een nagebootste camera en rig: live beeld, herkenning, scan van 15 opnames, analyse.

---

### 12. Stabielere detectie: herhaalbare resultaten, kreuk en verticale kras op de Aurora
**Datum:** 2026-12-07  **Type:** software

**Aanleiding:** op een nieuwe scan van de Aurora Energy (s1H 060/060, niet in de databank) vielen de kreuk en twee deukjes weg, en een verticale kras rechts van de bol werd niet gevonden.

**Wat**
- **Resultaten verschilden van run tot run.** `HoughLinesP` in de kreukzoeker van de databankvergelijking trekt willekeurige punten. Welke punten, hing af van de OpenCV-bewerkingen die ervoor op dezelfde thread liepen. Daardoor gaf dezelfde Hippopotas-scan de ene keer 6,2 (met kreuk) en de andere keer 6,8 (zonder). Opgelost met vaste startwaarden (`cv2.setRNGSeed`) en drie rondes waarvan de lijnstukken samen beoordeeld worden. Vier runs na elkaar geven nu hetzelfde resultaat.
  *Geprobeerd en verworpen:* de standaard `HoughLines` zonder toeval. Die gaf andere lijnstukken, waarop de rest van de kreukzoeker niet afgesteld is (kreuk op de Hippopotas weg, valse kreuken op Hawlucha en Aurora).
- **Kreuk viel net onder de drempel:** de vouw is in het mediaanbeeld 0,33 lichter dan haar omgeving, de drempel stond op 0,35. Bij een minder scherpe scan wordt die lichte lijn zwakker. `CREASE_MIN_RIDGE` van 0,35 naar **0,28**.
  *Geprobeerd en verworpen:* de test "beide kanten van de lijn gelijk" versoepelen voor vouwen. Gemeten bleken de afgewezen lijnen met een groot verschil de boven- en onderrand van de illustratie te zijn, dus terecht afgewezen.
- **Verticale kras werd als kaderlijn weggegooid:** een kaarsrechte verticale lijn gold altijd als kader van de print. Nu alleen als beide kanten ook echt verschillen (`VAR_FRAME_MIN_ASYM = 0.3`); een kader scheidt twee vlakken, een kras niet. De bestaande test "in elke opname even zichtbaar = print" blijft gelden.
- **Valse meldingen in de databankvergelijking** (zichtbaar op de oude Aurora-scan met databankkaart):
  - deukjes midden op een al gevonden kras of kreuk tellen niet meer;
  - streepjes langs de kaartrand tellen niet;
  - een kaarsrechte lijn exact langs de kaartas (randje van het zilveren tekstvak) is print, geen vouw: een echte vouw golft altijd een beetje.

**Gewijzigde bestanden / instellingen:** `databank.py`, `schade.py`, `config.py` (`CREASE_MIN_RIDGE = 0.28`, nieuw `VAR_FRAME_MIN_ASYM = 0.3`)

**Resultaat:**

| Scan | Resultaat |
|---|---|
| Aurora 7/12 (geen databank) | kreuk van rand tot rand + 3 krassen, waaronder de verticale; eerst alleen krasstukjes en geen kreuk |
| Aurora 3/12 (met databank) | kreuk + krassen, geen valse deuken of kreuk meer |
| Hippopotas / Hawlucha / Rowlet | ongewijzigd 6,2 / 9,9 / 9,8, nu bij elke run hetzelfde |

**Open punten**
- De **twee deukjes in de bol** worden nog niet gevonden. Het onderste is maar in één van de 15 opnames zichtbaar en scoort 8,4 bij een drempel van 16; glinsteringen van de holo halen ook ≈8. De drempel verlagen zou holo-glans als deuken melden.
- Hoofdoorzaak is de **beeldkwaliteit** van de scan van 7/12 tegenover die van 3/12:

  | Scan | Scherpte-index | Kaarthoogte in beeld | Overbelichte pixels |
  |---|---|---|---|
  | Aurora 3/12 | 1,40 | 1102 px | 14,7 % |
  | Aurora 7/12 | 0,65 | 981 px | 21,4 % |

  Actie: belichting op −5 (in `config.py` stond −4), opnieuw scherpstellen met `f`/`F`, en nagaan waarom de kaart kleiner in beeld staat (camerahouder of plaat verschoven?).
- De korte bovenste schuine kras op de Aurora wordt nog gemist.

---

## Sjabloon voor een nieuw item

```markdown
### N. <korte titel>
**Datum:** JJJJ-MM-DD  **Type:** hardware / firmware / software

**Wat**
- ...

**Waarom:** ...

**Gewijzigde bestanden / instellingen:** `bestand.py`, `CONFIG_WAARDE = ...`

**Resultaat:** ...

**Open punten:** ...
```
