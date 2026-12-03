# Vaste kaartafmetingen na perspective transform (verhouding ± 63:88)
CARD_W = 750
CARD_H = 1050

# Centrering (meting van de printrand via randovergang-profiel)
CENTER_SCAN_FRAC = 0.14        # zoek de rand binnen 14% van de korte zijde
CENTER_INSET = 5               # negeer de buitenste px (uitlijnfout van de warp)
CENTER_PERCENTILE = 25         # laag percentiel: tekst/holo-patronen vallen weg
CENTER_PEAK_FRAC = 0.35        # pieksterkte t.o.v. max in het zoekvenster

# Randzone voor witdetectie: smalle strook langs de buitenrand (witte slijtage zit op de rand)
BORDER_MARGIN = 0.025          # breedte randzone als fractie van de korte zijde (~19 px)
CARD_CORNER_RADIUS = 0.04      # afronding van de kaarthoeken (fractie van de breedte)
WHITE_OUTER_TOUCH = 4          # een witte vlek moet de buitenste 4 px van de kaartrand raken (anders: onderdeel van de print)
EDGE_INSET = 1                 # buitenste px negeren (uitlijnfout warp / achtergrondrand)

# Witdetectie (HSV)
WHITE_S_MAX = 30
WHITE_V_MIN = 205
WHITE_MIN_AREA = 25           # minimale oppervlakte witvlek (px)
WHITE_CONTRAST = 22           # wit moet zoveel helderder zijn dan de randkleur net erachter (V)
WHITE_REF_DEPTH = (12, 26)    # diepte (px vanaf de rand) waar de referentie-randkleur gemeten wordt

# Krassen / deuken
SCRATCH_MIN_AREA = 15
SCRATCH_MAX_AREA = 5000
SCRATCH_MIN_ASPECT = 2.5
SCRATCH_DOG_SIGMA1 = 1.0
SCRATCH_DOG_SIGMA2 = 3.0
SCRATCH_OTSU_SCALE = 0.85      # fractie van Otsu-drempel (lager = gevoeliger)
SCRATCH_EDGE_MARGIN = 0.04     # negeer pixels vlak langs de kaartrand

# Rapport
REPORT_DIR = "reports"
# Vlakheid van de kaart (afwijking van de randen t.o.v. een rechte lijn, als fractie van de kaartbreedte)
FLATNESS_WARN = 0.008          # boven 0,8%: kaart gebogen/golvend -> warp en centrering minder betrouwbaar


# ------------------------------------------------------------------ Rig (servo + LED's)
RIG_BAUD = 115200
SERVO_FLAT_DEG = 75            # servohoek waarbij de plaat horizontaal ligt (meet dit met: python rig.py --servo 90)
SERVO_SIGN = 1                 # +1 of -1: draairichting van de servo t.o.v. de kantelhoek
SERVO_GEAR = 1.0               # kantelhoek van de plaat per graad servo (1.0 = directe aandrijving)
SERVO_MIN_DEG = 40             # veiligheidsgrenzen: de firmware weigert hoeken buiten dit bereik
SERVO_MAX_DEG = 140
TILT_ANGLES = (-20, 0, 20)      # kantelhoeken (graden); 0 = referentie
LED_NAMES = ("left", "right", "top", "bottom")   # Nano: left=D3, right=D5, top=D6, bottom=D10 (kant van de kaart in het rechtgezette camerabeeld)
LED_DIFFUSE_LEVEL = 160        # niveau (0-255) van alle LED's samen: de verlichting voor live beeld, referentie en kantelreeks
LED_DIRECTIONAL_LEVEL = 255    # niveau van een enkele LED voor strijklicht
RIG_SETTLE_S = 0.6             # wachttijd na een kantelbeweging (trillingen laten uitdoven)
LED_SETTLE_S = 0.5             # wachttijd na het schakelen van LED's (automatische belichting laten bijkomen)

# Meerhoeken-krasdetectie
STACK_DOG_SIGMA = (1.0, 3.0)   # dunne-lijnenfilter (px in genormaliseerde kaart)
STACK_REF_QUANTILE = 0.3       # referentie = lage/hoge kwantielen over de hoeken (kras mag in een paar hoeken zichtbaar zijn)
STACK_NOISE_SIGMA = 18.0       # schaal (px) waarop de lokale ruis wordt geschat (holo-vlakken krijgen zo een hogere drempel)
STACK_SCORE_THR = 6.0          # residu moet zoveel keer de lokale ruis zijn
STACK_MIN_LEN = 22             # minimale lengte van een kras (px; ~2 mm)
STACK_EDGE_DILATE = 4          # px rond vaste printranden die genegeerd worden (uitlijnrest)
STACK_ALIGN_ITERS = 60         # ECC-iteraties voor onderlinge uitlijning

# Deukdetectie (verhoudingsbeeld van tegenover elkaar liggende LED's)
DENT_HIGHPASS_SIGMA = 40.0     # trekt de gladde lichtverloop er af
DENT_SMOOTH_SIGMA = 4.0
DENT_SCORE_THR = 5.0           # in eenheden van de robuuste ruis (MAD)
DENT_MIN_AREA = 450            # px (~3 mm2; 1 mm2 = 142 px)

# Scan (rigopname)
TILT_LIGHT = "diffuse"         # licht tijdens de kantelreeks: "diffuse" (alle LED's zacht) of de naam van een LED
SCAN_RELEASE_SERVO = False     # servo loslaten tijdens elke opname (minder getril, maar de plaat kan iets zakken)
STACK_EDGE_GRAD = 0.04         # gradient (per px) waarboven een vaste printrand wordt genegeerd
STACK_SEED_FACTOR = 1.6        # zaadpunten moeten STACK_SCORE_THR x deze factor halen (hysterese)
DENT_EDGE_MARGIN = 0.07        # randstrook (fractie korte zijde) waar deuken niet gezocht worden
DENT_CREASE_LEN = 70           # langgerekte structuur langer dan dit (px) heet 'kreuk' in plaats van 'deuk'
PX_PER_MM = 750 / 63.0         # schaal van de genormaliseerde kaart
SCRATCH_USE_LED_FRAMES = True   # LED-opnames (tilt 0) ook meenemen in de meerhoeken-krasdetectie
STACK_LINE_LEN = 21   # lengte (px) van het lijnfilter in de meerhoeken-krasdetectie
LEDS_PRESENT = True    # False: geen LED's aangesloten -> geen LED-opnames, deuken worden overgeslagen (niet "0 deuken" gemeld)
DARK_PLATE = True      # kaart ligt op een zwarte plaat: zoek de kaart als lichte vlek binnen het donkere vlak
DARK_V_MAX = 70        # helderheid (0-255) onder deze waarde geldt als 'plaat'
STACK_ALIGN_TOL = 0      # px tolerantie voor uitlijnfouten tussen opnames (krasdetectie)
STACK_ALIGN_HOMOGRAPHY = True   # extra perspectiefverfijning bij het uitlijnen van opnames
LED_MIN_DIFFERENCE = 0.02   # minimaal relatief helderheidsverschil tussen tegenoverliggende LED-opnames, anders genegeerd
STACK_SOFT_EDGE = False       # printranden zacht onderdrukken i.p.v. volledig maskeren (anders vallen kreuken weg)
STACK_SOFT_EDGE_GRAD = 0.08   # gradiënt waarbij een printrand voor de helft meetelt
CAM_FOCUS = 190    # vaste focus (bv. 140); None = autofocus. Zoek de waarde met live_scan.py en f/F
CAM_EXPOSURE = -10    # vaste belichting (Windows/DirectShow meestal -4 .. -8); None = automatisch
DENT_LOCAL_NOISE = True    # deukdrempel aanpassen aan lokale ruis (holo-vlakken geven anders nepdeuken)
DENT_NOISE_SIGMA = 60      # px, grootte van het gebied voor de lokale ruisschatting
DENT_LINK_DIST = 350   # px: deukjes binnen deze afstand die op een lijn liggen worden samen een kreuk
DENT_LINE_TOL = 20     # px: max afwijking van de rechte lijn
# --- krassen: variatie-methode (standaard) ---
SCRATCH_METHOD = "variation"   # "variation" (dunne lijn die per opname anders oplicht) of "residual" (oude methode)
VAR_RIDGE_SIGMA = 1.5          # px, dikte van de lijnen waarop gezocht wordt
VAR_LINE_LEN = 41              # px, lengte van het lijnfilter
VAR_SCORE_THR = 6.0            # in eenheden van de lokale ruis
VAR_MIN_LEN = 50               # px (~5 mm): kortere lijnen tellen niet
VAR_MIN_ASPECT = 4.0           # lengte/breedte
VAR_NOISE_SIGMA = 60           # px, gebied voor de lokale ruisschatting
VAR_EDGE_MARGIN = 0.05         # randstrook (fractie breedte) die genegeerd wordt
VAR_JOIN_GAP = 90             # px: onderbroken stukken van dezelfde kras binnen deze afstand samenvoegen
VAR_MAX_CHROMA = 20.0         # lijnen met meer kleur dan dit zijn print (holo-boog), geen kras: krassen glimmen wit
VAR_TRACE_FRAC = 0.3          # krassen/kreuken natrekken tot de score onder deze fractie van de drempel zakt
WHITE_SAT_REF_MIN = 90     # rand geldt als "gekleurd" boven deze verzadiging (0-255)
WHITE_SAT_FRAC = 0.35      # wit op gekleurde rand: verzadiging lager dan deze fractie van de randkleur
WHITE_SAT_V_FRAC = 0.75    # ...en niet donkerder dan deze fractie van de randhelderheid (geen schaduw/achtergrond)
LED_AT_TILTS = True    # per kantelhoek ook elke LED apart fotograferen (meer lichtrichtingen = volledigere krassen)
DENT_MIN_DIPOLE = 0.45  # deuk moet een lichte EN donkere flank hebben (0..1); witte/glanzende printvlekken vallen weg
CENTER_DEPART_THR = 25.0   # Lab-afstand tot de randkleur waarbij het binnenkader begint (centrering)
VAR_MAX_ASYM = 0.6        # lijn met zo veel verschil tussen beide kanten = printrand (bol, kader), geen kras/kreuk
CREASE_MIN_FRAC = 0.35    # kreuk: aaneengesloten lijn over minstens dit deel van de kaartbreedte/-hoogte
CREASE_MIN_RIDGE = 0.35   # kreuk moet in het mediaanbeeld zoveel lichter zijn dan zijn omgeving
CREASE_MIN_SPAN = 0.75    # kreuk moet minstens dit deel van de kaart overspannen en een kaartrand raken
DENT_MIN_VALID = 0.85      # deuk alleen als het gebied eromheen grotendeels meetbaar is (niet te donker/verzadigd)
DISPLAY_MAX = (0, 0)       # (breedte, hoogte) voor vensters; (0, 0) = automatisch van het scherm
CAMERA_ROTATION = "auto"   # "auto" (liggende plaat -> draaien), "none", "cw", "ccw", "180"
CAMERA_ROTATION_AUTO_DIR = "ccw"  # richting bij "auto": kaartbovenkant staat rechts in beeld -> "ccw"
VAR_FILTER = "frame_dev"   # krasfilter: "frame_dev" (nieuw, >= VAR_DEV_MIN_FRAMES opnames; anders automatisch "absridge_range")
VAR_GLINT_MIN = 0.25           # kras moet in minstens een opname zoveel lichter zijn dan zijn omgeving
CREASE_MIN_SLOPE = 3.0     # kreuk moet in het LED-hellingsbeeld zoveel sterker zijn dan de achtergrond (gedrukte lijnen zijn vlak)
DENT_MAX_PRINT_EDGE = 2.2   # deuk op een sterke printrand (illustratiekader e.d.) is vals
LED_GAIN = {"left": 1.0, "right": 1.0, "top": 1.0, "bottom": 1.0}   # per-LED correctie als een LED feller/zwakker is
LED_LIVE_ON = True     # LED's altijd aan tijdens het live beeld (de kap houdt ander licht buiten)
VAR_MAX_ASYM_SCRATCH = 0.28  # kras: beide kanten gelijk; hoger = rand van een gedrukte vorm (bol, boog) -> geen kras

# --- nieuwe kras-/deukdetectie over ALLE opnames (kantelingen x LED's) ---
USE_LED_TILT_FRAMES = True     # LED-opnames bij gekantelde plaat ook gebruiken (meer licht-/kijkhoeken)
VAR_DEV_MIN_FRAMES = 9         # vanaf zoveel opnames: nieuwe krasfilter 'frame_dev' (anders de oude)
VAR_DEV_SCORE_THR = 6.0        # krasdrempel (lokale ruis) voor 'frame_dev'
VAR_DEV_MAX_ASYM = 0.45        # max verschil tussen beide kanten van een kras (hoger = printrand)
VAR_DEV_MIN_LEN = 36           # px: kortste stukje kras dat als begin telt
VAR_DEV_MIN_FINAL_LEN = 80     # px (~6.7 mm): kras na het natrekken minstens zo lang (letters/printstukjes vallen weg)
DENT_BLOB_MIN_FRAMES = 9       # vanaf zoveel opnames: nieuwe deukdetectie (anders de oude LED-hellingmethode)
DENT_BLOB_SCALES = ((2.5, 8.0), (4.0, 12.0))   # bandfilters (px): plekjes van ~1-4 mm
DENT_BLOB_TOL = 2              # px uitlijntolerantie
DENT_BLOB_THR = 16.0           # deukdrempel (eenheden lokale ruis, min. DENT_BLOB_ABS_NOISE); echte deuk ~18-21, print/holo <= ~14
DENT_BLOB_MAX_SIZE = 90        # px: grotere plekken zijn geen deukje (holo-reflectie)
DENT_BLOB_MAX_ASPECT = 3.5     # langer/smaller dan dit = lijn (kras/kreuk), geen deuk
DENT_BLOB_MERGE = 35           # px: plekjes dichter bij elkaar = een deuk
VAR_DEV_MAX_CHROMA = 9.0       # 'frame_dev': krassen glimmen wit/grijs; gekleurde lijnen (holo-bogen) zijn print
DENT_SHORT_SCRATCH = 120       # px: een korter 'krasje' dwars door een deuk hoort bij die deuk
VAR_DEV_PRINT_MIN = 99.0       # (uit) diepe witte krassen zijn in ELKE opname zichtbaar; dit filter gooide ze weg
VAR_DEV_PRINT_RATIO = 2.2      # ... en overal ongeveer even licht (max/min <= dit) = gedrukte lijn, geen kras
AMBIENT_MIN_LED_CONTRAST = 0.24   # LED links/rechts en boven/onder moeten minstens zo veel verschil geven (anders: te veel omgevingslicht)
CREASE_MIN_DEV = 2.2           # kreuk (met alle opnames): mediaan krasfilter-score langs de lijn (echte vouw ~3.2, printboog ~1.3)
VAR_DEV_MAX_ASYM_LONG = 0.45   # ... maar een lange kras (>= VAR_DEV_LONG_LEN) mag deels langs print lopen
VAR_DEV_LONG_LEN = 200         # px
VAR_DEV_ABS_NOISE = 0.04       # ondergrens ruisschaal per opname (log-eenheden) voor 'frame_dev'
VAR_DEV_Z_FLOOR = 1.3           # ondergrens ruis in de eindscore ("frame_dev"; holo-kaart ~1.8-2.5, matte kaart lager)
DENT_BLOB_ABS_NOISE = 0.05     # ondergrens ruis (log-eenheden) voor de deukscore: matte kaarten niet opblazen
DETAIL_WARN = 1.2              # scherpte-index (fijn detail) waaronder gewaarschuwd wordt; scherpe Aurora-scans ~1.55
