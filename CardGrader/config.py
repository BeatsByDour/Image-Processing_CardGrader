"""Instellingen van de card grader. Waarden die je zelf afstelt: CAM_FOCUS, CAM_EXPOSURE, DETECT_ROI,
SERVO_FLAT_DEG, TILT_OFFSET_DEG en LED_NAMES."""

# --------------------------------------------------------------------------------------------------------------
# Kaart en camera
# --------------------------------------------------------------------------------------------------------------
CARD_W = 750
CARD_H = 1050
PX_PER_MM = 750 / 63.0         # schaal van de genormaliseerde kaart
CAMERA_ROTATION = "cw"    # camerabeeld rechtzetten: "none", "cw", "ccw" of "180"
CAM_FOCUS = 185    # vaste focus (bv. 140); None = autofocus. Zoek de waarde in het live beeld met f/F (s = opslaan)
CAM_EXPOSURE = -4    # vaste belichting (Windows/DirectShow meestal -4 .. -8); None = automatisch
# Zoekgebied voor de kaart in het (rechtgezette) camerabeeld: (links, boven, rechts, onder) als fractie van de
# beeldbreedte/-hoogte. Het gele kader in het live beeld toont dit gebied: schuif de getallen tot het net rond de
# plaat ligt. None = overal zoeken.
DETECT_ROI = (0.07, 0.17, 0.93, 0.81)
LIVE_SCALE = 2.0               # vergroting van het live venster (1.0 = zoals vroeger; te hoog voor het scherm -> 1.5)
LIVE_DETECT_SIDE = 960         # px (lange zijde) waarop de live kaartdetectie werkt (was 640; hoger = nauwkeuriger, trager)
DISPLAY_MAX = (0, 0)       # (breedte, hoogte) voor vensters; (0, 0) = automatisch van het scherm
DARK_V_MAX = 70        # kaart op de zwarte plaat: helderheid (0-255) onder deze waarde geldt als 'plaat'
# Vlakheid van de kaart (afwijking van de randen t.o.v. een rechte lijn, als fractie van de kaartbreedte)
FLATNESS_WARN = 0.008          # boven 0,8%: kaart gebogen/golvend -> warp en centrering minder betrouwbaar
DETAIL_WARN = 1.2              # scherpte-index (fijn detail) waaronder gewaarschuwd wordt; scherpe Aurora-scans ~1.55
REPORT_DIR = "reports"

# --------------------------------------------------------------------------------------------------------------
# Rig: servo + LED's
# --------------------------------------------------------------------------------------------------------------
RIG_BAUD = 115200
SERVO_FLAT_DEG = 75            # servohoek waarbij de plaat horizontaal ligt (meet dit met: python hardware.py --rig serial:COM9 --servo 90)
SERVO_SIGN = 1                 # +1 of -1: draairichting van de servo t.o.v. de kantelhoek
SERVO_GEAR = 1.0               # kantelhoek van de plaat per graad servo (1.0 = directe aandrijving)
SERVO_MIN_DEG = 40             # veiligheidsgrenzen: de firmware weigert hoeken buiten dit bereik
SERVO_MAX_DEG = 140
TILT_ANGLES = (-20, 0, 20)      # kantelhoeken (graden); 0 = referentie
TILT_OFFSET_DEG = 0.0          # plaat ligt bij SERVO_FLAT_DEG nog niet waterpas: alle kantelhoeken + dit
TILT_LIGHT = "diffuse"         # licht tijdens de kantelreeks: "diffuse" (alle LED's zacht) of de naam van een LED
SCAN_RELEASE_SERVO = False     # servo loslaten tijdens elke opname (minder getril, maar de plaat kan iets zakken)
RIG_SETTLE_S = 0.6             # wachttijd na een kantelbeweging (trillingen laten uitdoven)
# Volgorde = LED-uitgang 1..4 van de firmware (LED_PINS[0..3]); de naam = de kant van de kaart waar die LED staat
# in het RECHTGEZETTE camerabeeld (kaartbovenkant boven). Gemeten op de scan van 3/12: uitgang 1 = onder,
# 2 = links, 3 = boven, 4 = rechts. Controle: live beeld, toets 'l' -> het licht moet van de getoonde kant komen.
LED_NAMES = ("bottom", "left", "top", "right")
LED_DIFFUSE_LEVEL = 160        # niveau (0-255) van alle LED's samen: de verlichting voor live beeld, referentie en kantelreeks
LED_DIRECTIONAL_LEVEL = 255    # niveau van een enkele LED voor strijklicht
LED_SETTLE_S = 0.5             # wachttijd na het schakelen van LED's (automatische belichting laten bijkomen)
LED_GAIN = {"left": 1.0, "right": 1.0, "top": 1.0, "bottom": 1.0}   # per-LED correctie als een LED feller/zwakker is
LED_LIVE_ON = True     # LED's altijd aan tijdens het live beeld (de kap houdt ander licht buiten)
LED_MIN_DIFFERENCE = 0.02   # minimaal relatief helderheidsverschil tussen tegenoverliggende LED-opnames, anders genegeerd
AMBIENT_MIN_LED_CONTRAST = 0.24   # LED links/rechts en boven/onder moeten minstens zo veel verschil geven (anders: te veel omgevingslicht)

# --------------------------------------------------------------------------------------------------------------
# Centrering (meting van de printrand via randovergang-profiel)
# --------------------------------------------------------------------------------------------------------------
CENTER_SCAN_FRAC = 0.14        # zoek de rand binnen 14% van de korte zijde
CENTER_INSET = 5               # negeer de buitenste px (uitlijnfout van de warp)
CENTER_PERCENTILE = 25         # laag percentiel: tekst/holo-patronen vallen weg
CENTER_PEAK_FRAC = 0.35        # pieksterkte t.o.v. max in het zoekvenster
CENTER_DEPART_THR = 25.0   # Lab-afstand tot de randkleur waarbij het binnenkader begint (centrering)

# --------------------------------------------------------------------------------------------------------------
# Witte randen
# --------------------------------------------------------------------------------------------------------------
BORDER_MARGIN = 0.025          # breedte randzone als fractie van de korte zijde (~19 px)
CARD_CORNER_RADIUS = 0.04      # afronding van de kaarthoeken (fractie van de breedte)
WHITE_OUTER_TOUCH = 4          # een witte vlek moet de buitenste 4 px van de kaartrand raken (anders: onderdeel van de print)
EDGE_INSET = 1                 # buitenste px negeren (uitlijnfout warp / achtergrondrand)
WHITE_S_MAX = 30
WHITE_V_MIN = 205
WHITE_MIN_AREA = 25           # minimale oppervlakte witvlek (px)
WHITE_CONTRAST = 22           # wit moet zoveel helderder zijn dan de randkleur net erachter (V)
WHITE_REF_DEPTH = (12, 26)    # diepte (px vanaf de rand) waar de referentie-randkleur gemeten wordt
WHITE_SAT_REF_MIN = 90     # rand geldt als "gekleurd" boven deze verzadiging (0-255)
WHITE_SAT_FRAC = 0.35      # wit op gekleurde rand: verzadiging lager dan deze fractie van de randkleur
WHITE_SAT_V_FRAC = 0.75    # ...en niet donkerder dan deze fractie van de randhelderheid (geen schaduw/achtergrond)

# --------------------------------------------------------------------------------------------------------------
# Opnames onderling uitlijnen
# --------------------------------------------------------------------------------------------------------------
STACK_ALIGN_ITERS = 60         # ECC-iteraties voor onderlinge uitlijning

# --------------------------------------------------------------------------------------------------------------
# Krassen en kreuken (alle opnames: kantelingen x LED's)
# --------------------------------------------------------------------------------------------------------------
STACK_SEED_FACTOR = 1.6        # zaadpunten moeten de krasdrempel x deze factor halen (hysterese)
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
VAR_MAX_ASYM = 0.6        # lijn met zo veel verschil tussen beide kanten = printrand (bol, kader), geen kras/kreuk
CREASE_MIN_FRAC = 0.35    # kreuk: aaneengesloten lijn over minstens dit deel van de kaartbreedte/-hoogte
CREASE_MIN_RIDGE = 0.35   # kreuk moet in het mediaanbeeld zoveel lichter zijn dan zijn omgeving
CREASE_MIN_SPAN = 0.75    # kreuk moet minstens dit deel van de kaart overspannen en een kaartrand raken
VAR_GLINT_MIN = 0.25           # kras moet in minstens een opname zoveel lichter zijn dan zijn omgeving
VAR_MAX_ASYM_SCRATCH = 0.28  # kras: beide kanten gelijk; hoger = rand van een gedrukte vorm (bol, boog) -> geen kras
VAR_DEV_MIN_FRAMES = 9         # vanaf zoveel opnames: krasfilter 'frame_dev' (minder: 'absridge_range')
VAR_DEV_SCORE_THR = 6.0        # krasdrempel (lokale ruis) voor 'frame_dev'
VAR_DEV_MAX_ASYM = 0.45        # max verschil tussen beide kanten van een kras (hoger = printrand)
VAR_DEV_MIN_LEN = 36           # px: kortste stukje kras dat als begin telt
VAR_DEV_MIN_FINAL_LEN = 80     # px (~6.7 mm): kras na het natrekken minstens zo lang (letters/printstukjes vallen weg)
VAR_DEV_MAX_CHROMA = 9.0       # 'frame_dev': krassen glimmen wit/grijs; gekleurde lijnen (holo-bogen) zijn print
VAR_DEV_PRINT_MIN = 99.0       # (uit) diepe witte krassen zijn in ELKE opname zichtbaar; dit filter gooide ze weg
VAR_DEV_PRINT_RATIO = 2.2      # ... en overal ongeveer even licht (max/min <= dit) = gedrukte lijn, geen kras
CREASE_MIN_DEV = 2.2           # kreuk (met alle opnames): mediaan krasfilter-score langs de lijn (echte vouw ~3.2, printboog ~1.3)
VAR_DEV_MAX_ASYM_LONG = 0.45   # ... maar een lange kras (>= VAR_DEV_LONG_LEN) mag deels langs print lopen
VAR_DEV_LONG_LEN = 200         # px
VAR_DEV_ABS_NOISE = 0.04       # ondergrens ruisschaal per opname (log-eenheden) voor 'frame_dev'
VAR_DEV_Z_FLOOR = 1.3           # ondergrens ruis in de eindscore ("frame_dev"; holo-kaart ~1.8-2.5, matte kaart lager)

# --------------------------------------------------------------------------------------------------------------
# Deuken
# --------------------------------------------------------------------------------------------------------------
DENT_EDGE_MARGIN = 0.07        # randstrook (fractie korte zijde) waar deuken niet gezocht worden
DENT_NOISE_SIGMA = 60      # px, grootte van het gebied voor de lokale ruisschatting
DENT_BLOB_MIN_FRAMES = 9       # vanaf zoveel opnames: nieuwe deukdetectie (minder: deuken niet gemeten)
DENT_BLOB_SCALES = ((2.5, 8.0), (4.0, 12.0))   # bandfilters (px): plekjes van ~1-4 mm
DENT_BLOB_TOL = 2              # px uitlijntolerantie
DENT_BLOB_THR = 16.0           # deukdrempel (eenheden lokale ruis, min. DENT_BLOB_ABS_NOISE); echte deuk ~18-21, print/holo <= ~14
DENT_BLOB_MAX_SIZE = 90        # px: grotere plekken zijn geen deukje (holo-reflectie)
DENT_BLOB_MAX_ASPECT = 3.5     # langer/smaller dan dit = lijn (kras/kreuk), geen deuk
DENT_BLOB_MERGE = 35           # px: plekjes dichter bij elkaar = een deuk
DENT_SHORT_SCRATCH = 120       # px: een korter 'krasje' dwars door een deuk hoort bij die deuk
DENT_BLOB_ABS_NOISE = 0.05     # ondergrens ruis (log-eenheden) voor de deukscore: matte kaarten niet opblazen

# --------------------------------------------------------------------------------------------------------------
# Kaartherkenning + databank
# --------------------------------------------------------------------------------------------------------------
DATABANK_DIR = "database"     # map met de perfecte kaarten: database/<set>/<set>-<nummer> <naam>.png
USE_DATABANK = True            # False: geen herkenning/validatie
USE_OCR = "auto"               # "auto" = tekst lezen alleen als de beeldvergelijking twijfelt; True = altijd; False = nooit
TESSERACT_CMD = None           # pad naar tesseract.exe als het niet op de standaardplek staat
OCR_NUMBER_BOX = (0.02, 0.915, 0.98, 0.985)   # (links, boven, rechts, onder) als fractie van de kaart: nummer + set
OCR_NAME_BOX = (0.04, 0.025, 0.72, 0.125)     # naam bovenaan
ID_MIN_INLIERS = 40            # minimum overeenkomende beeldpunten om een databankkaart te aanvaarden
ID_SHORTLIST = 8               # zoveel beste kandidaten uit de voorselectie worden exact gecontroleerd
ID_MIN_COVERAGE = 0.5          # overeenkomsten moeten over minstens de helft van de kaart verspreid liggen

# --------------------------------------------------------------------------------------------------------------
# Controle van gevonden fouten tegen de databankkaart
# --------------------------------------------------------------------------------------------------------------
VAL_LINE_RATIO = 2.0           # kras/kreuk = print als de print daar zoveel sterker een lijn heeft dan rondom
VAL_LINE_ABS = 2.5             # ... en minstens zoveel keer de gewone lijnsterkte van de print
VAL_BLOB_RATIO = 3.0           # deuk = print als de print daar zoveel sterker een stip/vlek heeft dan rondom
VAL_BLOB_ABS = 3.0
VAL_WHITE_DV = 20              # witte slijtage: scan zoveel lichter (V, 0-255) dan de print op die plek
VAL_WHITE_SAT_FRAC = 0.6       # ... of verzadiging lager dan deze fractie van de (gekleurde) print
VAL_WHITE_FRAC = 0.35          # witte vlek blijft als minstens dit deel van de pixels echte slijtage is
