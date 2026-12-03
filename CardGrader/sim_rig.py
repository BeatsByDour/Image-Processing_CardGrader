"""
Gesimuleerde rig + camera, om de hele scanketen zonder hardware te testen.

LET OP: dit is een MODEL, geen meting.
  - Deuken: Lambert-schaduw op een hoogteveld (natuurkundig consistent; de verhoudingsmethode is hier exact).
  - Krassen: een eenvoudig glintmodel (een kras licht alleen op onder een bepaalde kantelhoek en lichtrichting).
  - Holo: een verzonnen hoekafhankelijke textuur om de nepdetecties te toetsen.
De gevoeligheid in het echt hangt af van je camera, lampen en kaart; stel drempels af op echte opnames.
"""
GLINT_GAIN = 0.35   # sterkte van krasglinten in de simulatie (test met 0.35 zwak ... 1.0 sterk)
import cv2
import numpy as np

import config as C
from rig import Rig

W, H = C.CARD_W, C.CARD_H
PX_MM = C.PX_PER_MM
ELEV = np.radians(25.0)                                    # LED-hoogte boven het kaartvlak
LED_DIR = {   # richting NAAR het licht (x rechts, y omlaag, z naar de camera)
    "left":   (-np.cos(ELEV), 0.0, np.sin(ELEV)),
    "right":  (np.cos(ELEV), 0.0, np.sin(ELEV)),
    "top":    (0.0, -np.cos(ELEV), np.sin(ELEV)),
    "bottom": (0.0, np.cos(ELEV), np.sin(ELEV)),
}
LED_AZ = {"left": np.pi, "right": 0.0, "top": -np.pi / 2, "bottom": np.pi / 2}

DEFAULT_DEFECTS = {
    # (x1, y1, x2, y2, kantelhoek waarbij hij oplicht, sterkte)
    "scratches": [(150, 300, 330, 345, 7.0, 0.55),
                  (500, 820, 520, 885, -7.0, 0.50),
                  (90, 860, 270, 880, 14.0, 0.60)],
    # (x, y, sigma in mm, diepte in mm)
    "dents": [(250, 830, 2.5, 0.12), (580, 400, 1.5, 0.06)],
}


class SimWorld:
    def __init__(self, albedo_bgr, defects=None, holo=None, seed=0):
        """holo: None | 'border' | 'full' (hoekafhankelijke textuur)."""
        self.rng = np.random.default_rng(seed)
        self.alb = (albedo_bgr.astype(np.float32) / 255.0) ** 2.2          # lineair licht
        self.defects = defects if defects is not None else {"scratches": [], "dents": []}
        self.holo = holo
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        self.xx, self.yy = xx, yy
        hgt = np.zeros((H, W), np.float32)
        for (x, y, sig_mm, depth_mm) in self.defects.get("dents", []):
            s = sig_mm * PX_MM
            hgt -= depth_mm * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * s * s))
        self.hx = np.gradient(hgt, axis=1) * PX_MM                          # dimensieloze helling
        self.hy = np.gradient(hgt, axis=0) * PX_MM
        self.groove = []
        for (x1, y1, x2, y2, t0, amp) in self.defects.get("scratches", []):
            d = self._seg_dist(x1, y1, x2, y2)
            self.groove.append((np.exp(-d ** 2 / (2 * 1.1 ** 2)).astype(np.float32),
                                np.arctan2(y2 - y1, x2 - x1), t0, amp))
        band = np.minimum(np.minimum(xx, W - 1 - xx), np.minimum(yy, H - 1 - yy)) / (0.06 * W)
        self.border_band = np.clip(1.0 - band, 0, 1).astype(np.float32)
        self.fall = {n: self._falloff(n) for n in C.LED_NAMES}

    def _seg_dist(self, x1, y1, x2, y2):
        px, py = self.xx - x1, self.yy - y1
        dx, dy = x2 - x1, y2 - y1
        t = np.clip((px * dx + py * dy) / (dx * dx + dy * dy + 1e-9), 0, 1)
        return np.hypot(px - t * dx, py - t * dy)

    def _falloff(self, name):
        u, v = self.xx / W, self.yy / H
        return {"left": 1 - 0.35 * u, "right": 0.65 + 0.35 * u, "top": 1 - 0.35 * v, "bottom": 0.65 + 0.35 * v}[name].astype(np.float32)

    def render(self, tilt_deg, levels):
        """Lineair kaartbeeld (H, W, 3) voor een kantelhoek en LED-niveaus {naam: 0-255}."""
        t = np.radians(tilt_deg)
        nx, ny, nz = -self.hx, -self.hy, np.ones_like(self.hx)
        n = np.sqrt(nx ** 2 + ny ** 2 + nz ** 2)
        nx, ny, nz = nx / n, ny / n, nz / n
        wy = ny * np.cos(t) - nz * np.sin(t)                               # rotatie om de x-as
        wz = ny * np.sin(t) + nz * np.cos(t)
        wx = nx
        shade = np.full((H, W), 0.03, np.float32)
        glint = np.zeros((H, W), np.float32)
        for name, level in levels.items():
            if level <= 0:
                continue
            e = level / 255.0
            lx, ly, lz = LED_DIR[name]
            shade += e * self.fall[name] * np.maximum(0, wx * lx + wy * ly + wz * lz)
            for (g, theta, t0, amp) in self.groove:
                a = amp * abs(np.sin(LED_AZ[name] - theta)) * np.exp(-((tilt_deg - t0) ** 2) / (2 * 5.0 ** 2))
                glint += e * a * g
        phase = 0.22 * tilt_deg + 1.7 * sum(i * (v > 0) for i, v in enumerate(levels.get(n, 0) for n in C.LED_NAMES))
        mod = np.ones((H, W), np.float32)
        if self.holo in ("border", "full"):
            tex = np.sin(0.31 * self.xx + 0.17 * self.yy + phase)
            mod += 0.18 * tex * (self.border_band if self.holo == "border" else 1.0)
        out = self.alb * (shade * mod)[..., None] + glint[..., None] * GLINT_GAIN
        return out


class SimRig(Rig):
    name = "sim"

    def __init__(self):
        super().__init__()
        self.plate = 0.0
        self.version = 0                                                    # verandert bij elke toestandswijziging

    def _move(self, servo_deg):
        self.plate = (servo_deg - C.SERVO_FLAT_DEG) * C.SERVO_SIGN * C.SERVO_GEAR
        self.version += 1

    def _leds(self, vals): self.version += 1
    def _off(self): self.version += 1

    def tilt(self, deg, settle=None): super().tilt(deg, settle=0.0)
    def leds(self, levels, settle=None): super().leds(levels, settle=0.0)


class SimCamera:
    """Geeft 1920x1080 frames van de gesimuleerde rig (kaart in een houder, plaat kantelt om de x-as)."""

    def __init__(self, world, rig, size=(1920, 1080), dist_mm=210.0, f=1900.0, noise=2.0, seed=1,
                 offset_mm=(3.0, -2.0), holder_rot_deg=0.6):
        self.world, self.rig, self.size = world, rig, size
        self.dist, self.f, self.noise = dist_mm, f, noise
        self.offset, self.rot = offset_mm, np.radians(holder_rot_deg)
        self.rng = np.random.default_rng(seed)
        self._cache_key, self._cache = None, None
        self._gain = 1.0

    def _homography(self, tilt_deg):
        t = np.radians(tilt_deg)
        corners = np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], np.float64)
        X, Y = (corners[:, 0] - W / 2) / PX_MM, (corners[:, 1] - H / 2) / PX_MM
        Xr = X * np.cos(self.rot) - Y * np.sin(self.rot) + self.offset[0]
        Yr = X * np.sin(self.rot) + Y * np.cos(self.rot) + self.offset[1]
        Yp, Zp = Yr * np.cos(t), Yr * np.sin(t)
        s = self.f / (self.dist - Zp)
        pts = np.stack([self.size[0] / 2 + Xr * s, self.size[1] / 2 + Yp * s], 1).astype(np.float32)
        return cv2.getPerspectiveTransform(corners.astype(np.float32), pts)

    def read(self):
        rig = self.rig
        key = rig.version
        if key != self._cache_key:
            lin = self.world.render(rig.plate, rig.led_state)
            img = (np.clip(lin, 0, 1) ** (1 / 2.2)) * 255.0
            Hm = self._homography(rig.plate)
            sz = self.size
            warped = cv2.warpPerspective(img.astype(np.float32), Hm, sz, flags=cv2.INTER_LINEAR)
            mask = cv2.warpPerspective(np.full((H, W), 1.0, np.float32), Hm, sz, flags=cv2.INTER_LINEAR)
            bg = np.full((sz[1], sz[0], 3), 26.0, np.float32)
            frame = warped * mask[..., None] + bg * (1 - mask[..., None])
            self._cache = cv2.GaussianBlur(frame, (0, 0), 0.8)
            self._gain = 1.0 + self.rng.uniform(-0.08, 0.08)                # automatische belichting varieert
            self._cache_key = key
        out = self._cache * self._gain + self.rng.normal(0, self.noise, self._cache.shape)
        return True, np.clip(out, 0, 255).astype(np.uint8)


def make_sim(albedo_bgr, defects="default", holo=None, seed=0):
    """Retourneert (rig, camera, wereld). defects: 'default' | None (schone kaart) | eigen dict."""
    d = DEFAULT_DEFECTS if defects == "default" else defects
    world = SimWorld(albedo_bgr, d, holo=holo, seed=seed)
    rig = SimRig()
    cam = SimCamera(world, rig, seed=seed + 1)
    return rig, cam, world
