"""Draws the room as a real place: wooden floor, furniture, dirt and a round robot."""
import math

import numpy as np
import pygame

from env.vacuum_env import MOVES

SS = 2          # supersampling, for smooth edges
CELL = 68 * SS
WALL = 18 * SS
PANEL = 300 * SS
ANGLE = {0: 0.0, 1: 180.0, 2: 270.0, 3: 90.0}  # degrees, clockwise from "up"


def _box(surface, color, rect, radius=0):
    pygame.draw.rect(surface, color, rect, border_radius=int(radius))


def _shade(color, k):
    return tuple(max(0, min(255, int(v * k))) for v in color)


# ---- furniture, drawn in its natural orientation (back/headboard at the top) ----

def _bed(s, w, h):
    _box(s, (117, 78, 50), (0, 0, w, h), 14 * SS)
    _box(s, (90, 58, 36), (0, 0, w, h * .09), 8 * SS)
    _box(s, (240, 236, 228), (w * .06, h * .09, w * .88, h * .86), 12 * SS)
    for x in (.11, .54):
        _box(s, (255, 255, 255), (w * x, h * .13, w * .35, h * .17), 12 * SS)
    _box(s, (78, 121, 167), (w * .06, h * .40, w * .88, h * .55), 12 * SS)
    _box(s, (160, 190, 220), (w * .06, h * .40, w * .88, h * .09), 6 * SS)


def _sofa(s, w, h):
    base = (176, 84, 72)
    _box(s, _shade(base, .75), (0, 0, w, h), 18 * SS)
    _box(s, _shade(base, .9), (0, 0, w, h * .34), 14 * SS)
    seat = (w - 2 * w * .09) / 3
    for i in range(3):
        _box(s, base, (w * .09 + i * seat + 2 * SS, h * .34, seat - 4 * SS, h * .60), 10 * SS)
    for x in (0, w * .91):
        _box(s, _shade(base, 1.12), (x, h * .08, w * .09, h * .88), 9 * SS)


def _table(s, w, h):
    for x in (.10, .90):
        for y in (.10, .90):
            pygame.draw.circle(s, (84, 56, 34), (w * x, h * y), w * .07)
    pygame.draw.ellipse(s, (146, 101, 62), (w * .05, h * .05, w * .9, h * .9))
    pygame.draw.ellipse(s, (172, 124, 80), (w * .10, h * .10, w * .8, h * .8))
    pygame.draw.circle(s, (236, 232, 220), (w * .5, h * .5), w * .12)
    pygame.draw.circle(s, (94, 138, 112), (w * .5, h * .5), w * .07)


def _wardrobe(s, w, h):
    _box(s, (104, 72, 50), (0, 0, w, h), 6 * SS)
    for i in range(2):
        _box(s, (138, 99, 68), (w * (.04 + .48 * i), h * .10, w * .44, h * .80), 4 * SS)
        pygame.draw.circle(s, (230, 200, 120), (w * (.43 + .14 * i), h * .5), 4 * SS)


def _chair(s, w, h):
    _box(s, (70, 92, 104), (w * .14, h * .20, w * .72, h * .70), 12 * SS)
    _box(s, (104, 132, 146), (w * .22, h * .34, w * .56, h * .48), 10 * SS)
    _box(s, (52, 68, 78), (w * .10, h * .06, w * .80, h * .20), 8 * SS)


def _plant(s, w, h):
    pygame.draw.circle(s, (176, 100, 62), (w * .5, h * .5), w * .33)
    pygame.draw.circle(s, (92, 62, 44), (w * .5, h * .5), w * .24)
    for i in range(8):
        a = i * math.tau / 8
        pos = (w * .5 + math.cos(a) * w * .22, h * .5 + math.sin(a) * h * .22)
        pygame.draw.circle(s, (58, 128, 74) if i % 2 else (80, 154, 90), pos, w * .17)
    pygame.draw.circle(s, (104, 176, 104), (w * .5, h * .5), w * .13)


PIECES = {"bed": (_bed, 2, 3), "sofa": (_sofa, 3, 1), "table": (_table, 2, 2),
          "wardrobe": (_wardrobe, 2, 1), "chair": (_chair, 1, 1), "plant": (_plant, 1, 1)}


class Renderer:
    def __init__(self, size):
        pygame.font.init()
        self.size = size
        self.room = size * CELL
        self.width = self.room + 2 * WALL + PANEL
        self.height = self.room + 2 * WALL
        self.surface = pygame.Surface((self.width, self.height))
        self.fonts = {k: pygame.font.Font(None, v * SS) for k, v in
                      (("big", 46), ("mid", 30), ("small", 23))}
        self.background = None

    @staticmethod
    def center(r, c):
        return WALL + (c + .5) * CELL, WALL + (r + .5) * CELL

    # ---- static layer: walls, floor, furniture ----
    def new_room(self, env):
        rng = np.random.default_rng(int(env.obstacles.sum()) + env.pos[0] * 31 + env.pos[1])
        bg = pygame.Surface((self.width, self.height))
        bg.fill((28, 32, 40))
        _box(bg, (214, 205, 192), (0, 0, self.room + 2 * WALL, self.height), 16 * SS)
        floor = pygame.Surface((self.room, self.room))
        plank_h = CELL // 2
        for row in range(self.room // plank_h + 1):
            x = -int(rng.integers(0, 2 * CELL))
            while x < self.room:
                length = int(rng.integers(2 * CELL, 4 * CELL))
                base = _shade((196, 156, 108), rng.uniform(.92, 1.08))
                _box(floor, base, (x, row * plank_h, length, plank_h))
                pygame.draw.rect(floor, (150, 112, 72), (x, row * plank_h, length, plank_h), SS)
                for _ in range(3):  # wood grain
                    gx, gy = x + rng.uniform(0, length), row * plank_h + rng.uniform(5, plank_h - 5)
                    pygame.draw.line(floor, _shade(base, .9), (gx, gy), (gx + CELL * .7, gy), SS)
                x += length
        bg.blit(floor, (WALL, WALL))
        self._rug(bg, rng)
        self._window(bg)
        self._dock(bg, env.pos)

        for name, r, c, w, h in env.furniture:
            draw, cw, ch = PIECES[name]
            piece = pygame.Surface((cw * CELL - 8 * SS, ch * CELL - 8 * SS), pygame.SRCALPHA)
            draw(piece, *piece.get_size())
            if (w, h) == (cw, ch):  # turn the back towards the closer wall
                angle = 0 if r <= self.size - r - h else 180
            else:
                angle = 90 if c <= self.size - c - w else 270
            piece = pygame.transform.rotate(piece, angle)
            x, y = WALL + c * CELL + 4 * SS, WALL + r * CELL + 4 * SS
            shadow = pygame.mask.from_surface(piece).to_surface(setcolor=(0, 0, 0, 60), unsetcolor=(0, 0, 0, 0))
            bg.blit(shadow, (x + 5 * SS, y + 6 * SS))
            bg.blit(piece, (x, y))
        self.background = bg

    def _rug(self, bg, rng):
        w, h = 4 * CELL, 3 * CELL
        x = WALL + int(rng.integers(1, self.size - 4)) * CELL
        y = WALL + int(rng.integers(1, self.size - 3)) * CELL
        rug = pygame.Surface((w, h), pygame.SRCALPHA)
        _box(rug, (72, 112, 124, 200), (0, 0, w, h), 12 * SS)
        for inset, color in ((12, (226, 208, 170, 210)), (26, (72, 112, 124, 210)), (40, (176, 92, 72, 150))):
            pygame.draw.rect(rug, color, (inset * SS, inset * SS, w - 2 * inset * SS, h - 2 * inset * SS),
                             5 * SS, border_radius=8 * SS)
        bg.blit(rug, (x, y))

    def _window(self, bg):
        x, w = WALL + 3 * CELL, 3 * CELL
        _box(bg, (150, 196, 226), (x, 4 * SS, w, WALL - 8 * SS), 3 * SS)
        for k in range(4):
            pygame.draw.line(bg, (250, 250, 250), (x + k * w / 3, 3 * SS), (x + k * w / 3, WALL - 4 * SS), 3 * SS)

    def _dock(self, bg, cell):
        x, y = self.center(*cell)
        _box(bg, (58, 64, 78), (x - CELL * .46, y - CELL * .46, CELL * .92, CELL * .92), 14 * SS)
        pygame.draw.circle(bg, (110, 214, 110), (x, y), CELL * .30, 4 * SS)
        for dx in (-.18, .18):
            _box(bg, (232, 190, 80), (x + dx * CELL - 4 * SS, y + CELL * .32, 8 * SS, 6 * SS), 2 * SS)

    # ---- moving layer ----
    def _dirt(self, kind, r, c):
        rng = np.random.default_rng(r * 101 + c * 7 + kind)
        s = pygame.Surface((CELL, CELL), pygame.SRCALPHA)
        mid = CELL / 2
        if kind == 1:  # dust
            for _ in range(70):
                p = rng.normal(mid, CELL * .17, 2)
                pygame.draw.circle(s, (96, 88, 80, 150), p, rng.uniform(1.5, 4.5) * SS)
        elif kind == 2:  # crumbs
            for _ in range(14):
                p = rng.normal(mid, CELL * .18, 2)
                pts = [p + rng.uniform(-5, 5, 2) * SS for _ in range(4)]
                color = (112, 70, 30) if rng.random() < .5 else (232, 190, 112)
                pygame.draw.polygon(s, color, pts)
        else:  # liquid stain
            for _ in range(7):
                p = rng.normal(mid, CELL * .11, 2)
                pygame.draw.circle(s, (112, 66, 44, 150), p, rng.uniform(.09, .2) * CELL)
        self.surface.blit(s, (WALL + c * CELL, WALL + r * CELL))

    def _robot(self, x, y, angle, spin):
        radius = CELL * .40
        shadow = pygame.Surface((CELL, CELL), pygame.SRCALPHA)
        pygame.draw.circle(shadow, (0, 0, 0, 70), (CELL / 2, CELL / 2), radius)
        self.surface.blit(shadow, (x - CELL / 2 + 4 * SS, y - CELL / 2 + 6 * SS))
        a = math.radians(angle)
        fwd = pygame.Vector2(math.sin(a), -math.cos(a))
        side = pygame.Vector2(-fwd.y, fwd.x)
        centre = pygame.Vector2(x, y)
        for k in (-1, 1):  # spinning side brushes
            hub = centre + fwd * radius * .62 + side * k * radius * .78
            for i in range(3):
                t = spin * k + i * math.tau / 3
                tip = hub + pygame.Vector2(math.cos(t), math.sin(t)) * radius * .45
                pygame.draw.line(self.surface, (240, 196, 60), hub, tip, 3 * SS)
        pygame.draw.circle(self.surface, (44, 48, 58), centre, radius)
        pygame.draw.circle(self.surface, (226, 230, 236), centre, radius * .86)
        pygame.draw.circle(self.surface, (70, 76, 90), centre, radius * .40)
        pygame.draw.circle(self.surface, (80, 220, 200), centre, radius * .17)
        bumper = [centre + pygame.Vector2(math.sin(a + d), -math.cos(a + d)) * radius * .93
                  for d in np.linspace(-1.0, 1.0, 14)]
        pygame.draw.lines(self.surface, (44, 48, 58), False, bumper, 7 * SS)
        pygame.draw.circle(self.surface, (255, 90, 80), centre + fwd * radius * .62, 4 * SS)

    def _text(self, text, font, color, x, y):
        self.surface.blit(self.fonts[font].render(text, True, color), (x, y))

    def _panel(self, hud):
        x, y = self.room + 2 * WALL + 22 * SS, 26 * SS
        white, grey = (236, 240, 246), (146, 156, 172)
        self._text(hud["title"], "big", white, x, y)
        y += 52 * SS
        for label, value, color in (("Battery", hud["battery"], (110, 214, 110)),
                                    ("Dirt cleaned", hud["cleaned"], (90, 184, 240))):
            if label == "Battery" and value < .25:
                color = (240, 100, 80)
            self._text(label, "small", grey, x, y)
            self._text(f"{value:.0%}", "small", white, x + 170 * SS, y)
            _box(self.surface, (52, 58, 72), (x, y + 22 * SS, 220 * SS, 16 * SS), 8 * SS)
            if value > 0:
                _box(self.surface, color, (x, y + 22 * SS, 220 * SS * value, 16 * SS), 8 * SS)
            y += 54 * SS
        for label, value in (("Steps", hud["steps"]), ("Turns", hud["turns"]),
                             ("Collisions", hud["collisions"])):
            self._text(label, "mid", grey, x, y)
            self._text(str(value), "mid", white, x + 190 * SS, y)
            y += 34 * SS
        self._control(x, y + 16 * SS, hud["action"], hud["q"])
        if hud["status"]:
            self._text(hud["status"], "mid", (250, 206, 90), x, self.height - 40 * SS)

    def _control(self, x, y, action, q):
        """D-pad with the chosen move, plus the Q-value of every move for DQN agents."""
        white, grey, idle, active = (236, 240, 246), (146, 156, 172), (52, 58, 72), (90, 184, 240)
        self._text("Control", "small", grey, x, y)
        size = 46 * SS
        cx, cy = x + 110 * SS, y + 72 * SS
        self.dpad = [pygame.Rect((cx + dc * size - size // 2) // SS, (cy + dr * size - size // 2) // SS,
                                 size // SS, size // SS) for dr, dc in MOVES]
        for a, (dr, dc) in enumerate(MOVES):
            centre = pygame.Vector2(cx + dc * size, cy + dr * size)
            _box(self.surface, active if a == action else idle,
                 (centre.x - size * .46, centre.y - size * .46, size * .92, size * .92), 9 * SS)
            fwd, side = pygame.Vector2(dc, dr), pygame.Vector2(-dr, dc)
            pygame.draw.polygon(self.surface, white if a == action else grey,
                                [centre + fwd * size * .22, centre - fwd * size * .14 + side * size * .2,
                                 centre - fwd * size * .14 - side * size * .2])
        y = cy + size + 46 * SS
        if q is None:
            return
        self._text("Q-values", "small", grey, x, y)
        q = [float(v) for v in q]  # pygame rejects NumPy float32 sizes
        low, high = float(np.min(q)), float(np.max(q))
        for a, name in enumerate(("Up", "Down", "Left", "Right")):
            row = y + (26 + 26 * a) * SS
            self._text(name, "small", white if a == action else grey, x, row)
            share = (q[a] - low) / (high - low) if high > low else 1.0
            _box(self.surface, idle, (x + 56 * SS, row + SS, 130 * SS, 12 * SS), 6 * SS)
            _box(self.surface, active if a == action else (110, 120, 140),
                 (x + 56 * SS, row + SS, (10 + 120 * share) * SS, 12 * SS), 6 * SS)
            self._text(f"{q[a]:.2f}", "small", grey, x + 198 * SS, row)

    def draw(self, dirt, path, pos, angle, spin, hud):
        """Return the frame as an RGB array. `pos` is (x, y) in pixels."""
        self.surface.blit(self.background, (0, 0))
        trail = pygame.Surface((self.width, self.height), pygame.SRCALPHA)
        points = [self.center(*p) for p in path] + [pos]
        for a, b in zip(points, points[1:]):
            pygame.draw.line(trail, (255, 250, 232, 255), a, b, int(CELL * .46))
        for p in points:
            pygame.draw.circle(trail, (255, 250, 232, 255), p, CELL * .23)
        trail.set_alpha(58)
        self.surface.blit(trail, (0, 0))
        for r, c in np.argwhere(dirt > 0):
            self._dirt(int(dirt[r, c]), int(r), int(c))
        self._robot(pos[0], pos[1], angle, spin)
        self._panel(hud)
        small = pygame.transform.smoothscale(self.surface, (self.width // SS, self.height // SS))
        return np.transpose(pygame.surfarray.array3d(small), (1, 0, 2))


def episode_frames(env, policy, seed, title, frames_per_step=4, layout=None, renderer=None):
    """Play one episode and yield smooth animation frames. `policy(env, obs)` -> action."""
    obs, _ = env.reset(seed=seed, options={"layout": layout} if layout else None)
    renderer = renderer or Renderer(env.size)
    renderer.new_room(env)
    path = [env.pos]
    angle, spin = ANGLE[env.heading], 0.0

    shown = {"action": None, "q": None}

    def hud(status=""):
        if not status and title == "Manual":
            status = "Click an arrow or press keys"
        return {**shown, "title": title, "battery": env.battery / env.battery_max,
                "cleaned": 1 - env.dirt_left / env.total_dirt, "steps": env.steps,
                "turns": env.turns, "collisions": env.collisions, "status": status}

    frame = renderer.draw(env.dirt, path, renderer.center(*env.pos), angle, spin, hud())
    yield frame
    done = False
    while not done:
        choice = policy(env, obs)
        action, q = choice if isinstance(choice, tuple) else (choice, None)
        shown.update(action=action, q=q)
        old_pos, old_dirt = env.pos, env.dirt.copy()
        bumped = env.blocked(action)
        obs, _, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        turn = (ANGLE[action] - angle + 180) % 360 - 180
        a, b = renderer.center(*old_pos), renderer.center(*env.pos)
        for k in range(1, frames_per_step + 1):
            f = k / frames_per_step
            shift = .12 * CELL * math.sin(math.pi * f) if bumped else 0.0
            x = a[0] + (b[0] - a[0]) * f + MOVES[action][1] * shift
            y = a[1] + (b[1] - a[1]) * f + MOVES[action][0] * shift
            spin += 0.9
            frame = renderer.draw(env.dirt if f > .6 else old_dirt, path, (x, y),
                                  angle + turn * min(1.0, f * 2), spin, hud())
            yield frame
        angle += turn
        path.append(env.pos)

    status = ("Room is clean!" if env.dirt_left == 0
              else "Battery empty" if env.battery <= 0 else "Time is up")
    yield renderer.draw(env.dirt, path, renderer.center(*env.pos), angle, spin, hud(status))
