# amigos_sim.py — HyperPixel portrait 480x800
# Verbose bottom config panel that toggles via a "config" button

import math
import random
from collections import defaultdict, deque

import numpy as np
import pygame

# -------------------- Display / App --------------------
DISPLAY_W, DISPLAY_H = 800, 480  # HyperPixel PORTRAIT
GRID_W, GRID_H = DISPLAY_W, DISPLAY_H
FULLSCREEN_ON_PI = True  # set False on desktop while debugging
FPS = 60

# -------------------- Simulation Config --------------------
INITIAL_AMIGOS = 10

AMIGO_SIZE = 4  # editable via UI
COLLISION_SIZE = 4  # editable via UI
HITBOX_SIZE = 4  # footprint for food consumption

# Movement / behavior
SPEED_RANGE = (0.6, 1.8)
DIR_VAR_RANGE = (0.01, 0.2)
BIAS_STRENGTH_RANGE = (0.0, 0.01)
REPRO_COOLDOWN_TICKS = 15
MAX_SPAWNS_PER_CELL_PER_TICK = 3
MAX_POP = 1000

# Lifespan
LIFE_MIN, LIFE_MAX = 5000, 10000

# Inheritance (mutation) stddevs
SPEED_MUTATION_STD = 0.12
DIRVAR_MUTATION_STD = 0.015
BIASSTR_MUTATION_STD = 0.008

# Occasional big jumps
BIG_MUTATION_PROB = 0.06
BIG_SPEED_JUMP_STD = 0.40
BIG_DIRVAR_JUMP_STD = 0.06
BIG_BIASSTR_JUMP_STD = 0.025

# --- Energy / Food system ---
ENERGY_MAX_RANGE = (40.0, 80.0)
BASE_METABOLISM = 0.001  # editable via UI
MOVE_COST_FACTOR = 0.001  # editable via UI
REPRO_ENERGY_REQ = 2.0
REPRO_ENERGY_COST = 20.0
CHILD_ENERGY_FRACTION = 0.5
STARVE_AT = 0.0

# Food field
FOOD_COLOR = (10, 10, 255)
FOOD_DIM_FACTOR = 1
FOOD_SPAWN_PER_TICK = 3
FOOD_CLUMP_LEFT_CLICK = 25
FOOD_VALUE = 10
FOOD_CAP = 500
FOOD_RADIUS_ON_CLICK = 8

# Background food (editable via UI)
FOOD_BACKGROUND_PERIOD = 5
FOOD_BACKGROUND_BURST = 1

# Visuals
BG_COLOR = (10, 18, 24)
YOUNG_COLOR = (40, 255, 80)
OLD_COLOR = (255, 0, 0)
HUD_COLOR = (220, 220, 220)
INSPECT_BG = (20, 20, 20)
INSPECT_FG = (255, 255, 255)
GRAPH_BG = (24, 24, 24)
GRAPH_LINE = (80, 200, 255)

EDGE_MODE = "wrap"
GRAPH_HISTORY = 80000
KILL_RADIUS = 16

# ---- Visibility upgrades for amigos ----
VIS_BRIGHTEN = 0.35
MIN_SAT = 0.9
OUTLINE_COLOR = (255, 255, 255)
SHADOW_COLOR = (30, 30, 30)
SHOW_OUTLINE = False
SHOW_SHADOW = False
OUTLINE_THICKNESS = 1
SHADOW_OFFSET = 1

# ---- Death visualization ----
SHOW_DEATH_BLIPS = True
BLIP_TTL = 22
BLIP_SIZE = 4
BLIP_COLOR_AGE = (180, 180, 180)
BLIP_COLOR_STARVE = (80, 220, 255)

# ---- Birth visualization ----
SHOW_BIRTH_BLIPS = True
BIRTH_TTL = 16
BIRTH_SIZE = 8
BIRTH_COLOR = (255, 255, 200)


# -------------------- Utility --------------------
def angle_wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def clamp(v, lo, hi):
    return lo if v < lo else hi if v > hi else v


def random_pref():
    return random.choices(
        population=["left", "right", "top", "bottom", "center", "none"],
        weights=[1, 1, 1, 1, 1, 3],
        k=1,
    )[0]


def target_for_pref(pref: str):
    if pref == "left":
        return (GRID_W * 0.20, GRID_H * 0.50)
    if pref == "right":
        return (GRID_W * 0.80, GRID_H * 0.50)
    if pref == "top":
        return (GRID_W * 0.50, GRID_H * 0.20)
    if pref == "bottom":
        return (GRID_W * 0.50, GRID_H * 0.80)
    if pref == "center":
        return (GRID_W * 0.50, GRID_H * 0.50)
    return None  # 'none'


def lerp_color(c0, c1, t: float):
    t = 0.0 if t < 0.0 else 1.0 if t > 1.0 else t
    return (
        int(c0[0] + (c1[0] - c0[0]) * t),
        int(c0[1] + (c1[1] - c0[1]) * t),
        int(c0[2] + (c1[2] - c0[2]) * t),
    )


def brighten_color(c, amount: float):
    r, g, b = c
    r = int(r + (255 - r) * amount)
    g = int(g + (255 - g) * amount)
    b = int(b + (255 - b) * amount)
    return (min(255, r), min(255, g), min(255, b))


# -------------------- Food Field --------------------
class FoodField:
    __slots__ = ("points",)

    def __init__(self):
        self.points = set()

    def add(self, x, y):
        if len(self.points) < FOOD_CAP:
            self.points.add((int(x) % GRID_W, int(y) % GRID_H))

    def scatter(self, cx, cy, n, radius):
        for _ in range(n):
            ang = random.random() * 2 * math.pi
            r = radius * math.sqrt(random.random())
            self.add(cx + r * math.cos(ang), cy + r * math.sin(ang))

    def random_spawn(self, n):
        for _ in range(n):
            self.add(random.randrange(GRID_W), random.randrange(GRID_H))

    def consume_at_any(self, cells):
        for c in cells:
            if c in self.points:
                self.points.remove(c)
                return FOOD_VALUE
        return 0.0

    def draw(self, screen: pygame.Surface):
        dim = (
            int(FOOD_COLOR[0] * FOOD_DIM_FACTOR),
            int(FOOD_COLOR[1] * FOOD_DIM_FACTOR),
            int(FOOD_COLOR[2] * FOOD_DIM_FACTOR),
        )
        set_at = screen.set_at
        for x, y in self.points:
            set_at((x, y), dim)


# -------------------- Amigo --------------------
class Amigo:
    __slots__ = (
        "x",
        "y",
        "theta",
        "speed",
        "dir_var",
        "bias",
        "bias_strength",
        "cooldown",
        "age",
        "max_life",
        "energy",
        "energy_max",
    )

    def __init__(
        self,
        x=None,
        y=None,
        *,
        speed=None,
        dir_var=None,
        bias_strength=None,
        bias=None,
        max_life=None,
        energy=None,
        energy_max=None,
    ):
        self.x = random.uniform(0, GRID_W) if x is None else x
        self.y = random.uniform(0, GRID_H) if y is None else y
        self.theta = random.uniform(-math.pi, math.pi)

        self.speed = speed if speed is not None else random.uniform(*SPEED_RANGE)
        self.dir_var = (
            dir_var if dir_var is not None else random.uniform(*DIR_VAR_RANGE)
        )
        self.bias_strength = (
            bias_strength
            if bias_strength is not None
            else random.uniform(*BIAS_STRENGTH_RANGE)
        )
        self.bias = bias if bias is not None else random_pref()

        self.cooldown = 0
        self.age = 0
        self.max_life = (
            max_life if max_life is not None else random.randint(LIFE_MIN, LIFE_MAX)
        )

        self.energy_max = (
            energy_max if energy_max is not None else random.uniform(*ENERGY_MAX_RANGE)
        )
        self.energy = clamp(
            energy if energy is not None else self.energy_max * 0.6,
            0.0,
            self.energy_max,
        )

    def step(self, food: "FoodField"):
        self.theta = angle_wrap(self.theta + random.gauss(0, self.dir_var))

        tgt = target_for_pref(self.bias)
        if tgt is not None and self.bias_strength > 0:
            desired = math.atan2(tgt[1] - self.y, tgt[0] - self.x)
            delta = angle_wrap(desired - self.theta)
            self.theta = angle_wrap(self.theta + self.bias_strength * delta)

        self.x += self.speed * math.cos(self.theta)
        self.y += self.speed * math.sin(self.theta)

        if EDGE_MODE == "wrap":
            if self.x < 0:
                self.x += GRID_W
            if self.x >= GRID_W:
                self.x -= GRID_W
            if self.y < 0:
                self.y += GRID_H
            if self.y >= GRID_H:
                self.y -= GRID_H
        else:
            bounced = False
            if self.x < 0 or self.x > GRID_W - AMIGO_SIZE:
                self.theta = angle_wrap(math.pi - self.theta)
                bounced = True
            if self.y < 0 or self.y > GRID_H - AMIGO_SIZE:
                self.theta = angle_wrap(-self.theta)
                bounced = True
            if bounced:
                self.x = min(max(self.x, 0), GRID_W - AMIGO_SIZE - 1e-6)
                self.y = min(max(self.y, 0), GRID_H - AMIGO_SIZE - 1e-6)

        self.energy -= BASE_METABOLISM
        self.energy -= MOVE_COST_FACTOR * self.speed
        if self.cooldown > 0:
            self.cooldown -= 1

        gained = food.consume_at_any(self.covered_cells())
        if gained > 0.0:
            self.energy = min(self.energy + gained, self.energy_max)

        self.age += 1

    @property
    def dead(self) -> bool:
        return self.age >= self.max_life or self.energy <= STARVE_AT

    @property
    def can_reproduce(self) -> bool:
        return self.energy >= REPRO_ENERGY_REQ and not self.dead

    @property
    def cell(self):
        return int(self.x) % GRID_W, int(self.y) % GRID_H

    def covered_cells(self):
        x0, y0 = self.cell
        cells = []
        for dx in range(HITBOX_SIZE):
            for dy in range(HITBOX_SIZE):
                cells.append(((x0 + dx) % GRID_W, (y0 + dy) % GRID_H))
        return cells

    def collision_cells(self):
        x0, y0 = self.cell
        cells = []
        for dx in range(COLLISION_SIZE):
            for dy in range(COLLISION_SIZE):
                cells.append(((x0 + dx) % GRID_W, (y0 + dy) % GRID_H))
        return cells

    def deflect_after_mate(self):
        turn = random.uniform(math.pi / 2, math.pi)
        if random.random() < 0.5:
            turn = -turn
        self.theta = angle_wrap(self.theta + turn)


# -------------------- Simulation --------------------
class Simulation:
    def __init__(self, init_n=INITIAL_AMIGOS):
        self.tick = 0
        self.amigos = [Amigo() for _ in range(init_n)]
        self.food = FoodField()

        self.death_blips = []
        self.birth_blips = []

        self.died_age_total = 0
        self.died_starve_total = 0
        self.died_age_last = 0
        self.died_starve_last = 0

        self.births_total = 0
        self.births_run = 0

    def reset(self, n=INITIAL_AMIGOS):
        self.__init__(n)

    def _mutate_with_bias(self, mean, small_std, big_std):
        v = mean + random.gauss(0, small_std)
        if random.random() < BIG_MUTATION_PROB:
            v += random.gauss(0, big_std)
        return v

    def _make_child_from_parents(
        self, p1: Amigo, p2: Amigo, x: float, y: float
    ) -> Amigo:
        speed = clamp(
            self._mutate_with_bias(
                (p1.speed + p2.speed) * 0.5, SPEED_MUTATION_STD, BIG_SPEED_JUMP_STD
            ),
            *SPEED_RANGE,
        )
        dir_var = clamp(
            self._mutate_with_bias(
                (p1.dir_var + p2.dir_var) * 0.5,
                DIRVAR_MUTATION_STD,
                BIG_DIRVAR_JUMP_STD,
            ),
            *DIR_VAR_RANGE,
        )
        bias_strength = clamp(
            self._mutate_with_bias(
                (p1.bias_strength + p2.bias_strength) * 0.5,
                BIASSTR_MUTATION_STD,
                BIG_BIASSTR_JUMP_STD,
            ),
            *BIAS_STRENGTH_RANGE,
        )
        bias = random.choice([p1.bias, p2.bias])
        max_life = random.randint(LIFE_MIN, LIFE_MAX)
        emax = clamp(
            (p1.energy_max + p2.energy_max) * 0.5 + random.gauss(0, 4.0),
            *ENERGY_MAX_RANGE,
        )
        child_energy = 50.0
        return Amigo(
            x=x + random.uniform(-0.15, 0.15),
            y=y + random.uniform(-0.15, 0.15),
            speed=speed,
            dir_var=dir_var,
            bias_strength=bias_strength,
            bias=bias,
            max_life=max_life,
            energy=child_energy,
            energy_max=emax,
        )

    def step(self):
        self.died_age_last = 0
        self.died_starve_last = 0

        if self.tick % FOOD_BACKGROUND_PERIOD == 0:
            self.food.random_spawn(FOOD_BACKGROUND_BURST)

        for a in self.amigos:
            a.step(self.food)

        cells = defaultdict(list)
        for idx, a in enumerate(self.amigos):
            for c in a.collision_cells():
                cells[c].append(idx)

        new_amigos = []
        for cell, idxs in cells.items():
            eligible = [
                i
                for i in idxs
                if self.amigos[i].can_reproduce and self.amigos[i].cooldown == 0
            ]
            if len(eligible) >= 2 and len(self.amigos) + len(new_amigos) < MAX_POP:
                random.shuffle(eligible)
                pairs = []
                q = deque(eligible)
                while len(q) >= 2 and len(pairs) < MAX_SPAWNS_PER_CELL_PER_TICK:
                    pairs.append((q.popleft(), q.popleft()))
                for i, j in pairs:
                    p1, p2 = self.amigos[i], self.amigos[j]
                    x, y = cell
                    if p1.energy < REPRO_ENERGY_COST or p2.energy < REPRO_ENERGY_COST:
                        continue
                    p1.energy -= REPRO_ENERGY_COST
                    p2.energy -= REPRO_ENERGY_COST
                    child = self._make_child_from_parents(p1, p2, x, y)
                    new_amigos.append(child)
                    for p in (p1, p2):
                        p.cooldown = REPRO_COOLDOWN_TICKS
                        p.deflect_after_mate()

        if new_amigos:
            room = MAX_POP - len(self.amigos)
            if room > 0:
                babies_added = min(room, len(new_amigos))
                babies = new_amigos[:babies_added]
                self.amigos.extend(babies)
                self.births_total += babies_added
                self.births_run += babies_added
                if SHOW_BIRTH_BLIPS:
                    for b in babies:
                        self.birth_blips.append([b.x, b.y, BIRTH_TTL])

        survivors = []
        for a in self.amigos:
            age_dead = a.age >= a.max_life
            starved = a.energy <= STARVE_AT and not age_dead
            if age_dead or starved:
                if age_dead:
                    self.died_age_total += 1
                    self.died_age_last += 1
                    if SHOW_DEATH_BLIPS:
                        self.death_blips.append([a.x, a.y, BLIP_COLOR_AGE, BLIP_TTL])
                elif starved:
                    self.died_starve_total += 1
                    self.died_starve_last += 1
                    if SHOW_DEATH_BLIPS:
                        self.death_blips.append([a.x, a.y, BLIP_COLOR_STARVE, BLIP_TTL])
            else:
                survivors.append(a)
        self.amigos = survivors

        if self.death_blips:
            new_blips = []
            for x, y, col, ttl in self.death_blips:
                ttl -= 1
                if ttl > 0:
                    new_blips.append([x, y, col, ttl])
            self.death_blips = new_blips

        if self.birth_blips:
            new_b = []
            for x, y, ttl in self.birth_blips:
                ttl -= 1
                if ttl > 0:
                    new_b.append([x, y, ttl])
            self.birth_blips = new_b

        self.tick += 1


# -------------------- Rendering helpers --------------------
def draw_rect_wrap(screen, color, x, y, w, h):
    pygame.draw.rect(screen, color, pygame.Rect(x, y, w, h))
    if x + w > GRID_W:
        pygame.draw.rect(screen, color, pygame.Rect(x - GRID_W, y, w, h))
    if x < 0:
        pygame.draw.rect(screen, color, pygame.Rect(x + GRID_W, y, w, h))
    if y + h > GRID_H:
        pygame.draw.rect(screen, color, pygame.Rect(x, y - GRID_H, w, h))
    if y < 0:
        pygame.draw.rect(screen, color, pygame.Rect(x, y + GRID_H, w, h))
    if x + w > GRID_W and y + h > GRID_H:
        pygame.draw.rect(screen, color, pygame.Rect(x - GRID_W, y - GRID_H, w, h))
    if x + w > GRID_W and y < 0:
        pygame.draw.rect(screen, color, pygame.Rect(x - GRID_W, y + GRID_H, w, h))
    if x < 0 and y + h > GRID_H:
        pygame.draw.rect(screen, color, pygame.Rect(x + GRID_W, y - GRID_H, w, h))
    if x < 0 and y < 0:
        pygame.draw.rect(screen, color, pygame.Rect(x + GRID_W, y + GRID_H, w, h))


def draw_amigo_with_outline(screen, fill, x, y, size):
    if size <= 1:
        draw_rect_wrap(screen, fill, x, y, size, size)
        return
    if SHOW_SHADOW and SHADOW_OFFSET > 0:
        draw_rect_wrap(
            screen, SHADOW_COLOR, x + SHADOW_OFFSET, y + SHADOW_OFFSET, size, size
        )
    if SHOW_OUTLINE:
        t = max(1, OUTLINE_THICKNESS)
        draw_rect_wrap(screen, OUTLINE_COLOR, x - t, y - t, size + 2 * t, size + 2 * t)
    draw_rect_wrap(screen, fill, x, y, size, size)


def color_for_amigo(a: Amigo):
    t = a.age / max(1, a.max_life)
    r, g, b = lerp_color(YOUNG_COLOR, OLD_COLOR, t)
    if a.energy < a.energy_max * 0.25:
        r = int(r * (0.80 + 0.20 * MIN_SAT))
        g = int(g * (0.75 + 0.25 * MIN_SAT))
        b = int(b * (0.75 + 0.25 * MIN_SAT))
    if a.cooldown > 0:
        r = min(255, int(r * 1.08 + 12))
        g = min(255, int(g * 1.08 + 12))
        b = min(255, int(b * 1.08 + 12))
    return brighten_color((r, g, b), VIS_BRIGHTEN)


def draw_graph(screen, series, x, y, w, h, color=GRAPH_LINE):
    pygame.draw.rect(screen, GRAPH_BG, pygame.Rect(x, y, w, h), border_radius=6)
    if len(series) < 2:
        return
    s = series[-GRAPH_HISTORY:]
    maxv = max(1, max(s))
    minv = 0
    n = len(s)
    prev_px = None
    prev_py = None
    for i, v in enumerate(s):
        px = x + int(i * (w - 1) / (n - 1))
        py = y + h - 1 - int((v - minv) / (maxv - minv) * (h - 1))
        if prev_px is not None and px >= prev_px:
            pygame.draw.line(screen, color, (prev_px, prev_py), (px, py))
        prev_px, prev_py = px, py


def draw_inspector(screen, amigo: Amigo, mx, my):
    font = pygame.font.SysFont("consolas", 14)
    lines = [
        "INSPECT",
        f"age {amigo.age}/{amigo.max_life}",
        f"energy {amigo.energy:.1f}/{amigo.energy_max:.1f}",
        f"speed {amigo.speed:.2f}",
        f"dir_var {amigo.dir_var:.3f}",
        f"bias_str {amigo.bias_strength:.3f}",
        f"bias {amigo.bias}",
    ]
    padding = 6
    w = 0
    for s in lines:
        w = max(w, font.size(s)[0])
    h = (font.get_height() + 2) * len(lines) + padding * 2
    panel = pygame.Rect(int(mx) + 12, int(my) + 12, w + padding * 2, h)
    pygame.draw.rect(screen, INSPECT_BG, panel, border_radius=8)
    y = panel.y + padding
    for s in lines:
        screen.blit(font.render(s, True, INSPECT_FG), (panel.x + padding, y))
        y += font.get_height() + 2


def draw_birth_blips(screen, blips):
    if not blips:
        return
    for x, y, ttl in blips:
        f = ttl / BIRTH_TTL
        col = (
            int(BIRTH_COLOR[0] * f),
            int(BIRTH_COLOR[1] * f),
            int(BIRTH_COLOR[2] * f),
        )
        radius = max(1, int(BIRTH_SIZE * (0.6 + 0.4 * f)))
        for wx in (-GRID_W, 0, GRID_W):
            for wy in (-GRID_H, 0, GRID_H):
                pygame.draw.circle(screen, col, (int(x) + wx, int(y) + wy), radius)


def draw_death_blips(screen, blips):
    if not blips:
        return
    for x, y, col, ttl in blips:
        f = ttl / BLIP_TTL
        r = int(col[0] * f)
        g = int(col[1] * f)
        b = int(col[2] * f)
        color = (r, g, b)
        for wx in (-GRID_W, 0, GRID_W):
            for wy in (-GRID_H, 0, GRID_H):
                cx = int(x) + wx
                cy = int(y) + wy
                pygame.draw.line(
                    screen,
                    color,
                    (cx - BLIP_SIZE, cy - BLIP_SIZE),
                    (cx + BLIP_SIZE, cy + BLIP_SIZE),
                )
                pygame.draw.line(
                    screen,
                    color,
                    (cx - BLIP_SIZE, cy + BLIP_SIZE),
                    (cx + BLIP_SIZE, cy - BLIP_SIZE),
                )


# -------------------- Config Panel (verbose) --------------------
CTRL_VISIBLE = False  # toggled by config button
PANEL_H = 400
CTRL_BG = (16, 22, 28)
CTRL_LINE = (40, 48, 56)
BTN_BG = (40, 48, 56)
BTN_BG_HOVER = (60, 70, 80)
BTN_FG = (240, 240, 240)
LBL_FG = (210, 210, 210)
VAL_FG = (180, 220, 255)


class Button:
    def __init__(self, rect, kind, tag=None, text="", icon=None):
        self.rect = pygame.Rect(rect)
        self.kind = kind  # "inc", "dec", "action", "toggle"
        self.tag = tag  # variable or action name
        self.text = text
        self.icon = icon  # "config","pause","play","camera","wipe"
        self.hover = False

    def draw(self, surf, font):
        bg = BTN_BG_HOVER if self.hover else BTN_BG
        pygame.draw.rect(surf, bg, self.rect, border_radius=6)
        if self.icon:
            draw_icon(surf, self.icon, self.rect, BTN_FG)
        elif self.text:
            txt = font.render(self.text, True, BTN_FG)
            surf.blit(txt, txt.get_rect(center=self.rect.center))


def draw_icon(surf, name, rect, color):
    cx, cy = rect.center
    w, h = rect.w, rect.h
    if name == "play":
        pts = [
            (cx - w * 0.18, cy - h * 0.28),
            (cx - w * 0.18, cy + h * 0.28),
            (cx + w * 0.22, cy),
        ]
        pygame.draw.polygon(surf, color, pts)
    elif name == "pause":
        bar_w = max(2, int(w * 0.18))
        gap = int(w * 0.08)
        r1 = pygame.Rect(0, 0, bar_w, int(h * 0.56))
        r1.center = (cx - bar_w // 2 - gap, cy)
        r2 = pygame.Rect(0, 0, bar_w, int(h * 0.56))
        r2.center = (cx + bar_w // 2 + gap, cy)
        pygame.draw.rect(surf, color, r1, border_radius=3)
        pygame.draw.rect(surf, color, r2, border_radius=3)
    elif name == "camera":
        body = pygame.Rect(0, 0, int(w * 0.70), int(h * 0.55))
        body.center = (cx, cy + 1)
        pygame.draw.rect(surf, color, body, border_radius=5)
        lens_r = max(2, int(min(w, h) * 0.16))
        pygame.draw.circle(surf, CTRL_BG, (cx, cy + 1), lens_r)
        bump = pygame.Rect(0, 0, int(w * 0.30), int(h * 0.12))
        bump.center = (cx - int(w * 0.18), body.top)
        pygame.draw.rect(surf, color, bump, border_radius=3)
    elif name == "wipe":
        bin_w, bin_h = int(w * 0.50), int(h * 0.45)
        bin_rect = pygame.Rect(0, 0, bin_w, bin_h)
        bin_rect.center = (cx, cy + 4)
        pygame.draw.rect(surf, color, bin_rect, width=2, border_radius=3)
        lid = pygame.Rect(0, 0, int(w * 0.60), int(h * 0.12))
        lid.center = (cx, bin_rect.top - 5)
        pygame.draw.rect(surf, color, lid)
        pygame.draw.line(surf, CTRL_BG, (cx, lid.top), (cx, lid.top + 4), width=2)
    elif name == "config":  # sliders icon
        x0 = rect.left + int(w * 0.28)
        x1 = rect.right - int(w * 0.28)
        for i, y in enumerate([cy - int(h * 0.18), cy, cy + int(h * 0.18)]):
            pygame.draw.line(surf, color, (x0, y), (x1, y), width=2)
            knob_x = x0 + int((x1 - x0) * (0.25 + 0.25 * i))
            pygame.draw.circle(surf, color, (knob_x, y), 3)


def build_config(font):
    """
    Build all UI controls.
    Always returns the small config button near bottom-left.
    When CTRL_VISIBLE is True, also returns the full verbose panel with text + values.
    """
    buttons = []
    labels = []  # (surface, topleft)
    values = []  # (surface, topleft)

    # Config toggle button (always visible)
    t_size = 36
    toggle_rect = pygame.Rect(
        DISPLAY_W - 50, DISPLAY_H - PANEL_H - t_size - 8, t_size, t_size
    )
    buttons.append(Button(toggle_rect, "toggle", tag="controls", icon="config"))

    if not CTRL_VISIBLE:
        return buttons, labels, values

    # Panel layout
    panel_top = DISPLAY_H - PANEL_H
    margin = 10
    x = margin
    y = panel_top + margin

    # Column sizes
    label_w = 220
    btn_w = 50
    btn_h = 50
    col_gap = 8
    row_gap = 8

    # Helpers to add a labeled +/- row with live value text
    def add_row(label_text, value_text, tag_key):
        nonlocal x, y
        lab = font.render(label_text, True, LBL_FG)
        labels.append((lab, (x, y)))
        # Value text to the right of label
        val = font.render(value_text, True, VAL_FG)
        values.append((val, (x + label_w - val.get_width(), y)))

        # Dec/Inc buttons to the right
        dec_rect = pygame.Rect(x + label_w + col_gap, y - 2, btn_w, btn_h)
        inc_rect = pygame.Rect(dec_rect.right + col_gap, y - 2, btn_w, btn_h)
        buttons.append(Button(dec_rect, "dec", tag=tag_key, text="−"))
        buttons.append(Button(inc_rect, "inc", tag=tag_key, text="+"))

        y += btn_h + row_gap

    # Build rows with verbose labels
    add_row("amigo start", f"{INITIAL_AMIGOS}", "Start")
    add_row("Food spawn", f"{FOOD_BACKGROUND_BURST}", "Food")
    add_row("Base metabolism", f"{BASE_METABOLISM:.4f}", "Meta")
    add_row("Move cost factor", f"{MOVE_COST_FACTOR:.4f}", "Move")
    add_row("Amigo size (px)", f"{AMIGO_SIZE}", "Size")
    add_row("Collision size (px)", f"{COLLISION_SIZE}", "Coll")

    # Action buttons on the right side, with text
    act_x = DISPLAY_W - (btn_w * 2 + col_gap + margin)
    act_y = panel_top + margin
    action_buttons = [
        ("Play/Pause", "pause_toggle", "pause"),
        ("Wipe 20%", "wipe20", "wipe"),
        ("Screenshot", "screenshot", "camera"),
    ]
    for text, tag, icon in action_buttons:
        rect = pygame.Rect(act_x + btn_w + col_gap, act_y, btn_w, btn_h)
        buttons.append(Button(rect, "action", tag=tag, icon=icon))
        # draw text next to icon
        labels.append((font.render(text, True, LBL_FG), (act_x - 6, act_y + 5)))
        act_y += btn_h + row_gap

    return buttons, labels, values


def handle_button_click(btn, sim, paused):
    global INITIAL_AMIGOS, BASE_METABOLISM, MOVE_COST_FACTOR, AMIGO_SIZE, COLLISION_SIZE, FOOD_BACKGROUND_BURST, CTRL_VISIBLE

    if btn.kind in ("inc", "dec"):
        delta = 1
        if btn.tag in ("Meta", "Move"):
            delta = 0.001
        sign = 1 if btn.kind == "inc" else -1

        if btn.tag == "Food":
            FOOD_BACKGROUND_BURST = max(0, FOOD_BACKGROUND_BURST + sign * 1)
        elif btn.tag == "Start":
            INITIAL_AMIGOS = max(1, INITIAL_AMIGOS + sign * 1)
        elif btn.tag == "Meta":
            BASE_METABOLISM = max(0.0, round(BASE_METABOLISM + sign * delta, 4))
        elif btn.tag == "Move":
            MOVE_COST_FACTOR = max(0.0, round(MOVE_COST_FACTOR + sign * delta, 4))
        elif btn.tag == "Size":
            AMIGO_SIZE = max(1, AMIGO_SIZE + sign * 1)
        elif btn.tag == "Coll":
            COLLISION_SIZE = max(1, COLLISION_SIZE + sign * 1)
        return paused

    if btn.kind == "action":
        if btn.tag == "pause_toggle":
            return not paused
        elif btn.tag == "wipe20":
            wipe_fraction(sim, 0.20)
            return paused
        elif btn.tag == "screenshot":
            path = f"amigos_{sim.tick:07d}.png"
            pygame.image.save(pygame.display.get_surface(), path)
            print(f"Saved {path}")
            return paused

    if btn.kind == "toggle" and btn.tag == "controls":
        CTRL_VISIBLE = not CTRL_VISIBLE
        return paused

    return paused


# -------------------- Main --------------------
def main():
    pygame.init()
    flags = pygame.FULLSCREEN if FULLSCREEN_ON_PI else 0
    window = pygame.display.set_mode((DISPLAY_W, DISPLAY_H), flags)
    pygame.display.set_caption("Amigos — HyperPixel Portrait 480x800")
    pygame.mouse.set_visible(True)

    clock = pygame.time.Clock()
    font = pygame.font.SysFont("consolas", 14)

    sim = Simulation(INITIAL_AMIGOS)

    extinctions = 0
    booms = 0

    run_peak = len(sim.amigos)
    peak_sum = 0
    run_count = 0
    avg_peak = 0.0

    pop_history = []

    paused = False
    running = True

    while running:
        mx, my = pygame.mouse.get_pos()

        # Build UI (reflects current CTRL_VISIBLE and live values)
        buttons, labels, values = build_config(font)

        # Panel rect for swallowing background taps when the panel is open
        panel_rect = (
            pygame.Rect(0, DISPLAY_H - PANEL_H, DISPLAY_W, PANEL_H)
            if CTRL_VISIBLE
            else None
        )

        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                running = False
            elif e.type == pygame.KEYDOWN:
                if e.key in (pygame.K_ESCAPE, pygame.K_q):
                    running = False
            elif e.type == pygame.MOUSEBUTTONDOWN:
                if e.button == 1:
                    clicked_control = False
                    for b in buttons:
                        if b.rect.collidepoint(mx, my):
                            paused = handle_button_click(b, sim, paused)
                            clicked_control = True
                            break

                    if clicked_control:
                        # handled by a UI button — do nothing else
                        pass
                    else:
                        # If panel is open and we tapped inside its background, swallow the tap
                        if panel_rect and panel_rect.collidepoint(mx, my):
                            pass  # ignore background tap so the panel stays open
                        else:
                            # world tap: add food as before
                            sim.food.scatter(
                                mx, my, FOOD_CLUMP_LEFT_CLICK, FOOD_RADIUS_ON_CLICK
                            )

        # Hover states (visual only)
        for b in buttons:
            b.hover = b.rect.collidepoint(mx, my)

        if not paused:
            sim.step()

            pop_now = len(sim.amigos)
            pop_history.append(pop_now)
            if len(pop_history) > GRAPH_HISTORY:
                pop_history.pop(0)
            if pop_now > run_peak:
                run_peak = pop_now

            if pop_now == 0:
                extinctions += 1
                peak_sum += run_peak
                run_count += 1
                avg_peak = peak_sum / run_count
                sim.reset(INITIAL_AMIGOS)
                run_peak = len(sim.amigos)
                pop_history = []
            elif pop_now >= MAX_POP:
                booms += 1
                peak_sum += run_peak
                run_count += 1
                avg_peak = peak_sum / run_count
                sim.reset(INITIAL_AMIGOS)
                run_peak = len(sim.amigos)
                pop_history = []

        # Draw world
        window.fill(BG_COLOR)

        sim.food.draw(window)
        if SHOW_DEATH_BLIPS:
            draw_death_blips(window, sim.death_blips)

        for a in sim.amigos:
            x, y = a.cell
            col = color_for_amigo(a)
            draw_amigo_with_outline(window, col, x, y, AMIGO_SIZE)

        if SHOW_BIRTH_BLIPS:
            draw_birth_blips(window, sim.birth_blips)

        # Minimal HUD (kept concise)
        hud = pygame.font.SysFont("consolas", 14)
        window.blit(
            hud.render(
                f"tick: {sim.tick:,}  pop: {len(sim.amigos):,}", True, HUD_COLOR
            ),
            (8, 10),
        )
        window.blit(
            hud.render(f"ext: {extinctions:,}   booms: {booms:,}", True, HUD_COLOR),
            (8, 28),
        )
        window.blit(
            hud.render(
                f"peak: {run_peak:,}   avg peak: {avg_peak:.1f}", True, HUD_COLOR
            ),
            (8, 46),
        )
        window.blit(
            hud.render(f"births total: {sim.births_total:,}", True, HUD_COLOR), (8, 64)
        )
        window.blit(
            hud.render(f"births (run): {sim.births_run:,}", True, HUD_COLOR), (8, 82)
        )

        # Config panel (bottom)
        draw_config_panel(window, buttons, labels, values)

        pygame.display.flip()
        clock.tick(FPS)

    pygame.quit()


def draw_config_panel(surf, buttons, labels, values):
    # Panel background if visible
    if CTRL_VISIBLE:
        panel_rect = pygame.Rect(0, DISPLAY_H - PANEL_H, DISPLAY_W, PANEL_H)
        pygame.draw.rect(surf, CTRL_BG, panel_rect)
        pygame.draw.line(
            surf, CTRL_LINE, (0, panel_rect.top), (DISPLAY_W, panel_rect.top)
        )
        # Text (labels + live values)
        for lab_surf, pos in labels:
            surf.blit(lab_surf, pos)
        for val_surf, pos in values:
            surf.blit(val_surf, pos)

    # Draw buttons (always draw config toggle button)
    for b in buttons:
        if not CTRL_VISIBLE and not (b.kind == "toggle" and b.tag == "controls"):
            # hide other buttons when panel hidden
            continue
        b.draw(surf, pygame.font.SysFont("consolas", 14))


def wipe_fraction(sim: Simulation, frac: float):
    """Randomly remove a fraction of amigos."""
    if not sim.amigos or frac <= 0:
        return
    n = len(sim.amigos)
    k = int(n * frac)
    if k <= 0:
        return
    to_remove = set(random.sample(range(n), k))
    sim.amigos = [a for i, a in enumerate(sim.amigos) if i not in to_remove]


def find_nearest(amigos, mx, my, max_dist=20):
    best = None
    best_d2 = (max_dist + 1) ** 2
    for a in amigos:
        dx = a.x - mx
        dy = a.y - my
        for wx in (-GRID_W, 0, GRID_W):
            for wy in (-GRID_H, 0, GRID_H):
                d2 = (dx + wx) ** 2 + (dy + wy) ** 2
                if d2 < best_d2:
                    best_d2 = d2
                    best = a
    return best


if __name__ == "__main__":
    main()
