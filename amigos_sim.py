# amigos_sim.py
import math
import os
import random
from collections import defaultdict, deque

import numpy as np
import pygame

# -------------------- Display / Pi --------------------
DISPLAY_W, DISPLAY_H = 800, 480
FULLSCREEN_ON_PI = True  # Set False on desktop if you want a window

# -------------------- Config --------------------
GRID_W, GRID_H = DISPLAY_W, DISPLAY_H
INITIAL_AMIGOS = 50

AMIGO_SIZE = 4  # visual size in pixels per amigo
COLLISION_SIZE = 4  # fixed hitbox size for collisions/mating
HITBOX_SIZE = 4  # footprint for food consumption

# Movement / behavior
SPEED_RANGE = (0.6, 1.8)
DIR_VAR_RANGE = (0.01, 0.2)
BIAS_STRENGTH_RANGE = (0.0, 0.01)
REPRO_COOLDOWN_TICKS = 15
MAX_SPAWNS_PER_CELL_PER_TICK = 3
MAX_POP = 30000

# Lifespan
LIFE_MIN, LIFE_MAX = 2500, 10000

# Inheritance (mutation) stddevs
SPEED_MUTATION_STD = 0.12
DIRVAR_MUTATION_STD = 0.015
BIASSTR_MUTATION_STD = 0.008

# Mutation bias (occasional big jumps)
BIG_MUTATION_PROB = 0.06
BIG_SPEED_JUMP_STD = 0.40
BIG_DIRVAR_JUMP_STD = 0.06
BIG_BIASSTR_JUMP_STD = 0.025

# Energy/Food system
ENERGY_MAX_RANGE = (40.0, 80.0)
BASE_METABOLISM = 0.005
MOVE_COST_FACTOR = 0.005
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
FPS = 60

EDGE_MODE = "wrap"
GRAPH_HISTORY = 80000
KILL_RADIUS = 16

# Visibility upgrades
VIS_BRIGHTEN = 0.35
MIN_SAT = 0.9
OUTLINE_COLOR = (255, 255, 255)
SHADOW_COLOR = (30, 30, 30)
SHOW_OUTLINE = False
SHOW_SHADOW = False
OUTLINE_THICKNESS = 1
SHADOW_OFFSET = 1

# Death viz
SHOW_DEATH_BLIPS = True
BLIP_TTL = 22
BLIP_SIZE = 4
BLIP_COLOR_AGE = (180, 180, 180)
BLIP_COLOR_STARVE = (80, 220, 255)

# Birth viz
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
    return None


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


# --- Runtime tuning (globals + helpers) --------------------------------
def _clampi(v, lo, hi):
    return max(lo, min(hi, int(v)))


def _clampf(v, lo, hi):
    return max(lo, min(hi, float(v)))


def set_food_burst(v):
    global FOOD_BACKGROUND_BURST
    FOOD_BACKGROUND_BURST = _clampi(v, 0, 100)


def set_base_metabolism(v):
    global BASE_METABOLISM
    BASE_METABOLISM = _clampf(v, 0.0, 0.05)


def set_move_cost(v):
    global MOVE_COST_FACTOR
    MOVE_COST_FACTOR = _clampf(v, 0.0, 0.05)


def set_amigo_size(v):
    global AMIGO_SIZE
    AMIGO_SIZE = _clampi(v, 1, 32)


def set_collision_size(v):
    global COLLISION_SIZE
    COLLISION_SIZE = _clampi(v, 1, 32)


# name, getter, setter, small step, big step, formatter
TUNABLES = [
    (
        "Food spawn/burst",
        lambda: FOOD_BACKGROUND_BURST,
        set_food_burst,
        1,
        5,
        lambda x: f"{int(x)}",
    ),
    (
        "Base metabolism",
        lambda: BASE_METABOLISM,
        set_base_metabolism,
        0.001,
        0.005,
        lambda x: f"{x:.3f}",
    ),
    (
        "Move cost factor",
        lambda: MOVE_COST_FACTOR,
        set_move_cost,
        0.001,
        0.005,
        lambda x: f"{x:.3f}",
    ),
    (
        "Amigo size (px)",
        lambda: AMIGO_SIZE,
        set_amigo_size,
        1,
        4,
        lambda x: f"{int(x)}",
    ),
    (
        "Collision size",
        lambda: COLLISION_SIZE,
        set_collision_size,
        1,
        4,
        lambda x: f"{int(x)}",
    ),
]
tune_idx = 0


def tune_adjust(idx, direction, big=False):
    _name, getter, setter, step, big_step, _fmt = TUNABLES[idx]
    delta = (big_step if big else step) * direction
    setter(getter() + delta)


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

    def _mutate_with_bias(self, mean, small_std, big_std, rng):
        v = mean + random.gauss(0, small_std)
        if random.random() < BIG_MUTATION_PROB:
            v += random.gauss(0, big_std)
        return v

    def _make_child_from_parents(
        self, p1: Amigo, p2: Amigo, x: float, y: float
    ) -> Amigo:
        speed = clamp(
            self._mutate_with_bias(
                (p1.speed + p2.speed) * 0.5,
                SPEED_MUTATION_STD,
                BIG_SPEED_JUMP_STD,
                random,
            ),
            *SPEED_RANGE,
        )
        dir_var = clamp(
            self._mutate_with_bias(
                (p1.dir_var + p2.dir_var) * 0.5,
                DIRVAR_MUTATION_STD,
                BIG_DIRVAR_JUMP_STD,
                random,
            ),
            *DIR_VAR_RANGE,
        )
        bias_strength = clamp(
            self._mutate_with_bias(
                (p1.bias_strength + p2.bias_strength) * 0.5,
                BIASSTR_MUTATION_STD,
                BIG_BIASSTR_JUMP_STD,
                random,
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


# -------------------- Touch UI (buttons) --------------------
UI_BG = (16, 24, 30)
UI_TEXT = (230, 230, 230)
BTN_BG = (35, 50, 65)
BTN_BG_HOVER = (55, 80, 100)
BTN_TEXT = (255, 255, 255)
BTN_BORDER = (90, 120, 140)

PANEL_X = 520  # right side panel
PANEL_Y = 8
PANEL_W = 270
ROW_H = 34
BTN_SIZE = 28
BTN_PAD = 6

ui_buttons = []  # list of (rect, action_string)


def _draw_button(screen, font, x, y, w, h, label, action):
    rect = pygame.Rect(x, y, w, h)
    pygame.draw.rect(screen, BTN_BG, rect, border_radius=8)
    pygame.draw.rect(screen, BTN_BORDER, rect, width=1, border_radius=8)
    text = font.render(label, True, BTN_TEXT)
    tx = rect.x + (rect.w - text.get_width()) // 2
    ty = rect.y + (rect.h - text.get_height()) // 2
    screen.blit(text, (tx, ty))
    ui_buttons.append((rect, action))


def draw_ui_panel(screen, sim, font):
    """Draws touch UI and builds ui_buttons mapping."""
    ui_buttons.clear()
    # Panel background
    panel = pygame.Rect(PANEL_X, PANEL_Y, PANEL_W, DISPLAY_H - PANEL_Y * 2)
    pygame.draw.rect(screen, UI_BG, panel, border_radius=12)
    pygame.draw.rect(screen, (60, 70, 80), panel, width=1, border_radius=12)

    # Title & status buttons
    title = font.render("Controls", True, UI_TEXT)
    screen.blit(title, (PANEL_X + 12, PANEL_Y + 8))

    # Top action buttons row
    y = PANEL_Y + 8 + 24
    gap = 8
    bx = PANEL_X + 12
    bw = 120
    bh = 32
    _draw_button(screen, font, bx, y, bw, bh, "⏯ Pause/Play", "act:toggle_pause")
    _draw_button(screen, font, bx + bw + gap, y, bw, bh, "↺ Reset", "act:reset")
    y += bh + 6
    _draw_button(screen, font, bx, y, bw, bh, "📸 Screenshot", "act:shot")
    _draw_button(screen, font, bx + bw + gap, y, bw, bh, "☠ Wipe 20%", "act:wipe20")
    y += bh + 10

    # Tunables section
    screen.blit(font.render("Tunables", True, UI_TEXT), (PANEL_X + 12, y))
    y += 6

    for i, (name, getter, _setter, _s, _bs, fmt) in enumerate(TUNABLES):
        y += 2
        # Row label & value
        name_surf = font.render(name, True, UI_TEXT)
        val_surf = font.render(fmt(getter()), True, UI_TEXT)
        screen.blit(name_surf, (PANEL_X + 12, y + 8))
        screen.blit(val_surf, (PANEL_X + PANEL_W - 12 - val_surf.get_width(), y + 8))

        # Buttons [-] and [+]
        by = y + 4
        bx_minus = PANEL_X + PANEL_W - 12 - val_surf.get_width() - 2 * BTN_SIZE - 12
        bx_plus = bx_minus + BTN_SIZE + BTN_PAD

        _draw_button(screen, font, bx_minus, by, BTN_SIZE, BTN_SIZE, "−", f"tun:{i}:-")
        _draw_button(screen, font, bx_plus, by, BTN_SIZE, BTN_SIZE, "+", f"tun:{i}:+")
        y += ROW_H


def handle_ui_click(sim, action):
    if action == "act:toggle_pause":
        return ("toggle_pause",)
    if action == "act:reset":
        return ("reset",)
    if action == "act:shot":
        return ("screenshot",)
    if action == "act:wipe20":
        return ("wipe", 0.20)
    if action.startswith("tun:"):
        # action format: "tun:<index>:+/-"
        _, idx, pm = action.split(":")
        idx = int(idx)
        direction = +1 if pm == "+" else -1
        tune_adjust(idx, direction, big=False)  # small step via touch
        return ("noop",)
    return ("noop",)


# -------------------- Draw whole frame --------------------
def draw(
    sim: Simulation,
    screen: pygame.Surface,
    *,
    extinctions: int,
    booms: int,
    run_peak: int,
    avg_peak: float,
    history,
):
    screen.fill(BG_COLOR)
    sim.food.draw(screen)
    if SHOW_DEATH_BLIPS:
        draw_death_blips(screen, sim.death_blips)
    for a in sim.amigos:
        x, y = a.cell
        col = color_for_amigo(a)
        if EDGE_MODE == "wrap":
            draw_amigo_with_outline(screen, col, x, y, AMIGO_SIZE)
        else:
            if AMIGO_SIZE > 1 and SHOW_SHADOW and SHADOW_OFFSET > 0:
                pygame.draw.rect(
                    screen,
                    SHADOW_COLOR,
                    pygame.Rect(
                        x + SHADOW_OFFSET, y + SHADOW_OFFSET, AMIGO_SIZE, AMIGO_SIZE
                    ),
                )
            if AMIGO_SIZE > 1 and SHOW_OUTLINE:
                t = max(1, OUTLINE_THICKNESS)
                pygame.draw.rect(
                    screen,
                    OUTLINE_COLOR,
                    pygame.Rect(x - t, y - t, AMIGO_SIZE + 2 * t, AMIGO_SIZE + 2 * t),
                )
            pygame.draw.rect(screen, col, pygame.Rect(x, y, AMIGO_SIZE, AMIGO_SIZE))
    if SHOW_BIRTH_BLIPS:
        draw_birth_blips(screen, sim.birth_blips)

    pop = len(sim.amigos)
    font = pygame.font.SysFont("consolas", 14)
    bar_w_full = 200
    bar_w = max(1, int(bar_w_full * min(1.0, pop / MAX_POP)))
    pygame.draw.rect(screen, HUD_COLOR, (10, 10, bar_w_full, 6), 1)
    pygame.draw.rect(screen, HUD_COLOR, (10, 10, bar_w, 6))
    screen.blit(
        font.render(f"tick: {sim.tick:,}  pop: {pop:,}", True, HUD_COLOR), (10, 22)
    )
    screen.blit(
        font.render(
            f"extinctions: {extinctions:,}   booms: {booms:,}", True, HUD_COLOR
        ),
        (10, 40),
    )
    screen.blit(
        font.render(
            f"peak (run): {run_peak:,}   avg peak: {avg_peak:.1f}", True, HUD_COLOR
        ),
        (10, 58),
    )
    screen.blit(
        font.render(
            f"deaths total — age: {sim.died_age_total:,} | starve: {sim.died_starve_total:,}",
            True,
            HUD_COLOR,
        ),
        (10, 76),
    )
    screen.blit(
        font.render(
            f"last tick — +age: {sim.died_age_last} | +starve: {sim.died_starve_last}",
            True,
            HUD_COLOR,
        ),
        (10, 94),
    )
    screen.blit(
        font.render(f"births total: {sim.births_total:,}", True, HUD_COLOR), (10, 112)
    )
    screen.blit(
        font.render(f"births (this run): {sim.births_run:,}", True, HUD_COLOR),
        (10, 130),
    )
    draw_graph(screen, history, x=10, y=150, w=260, h=70)

    # Touch panel (builds button hitboxes)
    draw_ui_panel(screen, sim, font)


# -------------------- Main --------------------
def main():
    pygame.init()

    flags = pygame.FULLSCREEN if FULLSCREEN_ON_PI else 0
    window = pygame.display.set_mode((DISPLAY_W, DISPLAY_H), flags)
    pygame.display.set_caption("Amigos — HyperPixel 800x480")
    pygame.mouse.set_visible(True)

    screen = window
    clock = pygame.time.Clock()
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
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                running = False
            elif e.type == pygame.KEYDOWN:
                mods = pygame.key.get_mods()
                big = bool(mods & pygame.KMOD_SHIFT)
                if e.key in (pygame.K_ESCAPE, pygame.K_q):
                    running = False
                elif e.key == pygame.K_SPACE:
                    paused = not paused
                elif e.key == pygame.K_r:
                    sim.reset(INITIAL_AMIGOS)
                    run_peak = len(sim.amigos)
                    pop_history = []
                elif e.key == pygame.K_s:
                    path = f"amigos_{sim.tick:07d}.png"
                    pygame.image.save(screen, path)
                    print(f"Saved {path}")
                elif e.key == pygame.K_k:
                    wipe_fraction(sim, 0.20)
                elif e.key in (
                    pygame.K_1,
                    pygame.K_2,
                    pygame.K_3,
                    pygame.K_4,
                    pygame.K_5,
                ):
                    global tune_idx
                    tune_idx = min(max(e.key - pygame.K_1, 0), len(TUNABLES) - 1)
                elif e.key in (pygame.K_LEFT, pygame.K_MINUS):
                    tune_adjust(tune_idx, -1, big=big)
                elif e.key in (pygame.K_RIGHT, pygame.K_EQUALS, pygame.K_PLUS):
                    tune_adjust(tune_idx, +1, big=big)

            elif e.type == pygame.MOUSEBUTTONDOWN:
                if e.button == 1:
                    # Check UI buttons first
                    for rect, action in ui_buttons:
                        if rect.collidepoint(mx, my):
                            result = handle_ui_click(sim, action)
                            cmd = result[0]
                            if cmd == "toggle_pause":
                                paused = not paused
                            elif cmd == "reset":
                                sim.reset(INITIAL_AMIGOS)
                                run_peak = len(sim.amigos)
                                pop_history = []
                            elif cmd == "screenshot":
                                path = f"amigos_{sim.tick:07d}.png"
                                pygame.image.save(screen, path)
                                print(f"Saved {path}")
                            elif cmd == "wipe":
                                wipe_fraction(sim, result[1])
                            # If a button was pressed, don't also drop food
                            break
                    else:
                        # No UI button hit: drop food at tap
                        sim.food.scatter(
                            mx, my, FOOD_CLUMP_LEFT_CLICK, FOOD_RADIUS_ON_CLICK
                        )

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

        draw(
            sim,
            screen,
            extinctions=extinctions,
            booms=booms,
            run_peak=run_peak,
            avg_peak=avg_peak,
            history=pop_history,
        )

        if paused and sim.amigos:
            nearest = find_nearest(sim.amigos, mx, my, max_dist=20)
            if nearest:
                draw_inspector(screen, nearest, mx, my)

        pygame.display.flip()
        clock.tick(FPS)

    pygame.quit()


# -------------------- Misc helpers --------------------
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


def kill_burst(sim: Simulation, cx, cy):
    new_list = []
    r2 = KILL_RADIUS * KILL_RADIUS
    for a in sim.amigos:
        keep = True
        for wx in (-GRID_W, 0, GRID_W):
            for wy in (-GRID_H, 0, GRID_H):
                dx = a.x - (cx + wx)
                dy = a.y - (cy + wy)
                if dx * dx + dy * dy <= r2:
                    keep = False
                    break
            if not keep:
                break
        if keep:
            new_list.append(a)
    sim.amigos = new_list


def wipe_fraction(sim: Simulation, frac: float):
    n = len(sim.amigos)
    k = int(n * max(0.0, min(1.0, float(frac))))
    if k <= 0:
        return
    idxs = list(range(n))
    random.shuffle(idxs)
    remove = set(idxs[:k])
    sim.amigos = [a for i, a in enumerate(sim.amigos) if i not in remove]


if __name__ == "__main__":
    main()
