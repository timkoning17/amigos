# amigos_sim.py
import math
import random
from collections import defaultdict, deque

import numpy as np
import pygame

# -------------------- Config --------------------
GRID_W, GRID_H = 1000, 1000
INITIAL_AMIGOS = 20

AMIGO_SIZE = 4  # visual size in pixels per amigo
COLLISION_SIZE = 10  # fixed hitbox size for collisions/mating
HITBOX_SIZE = 4  # footprint for food consumption

# Movement / behavior
SPEED_RANGE = (0.6, 1.8)  # cells per tick
DIR_VAR_RANGE = (0.01, 0.2)  # radians drift per tick
BIAS_STRENGTH_RANGE = (0.0, 0.01)  # nudge toward preferred region
REPRO_COOLDOWN_TICKS = 15
MAX_SPAWNS_PER_CELL_PER_TICK = 3
MAX_POP = 5000

# Lifespan (per-amigo, randomized)
LIFE_MIN, LIFE_MAX = 2500, 10000

# Inheritance (mutation) stddevs (small normal tweaks)
SPEED_MUTATION_STD = 0.12  # cells/tick
DIRVAR_MUTATION_STD = 0.015  # radians
BIASSTR_MUTATION_STD = 0.008  # unitless

# --- 1b Mutation bias (occasional large jumps) ---
BIG_MUTATION_PROB = 0.06  # per trait per birth
BIG_SPEED_JUMP_STD = 0.40
BIG_DIRVAR_JUMP_STD = 0.06
BIG_BIASSTR_JUMP_STD = 0.025

# --- 1a Energy/Food system ---
# Energy bookkeeping
ENERGY_MAX_RANGE = (40.0, 80.0)  # different max energy per amigo (diversity)
BASE_METABOLISM = 0.005  # energy per tick
MOVE_COST_FACTOR = 0.005  # multiplied by speed each tick
REPRO_ENERGY_REQ = 2.0  # both parents must be >= this to mate
REPRO_ENERGY_COST = 20.0  # subtracted from each parent on mating
CHILD_ENERGY_FRACTION = 0.5  # child starts with fraction of parents' cost (min of two)
STARVE_AT = 0.0  # <= this → die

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
BG_COLOR = (10, 18, 24)  # dark slate-ish
YOUNG_COLOR = (40, 255, 80)
OLD_COLOR = (255, 0, 0)
HUD_COLOR = (220, 220, 220)
INSPECT_BG = (20, 20, 20)
INSPECT_FG = (255, 255, 255)
GRAPH_BG = (24, 24, 24)
GRAPH_LINE = (80, 200, 255)
FPS = 60

# Edge behavior: "wrap" or "bounce"
EDGE_MODE = "wrap"

# Graph
GRAPH_HISTORY = 80000  # ticks to keep

# Kill burst
KILL_RADIUS = 16

# ---- Visibility upgrades for amigos ----
VIS_BRIGHTEN = 0.35  # push toward white after base color
MIN_SAT = 0.9  # prevent over-dulling at low energy
OUTLINE_COLOR = (255, 255, 255)
SHADOW_COLOR = (30, 30, 30)

# outline/shadow toggles (skip for tiny amigos)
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


# --- Resizable window scaling helpers ---
def compute_scale_and_offset(window, base_w=GRID_W, base_h=GRID_H):
    ww, wh = window.get_size()
    sx = ww / base_w
    sy = wh / base_h
    scale = min(sx, sy) if ww and wh else 1.0
    draw_w = int(base_w * scale)
    draw_h = int(base_h * scale)
    ox = (ww - draw_w) // 2
    oy = (wh - draw_h) // 2
    return scale, ox, oy


def to_sim_coords(mx, my, scale, ox, oy):
    return (mx - ox) / scale, (my - oy) / scale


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


# What we can tune: name -> (getter, setter, step, big_step, fmt)
TUNABLES = [
    (
        "food spawn/burst",
        lambda: FOOD_BACKGROUND_BURST,
        set_food_burst,
        1,
        5,
        lambda x: f"{int(x)}",
    ),
    (
        "base metabolism",
        lambda: BASE_METABOLISM,
        set_base_metabolism,
        0.001,
        0.005,
        lambda x: f"{x:.3f}",
    ),
    (
        "move cost factor",
        lambda: MOVE_COST_FACTOR,
        set_move_cost,
        0.001,
        0.005,
        lambda x: f"{x:.3f}",
    ),
    (
        "amigo size (px)",
        lambda: AMIGO_SIZE,
        set_amigo_size,
        1,
        4,
        lambda x: f"{int(x)}",
    ),
    (
        "collision size (px)",
        lambda: COLLISION_SIZE,
        set_collision_size,
        1,
        4,
        lambda x: f"{int(x)}",
    ),
]
tune_idx = 0  # current selection


def tune_adjust(idx, direction, big=False):
    """direction: -1 or +1; big=True for larger step (Shift key)."""
    _name, getter, setter, step, big_step, _fmt = TUNABLES[idx]
    delta = (big_step if big else step) * direction
    setter(getter() + delta)


# -------------------- Food Field --------------------
class FoodField:
    """Sparse set of food pellets at integer pixel coordinates."""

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

        # Traits (random if not provided)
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

        # Energy
        self.energy_max = (
            energy_max if energy_max is not None else random.uniform(*ENERGY_MAX_RANGE)
        )
        self.energy = clamp(
            energy if energy is not None else self.energy_max * 0.6,
            0.0,
            self.energy_max,
        )

    def step(self, food: "FoodField"):
        # Random drift
        self.theta = angle_wrap(self.theta + random.gauss(0, self.dir_var))

        # Side preference nudge
        tgt = target_for_pref(self.bias)
        if tgt is not None and self.bias_strength > 0:
            desired = math.atan2(tgt[1] - self.y, tgt[0] - self.x)
            delta = angle_wrap(desired - self.theta)
            self.theta = angle_wrap(self.theta + self.bias_strength * delta)

        # Integrate position
        self.x += self.speed * math.cos(self.theta)
        self.y += self.speed * math.sin(self.theta)

        # Edges
        if EDGE_MODE == "wrap":
            if self.x < 0:
                self.x += GRID_W
            if self.x >= GRID_W:
                self.x -= GRID_W
            if self.y < 0:
                self.y += GRID_H
            if self.y >= GRID_H:
                self.y -= GRID_H
        else:  # bounce size-aware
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

        # Metabolic costs
        self.energy -= BASE_METABOLISM
        self.energy -= MOVE_COST_FACTOR * self.speed
        if self.cooldown > 0:
            self.cooldown -= 1

        # Eat if any food under the footprint
        gained = food.consume_at_any(self.covered_cells())
        if gained > 0.0:
            self.energy = min(self.energy + gained, self.energy_max)

        # Age tick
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
        """Cells used for collision/mating footprint."""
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

        # blips (x, y, color, ttl)
        self.death_blips = []
        self.birth_blips = []

        # death counters
        self.died_age_total = 0
        self.died_starve_total = 0
        self.died_age_last = 0
        self.died_starve_last = 0

        # birth counters
        self.births_total = 0  # total births this session/run container
        self.births_run = 0  # births since last reset (boom/extinction/manual)

    def reset(self, n=INITIAL_AMIGOS):
        # Full reset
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
        child_energy = 50.0  # fixed start energy for easier debugging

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
        # reset per-tick death counters (births_run persists until reset)
        self.died_age_last = 0
        self.died_starve_last = 0

        # Background food spawn
        if self.tick % FOOD_BACKGROUND_PERIOD == 0:
            self.food.random_spawn(FOOD_BACKGROUND_BURST)

        # Move all amigos
        for a in self.amigos:
            a.step(self.food)

        # Collision groups by pixel using FIXED hitbox
        cells = defaultdict(list)
        for idx, a in enumerate(self.amigos):
            for c in a.collision_cells():
                cells[c].append(idx)

        # Handle matings (now require energy)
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

        # Add babies (respect MAX_POP) and count births for total + this run
        if new_amigos:
            room = MAX_POP - len(self.amigos)
            if room > 0:
                babies_added = min(room, len(new_amigos))
                babies = new_amigos[:babies_added]
                self.amigos.extend(babies)
                self.births_total += babies_added
                self.births_run += babies_added

                # add a bright, short-lived dot at each newborn's position
                if SHOW_BIRTH_BLIPS:
                    for b in babies:
                        self.birth_blips.append([b.x, b.y, BIRTH_TTL])

        # Cull the dead with cause tracking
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

        # decay death blips
        if self.death_blips:
            new_blips = []
            for x, y, col, ttl in self.death_blips:
                ttl -= 1
                if ttl > 0:
                    new_blips.append([x, y, col, ttl])
            self.death_blips = new_blips

        # decay birth blips
        if self.birth_blips:
            new_b = []
            for x, y, ttl in self.birth_blips:
                ttl -= 1
                if ttl > 0:
                    new_b.append([x, y, ttl])
            self.birth_blips = new_b

        self.tick += 1


# -------------------- Rendering --------------------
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
    """Draw amigo with optional shadow/outline; auto-skip bulky styling for tiny amigos."""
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

    # draw births ON TOP of amigos (once per frame)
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
    # Births HUD: total and this run (since last reset)
    screen.blit(
        font.render(f"births total: {sim.births_total:,}", True, HUD_COLOR), (10, 112)
    )
    screen.blit(
        font.render(f"births (this run): {sim.births_run:,}", True, HUD_COLOR),
        (10, 130),
    )

    # Graph (population over time)
    draw_graph(screen, history, x=10, y=150, w=260, h=70)

    # --- Tuner HUD (runtime-adjustable props) ---
    lines = []
    for i, (name, getter, _setter, _s, _bs, fmt) in enumerate(TUNABLES):
        prefix = ">" if i == tune_idx else " "
        lines.append(f"{prefix} [{i+1}] {name}: {fmt(getter())}")
    y0 = 230  # adjust if it overlaps UI on your screen
    for i, s in enumerate(lines):
        screen.blit(font.render(s, True, HUD_COLOR), (10, y0 + i * 18))


# -------------------- Main (RESIZABLE + scaling) --------------------
def main():
    pygame.init()
    global tune_idx  # we change this via hotkeys

    # OS window: resizable
    window = pygame.display.set_mode((GRID_W, GRID_H), pygame.RESIZABLE)
    pygame.display.set_caption(
        "Amigos — energy, food, biased mutation, graph, interactions"
    )

    # Fixed-resolution surface for sim logic/drawing
    sim_surface = pygame.Surface((GRID_W, GRID_H)).convert()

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
        # Recompute scale/offset each frame (in case the window changed)
        scale, ox, oy = compute_scale_and_offset(window)
        mx_win, my_win = pygame.mouse.get_pos()
        mx, my = to_sim_coords(mx_win, my_win, scale, ox, oy)

        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                running = False
            elif e.type == pygame.VIDEORESIZE:
                # keep window resizable with the new size
                window = pygame.display.set_mode((e.w, e.h), pygame.RESIZABLE)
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
                    pop_history = []  # reset graph on manual reset
                elif e.key == pygame.K_s:
                    path = f"amigos_{sim.tick:07d}.png"
                    pygame.image.save(sim_surface, path)  # save native-res frame
                    print(f"Saved {path}")
                elif e.key == pygame.K_k:
                    # Wipe out 20% of the current population at random
                    wipe_fraction(sim, 0.20)

                # --- Tuner selection: 1..5 ---
                elif e.key in (
                    pygame.K_1,
                    pygame.K_2,
                    pygame.K_3,
                    pygame.K_4,
                    pygame.K_5,
                ):
                    tune_idx = min(max(e.key - pygame.K_1, 0), len(TUNABLES) - 1)

                # --- Tuner adjust: Left/Right or -/=  (hold Shift for bigger step) ---
                elif e.key in (pygame.K_LEFT, pygame.K_MINUS):
                    tune_adjust(tune_idx, -1, big=big)
                elif e.key in (pygame.K_RIGHT, pygame.K_EQUALS, pygame.K_PLUS):
                    tune_adjust(tune_idx, +1, big=big)

            elif e.type == pygame.MOUSEBUTTONDOWN:
                if e.button == 1:
                    sim.food.scatter(
                        mx, my, FOOD_CLUMP_LEFT_CLICK, FOOD_RADIUS_ON_CLICK
                    )
                elif e.button == 3:
                    kill_burst(sim, mx, my)

        if not paused:
            sim.step()

            pop_now = len(sim.amigos)
            pop_history.append(pop_now)
            if len(pop_history) > GRAPH_HISTORY:
                pop_history.pop(0)
            if pop_now > run_peak:
                run_peak = pop_now

            # Auto-reset outcomes
            if pop_now == 0:
                extinctions += 1
                peak_sum += run_peak
                run_count += 1
                avg_peak = peak_sum / run_count
                sim.reset(INITIAL_AMIGOS)
                run_peak = len(sim.amigos)
                pop_history = []  # reset graph after extinction
            elif pop_now >= MAX_POP:
                booms += 1
                peak_sum += run_peak
                run_count += 1
                avg_peak = peak_sum / run_count
                sim.reset(INITIAL_AMIGOS)
                run_peak = len(sim.amigos)
                pop_history = []  # reset graph after boom

        # Draw to sim surface at native resolution
        draw(
            sim,
            sim_surface,
            extinctions=extinctions,
            booms=booms,
            run_peak=run_peak,
            avg_peak=avg_peak,
            history=pop_history,
        )

        # Optional inspector while paused (draw on sim surface so it scales correctly)
        if paused and sim.amigos:
            nearest = find_nearest(sim.amigos, mx, my, max_dist=20)
            if nearest:
                draw_inspector(sim_surface, nearest, mx, my)

        # Scale/letterbox into OS window
        window.fill(BG_COLOR)
        draw_w = int(GRID_W * scale)
        draw_h = int(GRID_H * scale)
        scaled = pygame.transform.smoothscale(sim_surface, (draw_w, draw_h))
        window.blit(scaled, (ox, oy))

        pygame.display.flip()
        clock.tick(FPS)

    pygame.quit()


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
    """Remove a random fraction of amigos without affecting counters/blips."""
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
