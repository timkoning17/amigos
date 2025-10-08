# amigos_sim.py
import math
import random
from collections import defaultdict, deque

import numpy as np
import pygame

# -------------------- Config --------------------
GRID_W, GRID_H = 500, 500
INITIAL_AMIGOS = 10

AMIGO_SIZE = 3  # each amigo renders as a 2x2 block

# Movement / behavior
SPEED_RANGE = (0.6, 1.8)  # cells per tick
DIR_VAR_RANGE = (0.01, 0.05)  # radians drift per tick
BIAS_STRENGTH_RANGE = (0.0, 0.005)  # nudge toward preferred region
REPRO_COOLDOWN_TICKS = 15
MAX_SPAWNS_PER_CELL_PER_TICK = 3
MAX_POP = 30000

# Lifespan (per-amigo, randomized)
LIFE_MIN, LIFE_MAX = 2500, 3500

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
BASE_METABOLISM = 0.02  # energy per tick
MOVE_COST_FACTOR = 0.015  # multiplied by speed each tick
REPRO_ENERGY_REQ = 28.0  # both parents must be >= this to mate
REPRO_ENERGY_COST = 18.0  # subtracted from each parent on mating
CHILD_ENERGY_FRACTION = 0.5  # child starts with fraction of parents' cost (min of two)
STARVE_AT = 0.0  # <= this → die

# Food field
FOOD_COLOR = (255, 230, 90)
FOOD_SPAWN_PER_TICK = 3  # background drizzl
FOOD_CLUMP_LEFT_CLICK = 25  # food dropped per left click
FOOD_VALUE = 8.0  # energy gain per food
FOOD_CAP = 12000  # hard cap on number of food items
FOOD_RADIUS_ON_CLICK = 8  # scatter radius around mouse
# Food background spawn cadence
FOOD_BACKGROUND_PERIOD = 3  # spawn every 3 ticks
FOOD_BACKGROUND_BURST = 1  # number of pellets when it spawns

# Visuals
BG_COLOR = (0, 0, 0)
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
GRAPH_HISTORY = 800  # ticks to keep

# Kill burst
KILL_RADIUS = 16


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
        """If any of the given cells contain food, consume ONE and return FOOD_VALUE, else 0."""
        for c in cells:
            if c in self.points:
                self.points.remove(c)
                return FOOD_VALUE
        return 0.0

    def draw(self, screen: pygame.Surface):
        # Fast point draw
        for x, y in self.points:
            screen.set_at((x, y), FOOD_COLOR)


# -------------------- Amigo --------------------
class Amigo:
    __slots__ = ("x", "y", "theta", "speed", "dir_var", "bias", "bias_strength", "cooldown", "age", "max_life", "energy", "energy_max")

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
        self.dir_var = dir_var if dir_var is not None else random.uniform(*DIR_VAR_RANGE)
        self.bias_strength = bias_strength if bias_strength is not None else random.uniform(*BIAS_STRENGTH_RANGE)
        self.bias = bias if bias is not None else random_pref()

        self.cooldown = 0
        self.age = 0
        self.max_life = max_life if max_life is not None else random.randint(LIFE_MIN, LIFE_MAX)

        # Energy
        self.energy_max = energy_max if energy_max is not None else random.uniform(*ENERGY_MAX_RANGE)
        self.energy = clamp(energy if energy is not None else self.energy_max * 0.6, 0.0, self.energy_max)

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

        # Eat if any food under footprint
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
        for dx in range(AMIGO_SIZE):
            for dy in range(AMIGO_SIZE):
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

    def reset(self, n=INITIAL_AMIGOS):
        self.__init__(n)

    def _mutate_with_bias(self, mean, small_std, big_std, rng):
        v = mean + random.gauss(0, small_std)
        # occasional big jump
        if random.random() < BIG_MUTATION_PROB:
            v += random.gauss(0, big_std)
        return v

    def _make_child_from_parents(self, p1: Amigo, p2: Amigo, x: float, y: float) -> Amigo:
        # Average traits + mutations (with occasional big jumps), clamp to ranges
        speed = clamp(
            self._mutate_with_bias((p1.speed + p2.speed) * 0.5, SPEED_MUTATION_STD, BIG_SPEED_JUMP_STD, random),
            *SPEED_RANGE,
        )
        dir_var = clamp(
            self._mutate_with_bias((p1.dir_var + p2.dir_var) * 0.5, DIRVAR_MUTATION_STD, BIG_DIRVAR_JUMP_STD, random),
            *DIR_VAR_RANGE,
        )
        bias_strength = clamp(
            self._mutate_with_bias((p1.bias_strength + p2.bias_strength) * 0.5, BIASSTR_MUTATION_STD, BIG_BIASSTR_JUMP_STD, random),
            *BIAS_STRENGTH_RANGE,
        )
        bias = random.choice([p1.bias, p2.bias])
        max_life = random.randint(LIFE_MIN, LIFE_MAX)

        # Energy: inherit max as avg ± small noise, child starts with portion of parents' paid cost
        emax = clamp((p1.energy_max + p2.energy_max) * 0.5 + random.gauss(0, 4.0), *ENERGY_MAX_RANGE)
        child_energy = clamp(CHILD_ENERGY_FRACTION * REPRO_ENERGY_COST, 0.0, emax)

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
        # Background food spawn
        # self.food.random_spawn(FOOD_SPAWN_PER_TICK)

        if self.tick % FOOD_BACKGROUND_PERIOD == 0:
            self.food.random_spawn(FOOD_BACKGROUND_BURST)
        # Move all amigos
        for a in self.amigos:
            a.step(self.food)

        # Collision groups by pixel (consider any overlap of 2x2 blocks)
        cells = defaultdict(list)
        for idx, a in enumerate(self.amigos):
            for c in a.covered_cells():
                cells[c].append(idx)

        # Handle matings (now require energy)
        new_amigos = []
        for cell, idxs in cells.items():
            eligible = [i for i in idxs if self.amigos[i].can_reproduce and self.amigos[i].cooldown == 0]
            if len(eligible) >= 2 and len(self.amigos) + len(new_amigos) < MAX_POP:
                random.shuffle(eligible)
                pairs = []
                q = deque(eligible)
                while len(q) >= 2 and len(pairs) < MAX_SPAWNS_PER_CELL_PER_TICK:
                    pairs.append((q.popleft(), q.popleft()))

                for i, j in pairs:
                    p1, p2 = self.amigos[i], self.amigos[j]
                    x, y = cell

                    # Pay energy costs; if either can't pay at the moment, skip
                    if p1.energy < REPRO_ENERGY_COST or p2.energy < REPRO_ENERGY_COST:
                        continue
                    p1.energy -= REPRO_ENERGY_COST
                    p2.energy -= REPRO_ENERGY_COST

                    child = self._make_child_from_parents(p1, p2, x, y)
                    new_amigos.append(child)

                    # Parents: cooldown + direction deflection
                    for p in (p1, p2):
                        p.cooldown = REPRO_COOLDOWN_TICKS
                        p.deflect_after_mate()

        # Add babies
        if new_amigos:
            room = MAX_POP - len(self.amigos)
            if room > 0:
                self.amigos.extend(new_amigos[:room])

        # Cull the dead (age or starvation)
        self.amigos = [a for a in self.amigos if not a.dead]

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


def color_for_amigo(a: Amigo):
    # Age fraction → color green→red, modulated subtly by energy (low energy looks duller)
    t = a.age / max(1, a.max_life)
    r, g, b = lerp_color(YOUNG_COLOR, OLD_COLOR, t)
    # dim if starving-ish
    if a.energy < a.energy_max * 0.25:
        r = int(r * 0.8)
        g = int(g * 0.6)
        b = int(b * 0.6)
    if a.cooldown > 0:
        r = min(255, int(r * 1.08 + 12))
        g = min(255, int(g * 1.08 + 12))
        b = min(255, int(b * 1.08 + 12))
    return (r, g, b)


def draw_graph(screen, series, x, y, w, h, color=GRAPH_LINE):
    pygame.draw.rect(screen, GRAPH_BG, pygame.Rect(x, y, w, h), border_radius=6)
    if len(series) < 2:
        return
    s = series[-w:] if len(series) > w else series
    maxv = max(1, max(s))
    minv = 0
    # plot right-aligned
    ox = x + w - len(s)
    prev = None
    for i, v in enumerate(s):
        px = ox + i
        py = y + h - 1 - int((v - minv) / (maxv - minv) * (h - 1))
        if prev is not None:
            pygame.draw.line(screen, color, prev, (px, py))
        prev = (px, py)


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
    panel = pygame.Rect(mx + 12, my + 12, w + padding * 2, h)
    pygame.draw.rect(screen, INSPECT_BG, panel, border_radius=8)
    y = panel.y + padding
    for s in lines:
        screen.blit(font.render(s, True, INSPECT_FG), (panel.x + padding, y))
        y += font.get_height() + 2


def draw(sim: Simulation, screen: pygame.Surface, *, extinctions: int, booms: int, run_peak: int, avg_peak: float, history):
    screen.fill(BG_COLOR)

    # Draw food first
    sim.food.draw(screen)

    # Draw amigos
    for a in sim.amigos:
        x, y = a.cell
        col = color_for_amigo(a)
        if EDGE_MODE == "wrap":
            draw_rect_wrap(screen, col, x, y, AMIGO_SIZE, AMIGO_SIZE)
        else:
            pygame.draw.rect(screen, col, pygame.Rect(x, y, AMIGO_SIZE, AMIGO_SIZE))

    # HUD
    pop = len(sim.amigos)
    font = pygame.font.SysFont("consolas", 14)
    # population bar
    bar_w_full = 200
    bar_w = max(1, int(bar_w_full * min(1.0, pop / MAX_POP)))
    pygame.draw.rect(screen, HUD_COLOR, (10, 10, bar_w_full, 6), 1)
    pygame.draw.rect(screen, HUD_COLOR, (10, 10, bar_w, 6))
    screen.blit(font.render(f"tick: {sim.tick:,}  pop: {pop:,}", True, HUD_COLOR), (10, 22))
    screen.blit(font.render(f"extinctions: {extinctions:,}   booms: {booms:,}", True, HUD_COLOR), (10, 40))
    screen.blit(font.render(f"peak (run): {run_peak:,}   avg peak: {avg_peak:.1f}", True, HUD_COLOR), (10, 58))

    # Graph (population over time)
    draw_graph(screen, history, x=10, y=76, w=260, h=70)


# -------------------- Main --------------------
def main():
    pygame.init()
    screen = pygame.display.set_mode((GRID_W, GRID_H))
    pygame.display.set_caption("Amigos — energy, food, biased mutation, graph, interactions")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("consolas", 14)

    sim = Simulation(INITIAL_AMIGOS)

    # Run-long counters
    extinctions = 0
    booms = 0

    # Peak tracking
    run_peak = len(sim.amigos)
    peak_sum = 0
    run_count = 0
    avg_peak = 0.0

    # Graph history
    pop_history = []

    paused = False
    running = True

    while running:
        mx, my = pygame.mouse.get_pos()
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                running = False
            elif e.type == pygame.KEYDOWN:
                if e.key in (pygame.K_ESCAPE, pygame.K_q):
                    running = False
                elif e.key == pygame.K_SPACE:
                    paused = not paused
                elif e.key == pygame.K_r:
                    sim.reset(INITIAL_AMIGOS)
                    run_peak = len(sim.amigos)
                elif e.key == pygame.K_s:
                    path = f"amigos_{sim.tick:07d}.png"
                    pygame.image.save(screen, path)
                    print(f"Saved {path}")
                elif e.key == pygame.K_k:
                    # right now we also support right-click, but K is keyboard kill burst at cursor
                    kill_burst(sim, mx, my)
            elif e.type == pygame.MOUSEBUTTONDOWN:
                if e.button == 1:
                    # left click: scatter food
                    sim.food.scatter(mx, my, FOOD_CLUMP_LEFT_CLICK, FOOD_RADIUS_ON_CLICK)
                elif e.button == 3:
                    # right click: kill burst
                    kill_burst(sim, mx, my)

        if not paused:
            sim.step()

            # Update run peak and history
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
            elif pop_now >= MAX_POP:
                booms += 1
                peak_sum += run_peak
                run_count += 1
                avg_peak = peak_sum / run_count
                sim.reset(INITIAL_AMIGOS)
                run_peak = len(sim.amigos)

        draw(sim, screen, extinctions=extinctions, booms=booms, run_peak=run_peak, avg_peak=avg_peak, history=pop_history)

        # Inspector (when paused): show nearest amigo traits under cursor
        if paused and sim.amigos:
            nearest = find_nearest(sim.amigos, mx, my, max_dist=20)
            if nearest:
                draw_inspector(screen, nearest, mx, my)

        pygame.display.flip()
        clock.tick(FPS)

    pygame.quit()


def find_nearest(amigos, mx, my, max_dist=20):
    best = None
    best_d2 = (max_dist + 1) ** 2
    for a in amigos:
        dx = a.x - mx
        dy = a.y - my
        # account for wrap: check wrapped deltas
        for wx in (-GRID_W, 0, GRID_W):
            for wy in (-GRID_H, 0, GRID_H):
                d2 = (dx + wx) ** 2 + (dy + wy) ** 2
                if d2 < best_d2:
                    best_d2 = d2
                    best = a
    return best


def kill_burst(sim: Simulation, cx, cy):
    # remove amigos within radius (wrap aware)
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


if __name__ == "__main__":
    main()
