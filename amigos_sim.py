# amigos_sim.py
import math
import random
from collections import defaultdict, deque

import numpy as np
import pygame

# -------------------- Config --------------------
GRID_W, GRID_H = 500, 500
INITIAL_AMIGOS = 10

AMIGO_SIZE = 2  # each amigo renders as a 2x2 block

# Movement / behavior
SPEED_RANGE = (0.6, 1.8)  # cells per tick (float; positions tracked as floats)
DIR_VAR_RANGE = (0.01, 0.2)  # radians of random drift per tick
BIAS_STRENGTH_RANGE = (0.0, 0.05)  # how strongly an amigo leans toward its preferred region
REPRO_COOLDOWN_TICKS = 15  # after mating, parents wait this many ticks
MAX_SPAWNS_PER_CELL_PER_TICK = 3  # safety to avoid explosive growth in one cell
MAX_POP = 30000  # hard cap to keep perf reasonable

# Lifespan
MAX_LIFE_TICKS = 3000  # amigos die after this many ticks

# Visuals
BG_COLOR = (0, 0, 0)
YOUNG_COLOR = (40, 255, 80)  # starting (green-ish)
OLD_COLOR = (255, 0, 0)  # end-of-life red
HUD_COLOR = (220, 220, 220)
FPS = 60

# Edge behavior: "wrap" or "bounce"
EDGE_MODE = "wrap"


# -------------------- Utility --------------------
def angle_wrap(a: float) -> float:
    """Wrap angle to [-pi, pi)."""
    return (a + math.pi) % (2 * math.pi) - math.pi


def random_pref():
    # Some amigos like regions; others neutral.
    return random.choices(
        population=["left", "right", "top", "bottom", "center", "none"],
        weights=[1, 1, 1, 1, 1, 3],  # more 'none' so not all are biased
        k=1,
    )[0]


def target_for_pref(pref: str):
    # Returns an (x, y) "attractor" in the grid for a preference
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
    t = max(0.0, min(1.0, t))
    return (
        int(c0[0] + (c1[0] - c0[0]) * t),
        int(c0[1] + (c1[1] - c0[1]) * t),
        int(c0[2] + (c1[2] - c0[2]) * t),
    )


# -------------------- Amigo --------------------
class Amigo:
    __slots__ = ("x", "y", "theta", "speed", "dir_var", "bias", "bias_strength", "cooldown", "age")

    def __init__(self, x=None, y=None):
        self.x = random.uniform(0, GRID_W) if x is None else x
        self.y = random.uniform(0, GRID_H) if y is None else y
        self.theta = random.uniform(-math.pi, math.pi)
        self.speed = random.uniform(*SPEED_RANGE)
        self.dir_var = random.uniform(*DIR_VAR_RANGE)
        self.bias = random_pref()
        self.bias_strength = random.uniform(*BIAS_STRENGTH_RANGE)
        self.cooldown = 0
        self.age = 0  # ticks alive

    def step(self):
        # 1) random drift
        self.theta = angle_wrap(self.theta + random.gauss(0, self.dir_var))

        # 2) side preference (small nudge toward target)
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
            # wrap the *origin* (top-left) of the amigo square
            if self.x < 0:
                self.x += GRID_W
            if self.x >= GRID_W:
                self.x -= GRID_W
            if self.y < 0:
                self.y += GRID_H
            if self.y >= GRID_H:
                self.y -= GRID_H
        else:  # bounce with size awareness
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

        # Cooldown tick
        if self.cooldown > 0:
            self.cooldown -= 1

        # Age tick
        self.age += 1

    @property
    def dead(self) -> bool:
        return self.age >= MAX_LIFE_TICKS

    @property
    def cell(self):
        # top-left pixel of the amigo's 2x2 footprint
        return int(self.x) % GRID_W, int(self.y) % GRID_H

    def covered_cells(self):
        # all pixels covered by this amigo (wrap-safe)
        x0, y0 = self.cell
        cells = []
        for dx in range(AMIGO_SIZE):
            for dy in range(AMIGO_SIZE):
                cells.append(((x0 + dx) % GRID_W, (y0 + dy) % GRID_H))
        return cells

    def deflect_after_mate(self):
        # Change direction to something noticeably different
        turn = random.uniform(math.pi / 2, math.pi)  # 90° to 180°
        if random.random() < 0.5:
            turn = -turn
        self.theta = angle_wrap(self.theta + turn)


# -------------------- Simulation --------------------
class Simulation:
    def __init__(self, init_n=INITIAL_AMIGOS):
        self.tick = 0
        self.amigos = [Amigo() for _ in range(init_n)]

    def reset(self, n=INITIAL_AMIGOS):
        self.__init__(n)

    def step(self):
        # Move all amigos
        for a in self.amigos:
            a.step()

        # Collision groups by pixel (consider any overlap of 2x2 blocks)
        cells = defaultdict(list)
        for idx, a in enumerate(self.amigos):
            for c in a.covered_cells():
                cells[c].append(idx)

        # Handle matings
        new_amigos = []
        for cell, idxs in cells.items():
            eligible = [i for i in idxs if self.amigos[i].cooldown == 0 and not self.amigos[i].dead]
            if len(eligible) >= 2 and len(self.amigos) + len(new_amigos) < MAX_POP:
                random.shuffle(eligible)
                pairs = []
                q = deque(eligible)
                while len(q) >= 2 and len(pairs) < MAX_SPAWNS_PER_CELL_PER_TICK:
                    pairs.append((q.popleft(), q.popleft()))

                for i, j in pairs:
                    # Child at this cell with fresh random traits
                    x, y = cell
                    child = Amigo(x + random.uniform(-0.15, 0.15), y + random.uniform(-0.15, 0.15))
                    new_amigos.append(child)

                    # Parents: set cooldown and change their directions
                    for p_idx in (i, j):
                        p = self.amigos[p_idx]
                        p.cooldown = REPRO_COOLDOWN_TICKS
                        p.deflect_after_mate()

        # Add babies
        if new_amigos:
            room = MAX_POP - len(self.amigos)
            if room > 0:
                self.amigos.extend(new_amigos[:room])

        # Cull the dead
        self.amigos = [a for a in self.amigos if not a.dead]

        self.tick += 1


# -------------------- Rendering --------------------
def draw_rect_wrap(screen, color, x, y, w, h):
    """Draw a rect that wraps seamlessly across screen edges."""
    # primary
    pygame.draw.rect(screen, color, pygame.Rect(x, y, w, h))
    # wrap horizontally
    if x + w > GRID_W:
        pygame.draw.rect(screen, color, pygame.Rect(x - GRID_W, y, w, h))
    if x < 0:
        pygame.draw.rect(screen, color, pygame.Rect(x + GRID_W, y, w, h))
    # wrap vertically
    if y + h > GRID_H:
        pygame.draw.rect(screen, color, pygame.Rect(x, y - GRID_H, w, h))
    if y < 0:
        pygame.draw.rect(screen, color, pygame.Rect(x, y + GRID_H, w, h))
    # corners if both
    if x + w > GRID_W and y + h > GRID_H:
        pygame.draw.rect(screen, color, pygame.Rect(x - GRID_W, y - GRID_H, w, h))
    if x + w > GRID_W and y < 0:
        pygame.draw.rect(screen, color, pygame.Rect(x - GRID_W, y + GRID_H, w, h))
    if x < 0 and y + h > GRID_H:
        pygame.draw.rect(screen, color, pygame.Rect(x + GRID_W, y - GRID_H, w, h))
    if x < 0 and y < 0:
        pygame.draw.rect(screen, color, pygame.Rect(x + GRID_W, y + GRID_H, w, h))


def color_for_amigo(a: Amigo):
    # t=0 -> young color; t=1 -> old color (red)
    t = a.age / MAX_LIFE_TICKS
    t = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
    col = lerp_color(YOUNG_COLOR, OLD_COLOR, t)

    # Optional tiny pulse if recently mated (keeps your original "feedback" feel)
    if a.cooldown > 0:
        # brighten slightly without changing hue much
        col = tuple(min(255, int(c * 1.1 + 10)) for c in col)

    return col


def draw(sim: Simulation, screen: pygame.Surface):
    screen.fill(BG_COLOR)

    # Draw each amigo as a 2x2 rect. With wrap mode, draw duplicates if straddling edges.
    for a in sim.amigos:
        x, y = a.cell
        col = color_for_amigo(a)
        if EDGE_MODE == "wrap":
            draw_rect_wrap(screen, col, x, y, AMIGO_SIZE, AMIGO_SIZE)
        else:
            pygame.draw.rect(screen, col, pygame.Rect(x, y, AMIGO_SIZE, AMIGO_SIZE))

    # HUD
    pop = len(sim.amigos)
    bar_w = max(1, int(200 * min(1.0, pop / MAX_POP)))
    pygame.draw.rect(screen, HUD_COLOR, (10, 10, 200, 6), 1)
    pygame.draw.rect(screen, HUD_COLOR, (10, 10, bar_w, 6))
    font = pygame.font.SysFont("consolas", 14)
    info = font.render(f"tick: {sim.tick:,}  pop: {pop:,}", True, HUD_COLOR)
    screen.blit(info, (10, 22))


# -------------------- Main --------------------
def main():
    pygame.init()
    screen = pygame.display.set_mode((GRID_W, GRID_H))
    pygame.display.set_caption("Amigos — 500x500 life (2x2, lifespan & aging)")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("consolas", 14)

    sim = Simulation(INITIAL_AMIGOS)
    paused = False
    running = True

    while running:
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
                elif e.key == pygame.K_s:
                    path = f"amigos_{sim.tick:07d}.png"
                    pygame.image.save(screen, path)
                    print(f"Saved {path}")

        if not paused:
            sim.step()

        draw(sim, screen)

        if paused:
            txt = font.render("PAUSED (space to continue)", True, (255, 220, 100))
            screen.blit(txt, (GRID_W - txt.get_width() - 10, 10))

        pygame.display.flip()
        clock.tick(FPS)

    pygame.quit()


if __name__ == "__main__":
    main()
