"""LEFT/RIGHT circuit, 1 dry, 2 damp, 3 wet, Z chase zoom, F playback speed, SPACE pause, ESC quit."""
import argparse
import numpy as np
import pygame
from optimiser import TRACKS, CONDITIONS, solve

W, H = 1280, 780
GREEN, YELLOW, RED, WHITE, GREY = (40, 220, 110), (250, 200, 40), (240, 50, 50), (240, 244, 250), (130, 142, 160)


def f1_car():
    s = pygame.Surface((112, 44), pygame.SRCALPHA)
    r = lambda c, x, y, w, h, rad=2: pygame.draw.rect(s, c, (x, y, w, h), border_radius=rad)
    body, black = (220, 20, 30), (18, 18, 20)
    r(black, 0, 8, 9, 28)                                  # rear wing
    r(body, 102, 4, 8, 36); r(WHITE, 108, 4, 4, 36)        # front wing
    for x, y in ((12, 0), (12, 32), (78, 2), (78, 32)):    # open wheels
        r(black, x, y, 20 if x < 50 else 17, 12 if x < 50 else 10, 4)
    for x in (22, 86):
        pygame.draw.line(s, GREY, (x, 8), (x, 36), 3)      # suspension
    pygame.draw.polygon(s, body, [(8, 17), (34, 11), (66, 12), (74, 19), (104, 20), (104, 24), (74, 25), (66, 32), (34, 33), (8, 27)])
    pygame.draw.ellipse(s, black, (48, 16, 24, 12))        # cockpit and halo
    pygame.draw.circle(s, (255, 210, 40), (56, 22), 5)
    r(GREY, 66, 21, 10, 2)
    return s


def clock_text(t):
    return f"{int(t // 60)}:{t % 60:06.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=0)
    ap.add_argument("--zoom", action="store_true")
    a = ap.parse_args()
    if not TRACKS:
        raise SystemExit("No circuits in tracks/f1")
    pygame.init()
    screen = pygame.display.set_mode((W, H))
    pygame.display.set_caption("Racing Line Lab")
    small = pygame.font.SysFont("consolas", 17)
    head = pygame.font.SysFont("arial", 30, bold=True)
    big = pygame.font.SysFont("consolas", 48, bold=True)
    clock, car, cache = pygame.time.Clock(), f1_car(), {}
    idx, cond, zoom, rate, paused, t, frame = 0, "DRY", a.zoom, 1, False, 0.0, 0

    def text(s, x, y, f=small, c=WHITE):
        screen.blit(f.render(s, True, c), (x, y))

    while True:
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                return
            if e.type != pygame.KEYDOWN:
                continue
            if e.key == pygame.K_ESCAPE:
                return
            if e.key in (pygame.K_LEFT, pygame.K_RIGHT):
                idx, t = (idx + (1 if e.key == pygame.K_RIGHT else -1)) % len(TRACKS), 0.0
            for key, name in zip((pygame.K_1, pygame.K_2, pygame.K_3), CONDITIONS):
                if e.key == key:
                    cond, t = name, 0.0
            zoom ^= e.key == pygame.K_z
            paused ^= e.key == pygame.K_SPACE
            if e.key == pygame.K_f:
                rate = {1: 4, 4: 12, 12: 1}[rate]

        if idx not in cache:
            screen.fill((10, 14, 22))
            text("Optimising racing line...", 500, 370, head)
            pygame.display.flip()
            cache[idx] = solve(TRACKS[idx])
        r = cache[idx]
        v, times = r["runs"][cond]
        n, total = len(v), times[-1]
        dt = clock.tick(30) / 1000 if not a.frames else 0.5
        if not paused:
            t = (t + dt * rate) % total
        i = min(int(np.searchsorted(times, t, "right")) - 1, n - 1)
        frac = (t - times[i]) / (times[i + 1] - times[i])
        line = r["line"]
        pos = line[i] + (line[(i + 1) % n] - line[i]) * frac
        lo, hi = r["centre"].min(0), r["centre"].max(0)
        fit = min(900 / (hi - lo)[0], 720 / (hi - lo)[1])
        scale = 11.0 if zoom else fit
        mid = pos if zoom else (lo + hi) / 2
        road = max(r["width"].mean() * scale, 20)
        stretch = road / (r["width"].mean() * scale)   # widen the road on the full map so the line is visible

        def px(p):
            q = (p - mid) * scale
            return [int(820 + q[0]), int(390 - q[1])]

        centre = [px(p) for p in r["centre"]]
        path = [px(c + nv * o * stretch) for c, nv, o in zip(r["centre"], r["normal"], r["off"])]
        screen.fill((18, 52, 36))
        dense = []                                  # fill the gaps between points for a smooth road
        for k in range(n):
            p, q = r["centre"][k], r["centre"][(k + 1) % n]
            dense += [(k, px(p + (q - p) * j / 6)) for j in range(6 if zoom else 2)]
        for k, p in dense:                          # kerbs through the corners
            colour = (RED if (k // 2) % 2 else WHITE) if v[k] < 65 else (200, 204, 210)
            pygame.draw.circle(screen, colour, p, int(road / 2) + (5 if v[k] < 65 else 2))
        for _, p in dense:
            pygame.draw.circle(screen, (48, 52, 62), p, int(road / 2))
        for k in range(n):
            change = v[(k + 2) % n] - v[k]
            colour = RED if change < -0.8 else GREEN if change > 0.25 or v[k] > 80 else YELLOW
            pygame.draw.line(screen, colour, path[k], path[(k + 1) % n], 4 if zoom else 3)
        turn = 0
        for k in range(n):                          # corner numbers at minimum speed
            if v[k] < 75 and v[k] == min(v[(k + j) % n] for j in range(-20, 21)):
                turn += 1
                text(f"T{turn} {v[k] * 3.6:.0f}", path[k][0] + 8, path[k][1] - 8)
        pygame.draw.line(screen, WHITE, centre[0], path[0], 6)

        j = (i + 1) % n
        here = np.array(path[i]) + (np.array(path[j]) - path[i]) * frac
        d = line[(i + 2) % n] - line[i - 1]
        sprite = pygame.transform.rotozoom(car, np.degrees(np.arctan2(d[1], d[0])), max(6.5 * scale, 58) / 112)
        screen.blit(sprite, sprite.get_rect(center=here.astype(int).tolist()))

        pygame.draw.rect(screen, (10, 14, 22), (0, 0, 340, H))
        pygame.draw.rect(screen, (225, 6, 0), (0, 0, 340, 8))
        text(r["name"], 24, 26, head)
        text(f"Circuit {idx + 1}/{len(TRACKS)}  {n * 5 / 1000:.2f} km", 24, 66, c=GREY)
        text(f"{v[i] * 3.6:3.0f}", 24, 100, big)
        text("km/h", 120, 122, c=GREY)
        change = v[(i + 3) % n] - v[i]
        state, colour = ("BRAKE", RED) if change < -1 else ("THROTTLE", GREEN) if change > 0.3 or v[i] > 80 else ("CORNER", YELLOW)
        text(state, 24, 165, head, colour)
        gear = 1 + int(np.searchsorted([28, 38, 48, 57, 66, 74, 84], v[i]))
        text(f"Gear {gear}", 220, 172)
        text(clock_text(t), 24, 215, big)
        text("Optimised lap by condition", 24, 290, c=GREY)
        for row, (name, (_, tt)) in enumerate(r["runs"].items()):
            y = 318 + row * 30
            if name == cond:
                pygame.draw.rect(screen, (40, 48, 64), (16, y - 5, 308, 28), border_radius=4)
            gap = tt[-1] - r["runs"]["DRY"][1][-1]
            text(f"{row + 1} {name:<5} {clock_text(tt[-1])}" + (f" +{gap:.1f}" if gap else ""), 24, y)
        for row, s in enumerate(("LEFT/RIGHT  circuit", "1 2 3       surface", "Z           chase zoom",
                                 f"F           speed x{rate}", "SPACE       pause")):
            text(s, 24, H - 150 + row * 26, c=GREY)
        pygame.display.flip()
        frame += 1
        if a.frames and frame >= a.frames:
            pygame.image.save(screen, "/tmp/f1z.png" if zoom else "/tmp/f1.png")
            return


if __name__ == "__main__":
    main()
