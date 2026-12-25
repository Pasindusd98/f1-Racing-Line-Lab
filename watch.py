"""Watch the trained agent drive. SPACE pause, N next track, S sensors, F fast, ESC quit."""
import argparse, glob
import numpy as np
import pygame
from stable_baselines3 import PPO
from env import RacingEnv, RAYS

W, H = 1200, 760
BG, ROAD, KERB, TEXT, CYAN, RED = (14, 22, 30), (52, 60, 72), (230, 232, 236), (225, 235, 245), (60, 220, 230), (240, 70, 70)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ppo_racer.zip")
    ap.add_argument("--tracks", default="tracks/test/*.json")
    ap.add_argument("--frames", type=int, default=0, help="quit after N frames (for testing)")
    a = ap.parse_args()
    paths = sorted(glob.glob(a.tracks))
    if not paths:
        raise SystemExit("No tracks found: " + a.tracks)
    model = PPO.load(a.model, device="cpu")
    pygame.init()
    screen = pygame.display.set_mode((W, H))
    pygame.display.set_caption("RL Racer")
    font, big = pygame.font.SysFont("consolas", 18), pygame.font.SysFont("consolas", 44, bold=True)
    clock = pygame.time.Clock()

    car = pygame.Surface((44, 24), pygame.SRCALPHA)
    for x in (4, 29):
        for y in (0, 18):
            pygame.draw.rect(car, (8, 8, 8), (x, y, 11, 6), border_radius=2)
    pygame.draw.rect(car, (255, 196, 30), (2, 3, 40, 18), border_radius=7)
    pygame.draw.rect(car, (30, 44, 60), (14, 5, 15, 14), border_radius=4)
    pygame.draw.rect(car, (255, 196, 30), (16, 7, 7, 10))
    pygame.draw.rect(car, (25, 25, 25), (0, 2, 4, 20))
    for y in (5, 15):
        pygame.draw.rect(car, (255, 250, 200), (38, y, 4, 4))

    def load(i):
        env = RacingEnv(paths[i])
        obs, _ = env.reset(seed=0)
        line = env.line
        lo, hi = line.min(0) - env.half - 5, line.max(0) + env.half + 5
        scale = min((W - 260) / (hi - lo)[0], (H - 20) / (hi - lo)[1])
        offset = np.array([250, 10]) - lo * scale
        return env, obs, scale, offset

    i = frame = 0
    env, obs, scale, offset = load(i)
    trail, info, paused, sensors, fast, done, wait, best = [], {}, False, True, False, False, 0, {}
    action = np.zeros(2)
    px = lambda p: (p * scale + offset).astype(int).tolist()

    while True:
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                return
            if e.type == pygame.KEYDOWN:
                paused ^= e.key == pygame.K_SPACE
                sensors ^= e.key == pygame.K_s
                fast ^= e.key == pygame.K_f
                if e.key == pygame.K_n:
                    i = (i + 1) % len(paths)
                    env, obs, scale, offset = load(i)
                    trail, info, done = [], {}, False

        if not paused:
            if done:
                wait += 1
                if wait > 60:
                    i = (i + 1) % len(paths)
                    env, obs, scale, offset = load(i)
                    trail, info, done = [], {}, False
            else:
                for _ in range(4 if fast else 1):
                    action, _ = model.predict(obs, deterministic=True)
                    obs, _, term, trunc, info = env.step(action)
                    trail.append((env.pos.copy(), float(np.linalg.norm(env.vel))))
                    if term or trunc:
                        done, wait = True, 0
                        if info["lap"]:
                            best[i] = min(info["time"], best.get(i, 1e9))
                        break

        screen.fill(BG)
        n = len(env.line)
        for color, extra in ((KERB, 1.4), (ROAD, 0)):
            r = int((env.half + extra) * scale)
            for p in env.line:
                pygame.draw.circle(screen, color, px(p), r)
        for k in range(0, n, 6):
            pygame.draw.line(screen, (105, 115, 130), px(env.line[k]), px(env.line[(k + 2) % n]), 2)
        pygame.draw.circle(screen, (255, 255, 255), px(env.line[0]), 7, 2)
        for (p0, v), (p1, _) in zip(trail, trail[1:]):  # red = slow, cyan = fast
            t = min(v / 30, 1)
            pygame.draw.line(screen, [int(RED[c] + (CYAN[c] - RED[c]) * t) for c in range(3)], px(p0), px(p1), 3)
        if sensors:
            for ang, d in zip(env.heading + RAYS, env._lidar()):
                end = px(env.pos + d * np.array([np.cos(ang), np.sin(ang)]))
                pygame.draw.line(screen, (120, 200, 160), px(env.pos), end, 1)
                pygame.draw.circle(screen, (120, 240, 180), end, 3)
        sprite = pygame.transform.rotozoom(car, -np.degrees(env.heading), max(scale * 5.5 / 44, 0.6))
        screen.blit(sprite, sprite.get_rect(center=px(env.pos)))

        def text(s, y, f=font, color=TEXT):
            screen.blit(f.render(s, True, color), (20, y))

        steer, pedal = np.clip(action, -1, 1)
        text(f"Track {i + 1}/{len(paths)}", 20)
        text(f"{np.linalg.norm(env.vel) * 3.6:3.0f}", 60, big, CYAN)
        text("km/h", 108)
        text(f"Lap   {info.get('progress', 0):4.0%}", 150)
        text(f"Time  {env.steps * 0.1:5.1f}s", 176)
        text(f"Best  {best[i]:5.1f}s" if i in best else "Best     --", 202)
        for label, value, y in (("Steering", steer, 250), ("Throttle / brake", pedal, 300)):
            text(label, y)
            pygame.draw.rect(screen, ROAD, (20, y + 24, 180, 12))
            width = int(abs(value) * 90)
            pygame.draw.rect(screen, CYAN if value >= 0 else RED, (110 if value >= 0 else 110 - width, y + 24, width, 12))
        if done:
            text("LAP COMPLETE" if info["lap"] else "OFF TRACK", 370, font, CYAN if info["lap"] else RED)
        for k, s in enumerate(("SPACE  pause", "N      next track", "S      sensors", "F      fast", "ESC    quit")):
            text(s, H - 140 + k * 24, font, (130, 145, 165))

        pygame.display.flip()
        frame += 1
        if a.frames and frame >= a.frames:
            pygame.image.save(screen, "/tmp/shot.png")
            return
        clock.tick(30)


if __name__ == "__main__":
    main()
