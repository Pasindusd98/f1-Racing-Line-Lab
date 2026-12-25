import argparse, glob
import numpy as np
from stable_baselines3 import PPO
from env import RacingEnv

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="ppo_racer.zip")
ap.add_argument("--tracks", default="tracks/test/*.json")
a = ap.parse_args()
model = PPO.load(a.model, device="cpu")
results = []
for path in sorted(glob.glob(a.tracks)):
    env = RacingEnv(path)
    obs, _ = env.reset(seed=0)
    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, term, trunc, info = env.step(action)
        done = term or trunc
    results.append(info)
    print(f"{path}: {info['progress']:.0%} of lap" + (f" in {info['time']:.1f}s" if info["lap"] else ""))
if results:
    print(f"Completed {sum(r['lap'] for r in results)}/{len(results)}, "
          f"mean progress {np.mean([r['progress'] for r in results]):.0%}")
