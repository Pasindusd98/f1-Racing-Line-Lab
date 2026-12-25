# 🏎️ Racing Line Lab

**Can software find a fast way around a circuit, and can an agent learn to drive a track it has never seen?**

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![RL](https://img.shields.io/badge/RL-PPO-orange)
![Circuits](https://img.shields.io/badge/Circuits-12-red)
![Status](https://img.shields.io/badge/Status-Research%20prototype-yellow)

| Part | What it does | Method |
|---|---|---|
| **Lap Optimiser** | Racing line, speed, braking and lap time on 12 F1-style circuits in dry, damp and wet | Minimum-curvature line and speed profile |
| **RL Driver** | An agent that steers, accelerates and brakes on unseen tracks | Proximal Policy Optimisation (PPO) |

> The two parts are currently independent. The optimiser does not use reinforcement learning.

<!-- Add your demo here: drag an MP4 or GIF into the GitHub editor -->

## Quick start

```bash
git clone https://github.com/Pasindusd98/f1-Racing-Line-Lab.git
cd f1-Racing-Line-Lab
python -m venv .venv
```

Activate the environment:

```bash
.venv\Scripts\Activate.ps1      # Windows PowerShell
source .venv/bin/activate       # macOS / Linux
```

Install and run:

```bash
pip install -r requirements.txt
python f1.py        # Lap Optimiser
python watch.py     # trained RL agent
```

## Lap Optimiser

| Key | Action |
|---|---|
| ← / → | Change circuit |
| 1 / 2 / 3 | Dry / damp / wet |
| Z | Chase zoom |
| F | Playback speed (1x, 4x, 12x) |
| Space | Pause |
| Esc | Quit |

On the racing line, **red** means braking, **green** throttle and **yellow** cornering.

### How it works
1. **Circuit:** the centre line and track widths are resampled every 5 m.
2. **Racing line:** bounded least squares finds offsets that minimise curvature, keeping a 1.2 m margin from the edges where width allows.
3. **Speed profile:** cornering limits come first, then forward (acceleration) and backward (braking) passes share the available grip.

The car model includes speed-dependent downforce, drag and a power limit. Tyre friction is 1.6 (dry), 1.3 (damp) and 1.0 (wet).

### Simulated lap times
Model estimates, **not** real-world lap times. Reproduce with `python optimiser.py`.

| Circuit | Dry | Damp | Wet |
|---|---|---|---|
| Budapest | 1:26.603 | 1:37.529 | 1:53.785 |
| Catalunya | 1:26.669 | 1:37.386 | 1:53.588 |
| Melbourne | 1:34.428 | 1:44.848 | 2:01.747 |
| Mexico City | 1:23.604 | 1:32.319 | 1:46.178 |
| Montreal | 1:18.047 | 1:26.106 | 1:39.290 |
| Monza | 1:26.121 | 1:33.531 | 1:47.058 |
| Sakhir | 1:35.202 | 1:45.421 | 2:01.885 |
| São Paulo | 1:15.531 | 1:24.229 | 1:38.124 |
| Silverstone | 1:36.671 | 1:48.175 | 2:06.737 |
| Spa | 1:50.498 | 2:02.501 | 2:23.108 |
| Spielberg | 1:11.119 | 1:18.418 | 1:30.656 |
| Zandvoort | 1:20.586 | 1:30.751 | 1:46.723 |

## RL Driver

| Item | Detail |
|---|---|
| Actions | Steering and throttle/brake, continuous in [-1, 1] |
| Observations (17) | 11 distance sensors, forward speed, sideways speed, 4 look-ahead angles |
| Physics | 0.1 s steps, 30 m/s top speed, limited tyre grip (the car can drift) |
| Reward | +0.1 per metre of progress, -0.02 per step, -10 off track, +20 per lap |
| Episode ends | Off track, lap complete, or 150 s |

### Baseline result
After about **450,000 training steps** (one training seed), the included model completed **10/10 test laps** in 24–32 s. Test tracks use different seeds from training but the same generator.

It does **not** yet generalise to sharper layouts: it covered only **11%** of the community hairpin track.

### Commands
```bash
python evaluate.py                                     # 10 test tracks
python evaluate.py --tracks "tracks/community/*.json"  # community challenges
python train.py --model mine.zip                       # train (2M steps by default)
python train.py --model mine.zip --steps 500000
python watch.py --model mine.zip
```

Running a training command again continues from the saved model. Without `--model`, it overwrites the included `ppo_racer.zip`.

In the `watch.py` window: **Space** pause, **N** next track, **S** sensors, **F** fast, **Esc** quit.

## Project structure
```
├── f1.py              # Lap Optimiser viewer
├── optimiser.py       # Racing line and speed profile
├── env.py             # Gymnasium racing environment
├── train.py           # PPO training
├── evaluate.py        # Test-track scoring
├── watch.py           # RL agent viewer
├── ppo_racer.zip      # Trained model (do not unzip)
├── requirements.txt
└── tracks/
    ├── f1/            # Circuit data and its licence
    ├── test/          # Fixed test tracks for the agent
    └── community/     # Your challenges
```

## Contributing

**Add a challenge track.** Create a JSON file in `tracks/community/`. Units are metres, corners are listed in driving order, the road must not cross itself, and the car starts at the first point.

```json
{"width": 10, "points": [[100, 0], [50, 80], [-60, 70], [-100, 0], [-40, -70], [60, -60]]}
```

```bash
python evaluate.py --tracks "tracks/community/your_track.json"
```

Then open a pull request with your result.

**Improve the agent.** Share your training command, seed, step count and scores on both test and community tracks.

> ⚠️ Only load model files you trained or trust. Loading one can run code on your machine.

## Limitations
- Simplified car model: no tyre wear or temperature, fuel load or setup.
- Wet and damp only reduce grip evenly across the whole circuit.
- The racing line is an estimate, not a proven optimal lap.
- Results have not been validated against real telemetry.
- Some circuit layouts may be out of date.

## Roadmap
- [ ] Train the agent on the circuits and compare it with the optimiser
- [ ] Sharper training tracks to solve the hairpin challenge
- [ ] Compare speed traces with public lap data
- [ ] Tyre, fuel and setup modelling
- [ ] Web replay and leaderboard

## Credits
Circuit data: [TUMFTM racetrack-database](https://github.com/TUMFTM/racetrack-database), LGPL-3.0 (see `tracks/f1/LICENSE`).

This is an independent project, not affiliated with or endorsed by Formula 1 or any team.

**Author:** Pasindu Dissanayake
