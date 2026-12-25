import argparse, os
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv
from env import RacingEnv

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2_000_000)
    ap.add_argument("--envs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default="ppo_racer.zip")
    a = ap.parse_args()
    envs = make_vec_env(RacingEnv, a.envs, seed=a.seed, vec_env_cls=SubprocVecEnv)
    resume = os.path.exists(a.model)
    model = (PPO.load(a.model, env=envs, device="cpu") if resume else
             PPO("MlpPolicy", envs, n_steps=1024, batch_size=256, gamma=0.995,
                 ent_coef=0.005, seed=a.seed, device="cpu", verbose=0))
    model.learn(a.steps, reset_num_timesteps=not resume)
    model.save(a.model)
    print("saved", a.model, "total steps", model.num_timesteps)
