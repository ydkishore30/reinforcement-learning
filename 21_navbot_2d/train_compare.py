"""PPO on NavBot: SPARSE reward vs DENSE reward. Draws success-rate graph."""
import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv
from navbot_env import NavBot2DEnv

OBSTACLES = [(2.5, 2.5, 0.5), (1.2, 3.8, 0.3)]
TOTAL_STEPS = 300_000
CHUNK = 25_000            # check success after every 25k steps


def success_rate(model, n=50):
    env = NavBot2DEnv(obstacles=OBSTACLES)
    goals = 0
    for i in range(n):
        obs, _ = env.reset(seed=10_000 + i)      # same 50 test rooms for both
        while True:
            action, _ = model.predict(obs, deterministic=True)
            obs, r, term, trunc, info = env.step(action)
            if term or trunc:
                goals += info["reached"]
                break
    return 100.0 * goals / n


if __name__ == "__main__":
    results = {}
    for mode in ["sparse", "dense"]:
        venv = make_vec_env(NavBot2DEnv, n_envs=8, vec_env_cls=SubprocVecEnv,
                            env_kwargs=dict(obstacles=OBSTACLES, reward_mode=mode))
        model = PPO("MlpPolicy", venv, device="cpu", seed=0, verbose=0)
        steps, rates = [], []
        for k in range(TOTAL_STEPS // CHUNK):
            model.learn(CHUNK, reset_num_timesteps=False)
            rate = success_rate(model)
            steps.append((k + 1) * CHUNK)
            rates.append(rate)
            print(f"{mode:6s}  steps={steps[-1]:7d}  goal reached = {rate:5.1f}%")
        model.save(f"ppo_navbot_{mode}")
        venv.close()
        results[mode] = (steps, rates)

    for mode, (s, r) in results.items():
        plt.plot(s, r, marker="o", label=mode)
    plt.xlabel("training steps"); plt.ylabel("goal reached (%)")
    plt.title("NavBot PPO: sparse vs dense reward"); plt.legend(); plt.grid(True)
    plt.savefig("sparse_vs_dense.png"); plt.show()