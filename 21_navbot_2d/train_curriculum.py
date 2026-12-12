"""Hard task: 10x10 m room, 20 random obstacles.
A) DIRECT: train on the hard room from step 0
B) CURRICULUM: small easy room -> medium -> hard room
Both get the same total steps. Success is always tested on the HARD room."""
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv
from navbot_env import NavBot2DEnv

HARD = (10.0, 20)                       # (room size m, number of obstacles)
CHUNK = 50_000
# (room, obstacles, steps) - easy -> hard
CURRICULUM = [(5.0, 3, 150_000), (7.5, 10, 150_000), (10.0, 20, 300_000)]
DIRECT = [(10.0, 20, 600_000)]


def greedy(obs):
    """Simple classical controller: turn to goal, drive straight. No learning."""
    cos_g, sin_g = obs[17], obs[18]
    return [1.0 if cos_g > 0.9 else -1.0, max(-1.0, min(1.0, 3 * sin_g))]


def success_rate(model, n=50):
    env = NavBot2DEnv(room=HARD[0], n_random_obs=HARD[1])
    goals = 0
    for i in range(n):
        obs, _ = env.reset(seed=20_000 + i)     # same 50 hard rooms for all
        while True:
            if model == "greedy":
                action = greedy(obs)
            else:
                action, _ = model.predict(obs, deterministic=True)
            obs, r, term, trunc, info = env.step(action)
            if term or trunc:
                goals += info["reached"]
                break
    return 100.0 * goals / n


def run(name, schedule):
    venv = make_vec_env(NavBot2DEnv, n_envs=8, vec_env_cls=SubprocVecEnv)
    model = PPO("MlpPolicy", venv, device="cpu", seed=0, verbose=0)
    steps, rates, done = [], [], 0
    for room, n_obs, stage_steps in schedule:
        venv.env_method("set_level", room, n_obs)       # change difficulty
        for _ in range(stage_steps // CHUNK):
            model.learn(CHUNK, reset_num_timesteps=False)
            done += CHUNK
            steps.append(done)
            rates.append(success_rate(model))
            print(f"{name:10s} room={room:4.1f}m obs={n_obs}  steps={done:7d}  "
                  f"HARD-room success = {rates[-1]:5.1f}%")
    model.save(f"ppo_navbot_{name}")
    venv.close()
    return steps, rates


if __name__ == "__main__":
    base = success_rate("greedy")
    print(f"greedy (no RL) success = {base:.1f}%   <- RL must beat this")
    results = {"direct": run("direct", DIRECT),
               "curriculum": run("curriculum", CURRICULUM)}
    for name, (s, r) in results.items():
        plt.plot(s, r, marker="o", label=name)
    plt.axhline(base, color="red", ls=":", label="greedy (no RL)")
    plt.axvline(150_000, color="gray", ls="--"); plt.axvline(300_000, color="gray", ls="--")
    plt.xlabel("training steps"); plt.ylabel("success in 10x10 room (%)")
    plt.legend(); plt.title("Direct vs Curriculum"); plt.grid(True)
    plt.savefig("curriculum.png")
    print("saved curriculum.png  (close the window to exit)")
    plt.show()