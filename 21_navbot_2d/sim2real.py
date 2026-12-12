"""Sim-to-real gap test.
Train A: perfect simulator          (like we did before)
Train B: domain randomization (DR)  (new random problems every episode)
Test both on: PERFECT sim  and  "REAL-LIKE" robot
(0.4 s latency, 5 cm lidar noise, 70% speed, curves to one side, 15% lidar rays lost)"""
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv
from navbot_real import NavBotRealEnv

ROOM = dict(room=10.0, n_random_obs=20)
STEPS = 600_000
REAL = dict(latency=4, lidar_noise=0.05, speed_scale=0.7,    # our "real NavBot"
            turn_bias=0.3, dropout=0.15)


def success_rate(model, n=100, **real):
    env = NavBotRealEnv(**ROOM, **real)
    goals = 0
    for i in range(n):
        obs, _ = env.reset(seed=30_000 + i)          # same 100 rooms for all tests
        while True:
            action, _ = model.predict(obs, deterministic=True)
            obs, r, term, trunc, info = env.step(action)
            if term or trunc:
                goals += info["reached"]
                break
    return 100.0 * goals / n


def train(name, randomize):
    venv = make_vec_env(NavBotRealEnv, n_envs=8, vec_env_cls=SubprocVecEnv,
                        env_kwargs=dict(randomize=randomize, **ROOM))
    model = PPO("MlpPolicy", venv, device="cpu", seed=0, verbose=0)
    print(f"training {name} ({STEPS} steps) ...")
    model.learn(STEPS)
    model.save(f"ppo_navbot_{name}")
    venv.close()
    return model


if __name__ == "__main__":
    models = {"perfect-sim": train("perfect", randomize=False),
              "domain-rand": train("dr", randomize=True)}

    table = {}
    for name, model in models.items():
        p = success_rate(model)
        r = success_rate(model, **REAL)
        table[name] = (p, r)
        print(f"{name:12s}  perfect sim = {p:5.1f}%   real-like robot = {r:5.1f}%")

    x = range(2)
    for k, (name, (p, r)) in enumerate(table.items()):
        plt.bar([i + k * 0.35 for i in x], [p, r], width=0.35, label=name)
    plt.xticks([i + 0.175 for i in x], ["perfect sim", "real-like robot"])
    plt.ylabel("goal reached (%)"); plt.ylim(0, 100)
    plt.title("Sim-to-real gap"); plt.legend(); plt.grid(axis="y")
    plt.savefig("sim2real.png")
    print("saved sim2real.png  (close the window to exit, no Ctrl+C)")
    plt.show()