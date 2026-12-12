"""Odometry drift test.
Old DR model: never saw odometry errors in training.
New DR model: trained with random odometry errors too.
Both tested on the real-like robot WITH odometry drift."""
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv
from navbot_real import NavBotRealEnv

ROOM = dict(room=10.0, n_random_obs=20)
STEPS = 600_000
REAL = dict(latency=4, lidar_noise=0.05, speed_scale=0.7, turn_bias=0.3, dropout=0.15)
DRIFT = dict(odom_scale=1.08, odom_drift=0.01)        # encoders 8% wrong + heading drift


def success_rate(model, n=100, **kw):
    env = NavBotRealEnv(**ROOM, **kw)
    goals = 0
    for i in range(n):
        obs, _ = env.reset(seed=30_000 + i)
        while True:
            action, _ = model.predict(obs, deterministic=True)
            obs, r, term, trunc, info = env.step(action)
            if term or trunc:
                goals += info["reached"]
                break
    return 100.0 * goals / n


if __name__ == "__main__":
    old = PPO.load("ppo_navbot_dr", device="cpu")
    print("training new DR model with odometry errors ...")
    venv = make_vec_env(NavBotRealEnv, n_envs=8, vec_env_cls=SubprocVecEnv,
                        env_kwargs=dict(randomize=True, randomize_odom=True,
                                        **ROOM))
    new = PPO("MlpPolicy", venv, device="cpu", seed=0, verbose=0)
    new.learn(STEPS)
    new.save("ppo_navbot_dr_odom")
    venv.close()

    for name, m in [("old DR (no odom errors)", old), ("new DR (with odom errors)", new)]:
        a = success_rate(m, **REAL)
        b = success_rate(m, **REAL, **DRIFT)
        print(f"{name:26s} real-like = {a:5.1f}%   real-like + odom drift = {b:5.1f}%")