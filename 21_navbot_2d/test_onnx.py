"""Run the ONNX policy WITHOUT PyTorch/SB3 and compare with the original model."""
import time
import numpy as np
import onnxruntime as ort
from navbot_real import NavBotRealEnv

ROOM = dict(room=10.0, n_random_obs=20)
REAL = dict(latency=4, lidar_noise=0.05, speed_scale=0.7, turn_bias=0.3, dropout=0.15)

sess = ort.InferenceSession("navbot_policy.onnx", providers=["CPUExecutionProvider"])


def onnx_action(obs):
    return sess.run(None, {"obs": obs[None, :].astype(np.float32)})[0][0]


# 1) same answer as the original model?
from stable_baselines3 import PPO                     # only for this check
model = PPO.load("ppo_navbot_dr", device="cpu")
rng = np.random.default_rng(0)
diff = 0.0
for _ in range(1000):
    obs = rng.uniform(-1, 1, 21).astype(np.float32)
    a_sb3, _ = model.predict(obs, deterministic=True)
    diff = max(diff, float(np.abs(a_sb3 - onnx_action(obs)).max()))
print(f"max difference SB3 vs ONNX on 1000 inputs: {diff:.7f}")

# 2) how fast?
obs = np.zeros(21, np.float32)
t = time.perf_counter()
for _ in range(1000):
    onnx_action(obs)
print(f"one decision takes {(time.perf_counter() - t):.3f} ms on average "
      f"(robot needs one every 100 ms)")

# 3) drive the real-like robot with ONNX only
env = NavBotRealEnv(**ROOM, **REAL)
goals = 0
for i in range(100):
    obs, _ = env.reset(seed=30_000 + i)
    while True:
        obs, r, term, trunc, info = env.step(onnx_action(obs))
        if term or trunc:
            goals += info["reached"]
            break
print(f"ONNX policy on real-like robot: {goals}% goal reached")