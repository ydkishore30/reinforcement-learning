"""Is the cheetah running on its feet or flipped on its back?"""

import numpy as np
import gymnasium as gym
from stable_baselines3 import SAC

model = SAC.load("best/best_model", device="cpu")
env = gym.make("HalfCheetah-v5")

for run in range(3):
    state, _ = env.reset(seed=run)
    angles, total = [], 0.0
    for _ in range(1000):
        action, _ = model.predict(state, deterministic=True)
        state, reward, terminated, truncated, _ = env.step(action)
        total += reward
        angles.append(state[1])           # body tilt angle (radians), 0 = upright
        if terminated or truncated:
            break
    tilt = np.degrees(np.mean(np.abs(angles)))
    posture = "on its FEET 🐆" if tilt < 60 else "FLIPPED on its back 🤸"
    print(f"run {run + 1}: score = {total:.0f}   average tilt = {tilt:.0f}°  ->  {posture}")