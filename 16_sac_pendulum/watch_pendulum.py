"""Watch the trained SAC swing the pendulum up and balance it."""

import gymnasium as gym
from stable_baselines3 import SAC

model = SAC.load("sac_pendulum", device="cpu")
env = gym.make("Pendulum-v1", render_mode="human")
for game in range(3):
    state, _ = env.reset(seed=100 + game)
    done, score = False, 0.0
    while not done:
        action, _ = model.predict(state, deterministic=True)
        state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        score += reward
    print(f"game {game + 1}: score = {score:.0f}")
env.close()