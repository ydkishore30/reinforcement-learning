"""SAC teaches a MuJoCo HalfCheetah to run — nobody tells it how."""

import gymnasium as gym
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor

STEPS = 100_000

env = gym.make("HalfCheetah-v5")
eval_env = Monitor(gym.make("HalfCheetah-v5"))

# Every 10,000 steps: test the robot (no exploration) and save the best version
eval_callback = EvalCallback(
    eval_env,
    eval_freq=10_000,
    n_eval_episodes=3,
    deterministic=True,
    best_model_save_path="./best",
    verbose=1,
)

model = SAC("MlpPolicy", env, seed=0, device="cpu", verbose=0)
model.learn(total_timesteps=STEPS, callback=eval_callback, progress_bar=True)
model.save("sac_cheetah")
print("saved sac_cheetah.zip  (best version in ./best/best_model.zip)")