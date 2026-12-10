"""PPO on CartPole with Stable-Baselines3 — how RL is done in real projects."""

import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.evaluation import evaluate_policy

env = gym.make("CartPole-v1")

# Actor + Critic networks, clip, advantages... all inside this one line
model = PPO("MlpPolicy", env, verbose=1, seed=0, device="cpu")

model.learn(total_timesteps=100_000)       # 100k steps of experience
model.save("ppo_cartpole")

mean, std = evaluate_policy(model, env, n_eval_episodes=20, deterministic=True)
print(f"\nPPO score over 20 games: {mean:.1f} ± {std:.1f}")