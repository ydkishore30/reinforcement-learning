"""SAC vs PPO on Pendulum (continuous action) with the SAME small budget of experience."""

import gymnasium as gym
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.evaluation import evaluate_policy

STEPS = 20_000            # small budget: like a real robot where every try is costly

results = {}
for name, Algo in [("PPO", PPO), ("SAC", SAC)]:
    print(f"\n===== training {name} for {STEPS} steps =====")
    env = gym.make("Pendulum-v1")
    model = Algo("MlpPolicy", env, verbose=0, seed=0, device="cpu")
    model.learn(total_timesteps=STEPS, progress_bar=False)
    model.save(f"{name.lower()}_pendulum")
    mean, std = evaluate_policy(model, env, n_eval_episodes=10, deterministic=True)
    results[name] = (mean, std)
    print(f"{name}: score = {mean:.0f} ± {std:.0f}")

print("\n===== result (closer to 0 is better, random ≈ -1200) =====")
for name, (mean, std) in results.items():
    print(f"  {name}: {mean:7.0f} ± {std:.0f}")