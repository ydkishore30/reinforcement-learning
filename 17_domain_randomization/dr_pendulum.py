"""Domain randomization: train on ONE pendulum vs MANY random pendulums, test on unseen ones."""

import gymnasium as gym
import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.evaluation import evaluate_policy

STEPS = 30_000


class RandomPhysics(gym.Wrapper):
    """At every reset, give the pendulum a random mass and length."""

    def __init__(self, env, mass_range, length_range):
        super().__init__(env)
        self.mass_range = mass_range
        self.length_range = length_range

    def reset(self, **kwargs):
        pendulum = self.env.unwrapped
        pendulum.m = np.random.uniform(*self.mass_range)
        pendulum.l = np.random.uniform(*self.length_range)
        return self.env.reset(**kwargs)


def make_test_env(mass):
    """A 'real' pendulum with a mass the robot may never have seen."""
    env = gym.make("Pendulum-v1")
    env.unwrapped.m = mass
    return env


np.random.seed(0)

print("Training robot A on ONE pendulum (mass 1.0) ...")
robot_a = SAC("MlpPolicy", gym.make("Pendulum-v1"), seed=0, device="cpu")
robot_a.learn(total_timesteps=STEPS)

print("Training robot B on RANDOM pendulums (mass 0.7–1.4, length 0.8–1.2) ...")
dr_env = RandomPhysics(gym.make("Pendulum-v1"), mass_range=(0.7, 1.4), length_range=(0.8, 1.2))
robot_b = SAC("MlpPolicy", dr_env, seed=0, device="cpu")
robot_b.learn(total_timesteps=STEPS)

print("\nTesting on 'real' pendulums (closer to 0 is better), 30 games each:")
print("   mass    robot A (one)    robot B (random)")
for mass in [1.0, 1.4, 1.6, 1.8]:                                   # heavier than anything trained on
    a, _ = evaluate_policy(robot_a, make_test_env(mass), n_eval_episodes=30, deterministic=True)
    b, _ = evaluate_policy(robot_b, make_test_env(mass), n_eval_episodes=30, deterministic=True)
    print(f"   {mass:.1f}    {a:10.0f}        {b:10.0f}")