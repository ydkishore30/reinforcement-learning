"""REINFORCE (policy gradient) on CartPole: learn WHAT to do, not how good each action is."""

import gymnasium as gym
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

GAMMA = 0.99
LR = 1e-3
EPISODES = 1500

torch.manual_seed(0)
env = gym.make("CartPole-v1")

# Policy network: state (4 numbers) -> a score for each action (2 numbers)
policy = nn.Sequential(
    nn.Linear(4, 128), nn.ReLU(),
    nn.Linear(128, 2),
)
optimizer = torch.optim.Adam(policy.parameters(), lr=LR)

scores = []
for ep in range(EPISODES):
    state, _ = env.reset(seed=ep)
    log_probs, rewards = [], []
    done = False

    # 1. Play one whole episode, rolling the dice at every step
    while not done:
        logits = policy(torch.tensor(state, dtype=torch.float32))
        dist = Categorical(logits=logits)           # scores -> probabilities, e.g. [0.3, 0.7]
        action = dist.sample()                      # roll the dice
        log_probs.append(dist.log_prob(action))     # remember log π(a|s)
        state, reward, terminated, truncated, _ = env.step(action.item())
        rewards.append(reward)
        done = terminated or truncated

    # 2. G for every step, walking backwards (same as Monte Carlo: G = r + γ·G)
    returns, G = [], 0.0
    for r in reversed(rewards):
        G = r + GAMMA * G
        returns.insert(0, G)
    returns = torch.tensor(returns)
    # above-average steps get pushed UP, below-average steps get pushed DOWN
    returns = (returns - returns.mean()) / (returns.std() + 1e-8)

    # 3. Push up the probability of actions that led to good G
    log_probs = torch.stack(log_probs)
    # TODO: loss = − (log π(a|s) × G), summed over all steps of the episode
    #       hint: -(log_probs * returns).sum()
    loss = -(log_probs * returns).sum()

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    scores.append(sum(rewards))
    if (ep + 1) % 50 == 0:
        print(f"episode {ep + 1:4d}   avg score (last 50) = {np.mean(scores[-50:]):6.1f}")

torch.save(policy.state_dict(), "reinforce_cartpole.pt")
print("saved reinforce_cartpole.pt")