"""Watch the trained DQN balance the pole (no exploration, eps = 0)."""

import gymnasium as gym
import torch
from torch import nn

device = "cuda" if torch.cuda.is_available() else "cpu"
net = nn.Sequential(
    nn.Linear(4, 128), nn.ReLU(),
    nn.Linear(128, 128), nn.ReLU(),
    nn.Linear(128, 2),
).to(device)
net.load_state_dict(torch.load("dqn_cartpole.pt", map_location=device))

env = gym.make("CartPole-v1", render_mode="human")
for game in range(3):
    state, _ = env.reset(seed=1000 + game)
    done, score = False, 0
    while not done:
        with torch.no_grad():
            action = int(net(torch.tensor(state, dtype=torch.float32, device=device)).argmax())
        state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        score += reward
    print(f"game {game + 1}: score = {score:.0f}")
env.close()