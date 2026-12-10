"""DQN on CartPole: Q-learning with a neural network instead of a table."""

import random
from collections import deque

import gymnasium as gym
import numpy as np
import torch
from torch import nn

device = "cuda" if torch.cuda.is_available() else "cpu"

GAMMA = 0.99
LR = 1e-3                          # α
BATCH = 64                         # pages taken from the diary each time
BUFFER_SIZE = 50_000               # diary size
START_TRAINING = 1_000             # collect some experience first
TARGET_UPDATE = 500                # copy q_net -> target_net every 500 steps
EPS_START, EPS_END, EPS_DECAY_STEPS = 1.0, 0.05, 10_000
EPISODES = 1500


def make_net(n_obs, n_act):
    """state (4 numbers) -> Q for each action (2 numbers)."""
    return nn.Sequential(
        nn.Linear(n_obs, 128), nn.ReLU(),
        nn.Linear(128, 128), nn.ReLU(),
        nn.Linear(128, n_act),
    ).to(device)


env = gym.make("CartPole-v1")
n_obs, n_act = env.observation_space.shape[0], env.action_space.n

q_net = make_net(n_obs, n_act)
target_net = make_net(n_obs, n_act)
target_net.load_state_dict(q_net.state_dict())        # trick 2: frozen copy
optimizer = torch.optim.Adam(q_net.parameters(), lr=LR)
buffer = deque(maxlen=BUFFER_SIZE)                     # trick 1: replay buffer


def choose_action(state, eps):
    """ε-greedy, but the Q values come from the network."""
    if random.random() < eps:
        return env.action_space.sample()
    with torch.no_grad():
        q = q_net(torch.tensor(state, dtype=torch.float32, device=device))
    return int(q.argmax())


def train_step():
    batch = random.sample(buffer, BATCH)               # random pages from the diary
    s, a, r, s2, term = zip(*batch)
    s = torch.tensor(np.array(s), dtype=torch.float32, device=device)
    a = torch.tensor(a, dtype=torch.int64, device=device)
    r = torch.tensor(r, dtype=torch.float32, device=device)
    s2 = torch.tensor(np.array(s2), dtype=torch.float32, device=device)
    term = torch.tensor(term, dtype=torch.float32, device=device)

    q_sa = q_net(s).gather(1, a.unsqueeze(1)).squeeze(1)    # Q(s, a) for the action taken
    with torch.no_grad():
        max_next = target_net(s2).max(dim=1).values         # max Q(s', ·) from the FROZEN copy
        # TODO: Q-learning target = r + γ × max_next, but just r if terminal
        #       hint: multiply max_next by (1 - term)  -> becomes 0 when term = 1
        target = r + GAMMA * max_next * (1 - term)

    loss = nn.functional.smooth_l1_loss(q_sa, target)       # (target - Q)², gentler for big errors
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()


random.seed(0)
torch.manual_seed(0)
step, scores = 0, []
for ep in range(EPISODES):
    state, _ = env.reset(seed=ep)
    done, score = False, 0
    while not done:
        eps = max(EPS_END, EPS_START - (EPS_START - EPS_END) * step / EPS_DECAY_STEPS)
        action = choose_action(state, eps)
        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        buffer.append((state, action, reward, next_state, float(terminated)))   # write in diary
        state = next_state
        score += reward
        step += 1
        if len(buffer) >= START_TRAINING:
            train_step()
        if step % TARGET_UPDATE == 0:
            target_net.load_state_dict(q_net.state_dict())  # refresh the frozen copy
    scores.append(score)
    if (ep + 1) % 20 == 0:
        print(f"episode {ep + 1:3d}   avg score (last 20) = {np.mean(scores[-20:]):6.1f}   eps = {eps:.2f}")

torch.save(q_net.state_dict(), "dqn_cartpole.pt")
print("saved dqn_cartpole.pt")