"""Q-learning on Gymnasium FrozenLake (slippery ice, sparse reward)."""

import random

import gymnasium as gym
import numpy as np

GAMMA = 0.99
ARROWS = "←↓→↑"                      # FrozenLake actions: 0 left, 1 down, 2 right, 3 up


def eps_greedy(Q, s, eps, n_actions):            # pylint: disable=invalid-name
    if random.random() < eps:
        return random.randrange(n_actions)
    return int(np.argmax(Q[s]))


def train(slippery, episodes=20000, alpha=0.1, eps_start=1.0, eps_end=0.05, seed=0):
    random.seed(seed)
    env = gym.make("FrozenLake-v1", is_slippery=slippery)
    n_states, n_actions = env.observation_space.n, env.action_space.n
    Q = np.zeros((n_states, n_actions))           # pylint: disable=invalid-name
    wins = []
    for ep in range(episodes):
        # epsilon decay: 1.0 -> 0.05 over the first 80% of training
        eps = max(eps_end, eps_start - (eps_start - eps_end) * ep / (episodes * 0.8))
        s, _ = env.reset(seed=seed + ep)
        done = False
        while not done:
            a = eps_greedy(Q, s, eps, n_actions)
            s2, r, terminated, truncated, _ = env.step(a)
            done = terminated or truncated
            # TODO: Q-learning target = r + γ × max Q(s2)    (if terminated: just r)
            #       hint: np.max(Q[s2])
            target = r + GAMMA * np.max(Q[s2]) if not done else r
            Q[s, a] += alpha * (target - Q[s, a])
            s = s2
        wins.append(r)
    return Q, wins


def evaluate(Q, slippery, n=1000):                # pylint: disable=invalid-name
    """Play n games with NO exploration and count how often we reach G."""
    env = gym.make("FrozenLake-v1", is_slippery=slippery)
    wins = 0
    for i in range(n):
        s, _ = env.reset(seed=10_000 + i)
        done = False
        while not done:
            s, r, terminated, truncated, _ = env.step(int(np.argmax(Q[s])))
            done = terminated or truncated
        wins += r
    return wins / n


def show(Q):                                      # pylint: disable=invalid-name
    desc = gym.make("FrozenLake-v1").unwrapped.desc.astype(str)
    for r in range(4):
        print("  " + " ".join(desc[r, c] if desc[r, c] in "HG"
                              else ARROWS[int(np.argmax(Q[r * 4 + c]))] for c in range(4)))


for slippery in [False, True]:
    Q, wins = train(slippery)
    print(f"\n===== slippery = {slippery} =====")
    print("Learning progress (success rate per 4000 episodes):")
    for i in range(0, 20000, 4000):
        print(f"  episodes {i:5d}-{i + 3999:5d}: {np.mean(wins[i:i + 4000]):.2f}")
    print("Learned policy:")
    show(Q)
    print(f"Success rate WITHOUT exploration: {evaluate(Q, slippery):.0%}")