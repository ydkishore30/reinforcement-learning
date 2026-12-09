"""Day 8: Monte Carlo prediction — learn V(s) only by playing episodes (no model)."""

import random

GAMMA = 0.9


class Corridor:
    """Same as Day 1. The agent can only reset() and step() — no peeking."""

    def __init__(self, size=7, start=3):
        self.size = size
        self.start = start
        self.pos = start

    def reset(self):
        self.pos = self.start
        return self.pos

    def step(self, action):                    # 0 = left, 1 = right
        self.pos += 1 if action == 1 else -1
        if self.pos == self.size - 1:
            return self.pos, 10, True
        if self.pos == 0:
            return self.pos, -10, True
        return self.pos, -1, False


def random_policy(state):
    return random.choice([0, 1])


def play_episode(env, policy):
    """Play one full episode. Returns a list of (state, reward) pairs."""
    episode = []
    state = env.reset()
    done = False
    while not done:
        action = policy(state)
        next_state, reward, done = env.step(action)
        episode.append((state, reward))
        state = next_state
    return episode


def mc_prediction(policy, num_episodes):
    env = Corridor()
    V = [0.0] * 7                              # pylint: disable=invalid-name
    N = [0] * 7                                # pylint: disable=invalid-name
    for _ in range(num_episodes):
        episode = play_episode(env, policy)

        # Walk BACKWARDS through the episode, building G = r + γ·G
        G = 0.0                                # pylint: disable=invalid-name
        first_visit_G = {}
        for state, reward in reversed(episode):
            # TODO 1: update G using this step's reward
            G = reward + GAMMA * G
            first_visit_G[state] = G           # going backwards, the LAST write = the FIRST visit

        # Day 2 incremental average, with G instead of R
        for state, G in first_visit_G.items():  # pylint: disable=invalid-name
            N[state] += 1
            # TODO 2: V(s) ← V(s) + (1/N) × (G − V(s))
            V[state] += 1 / N[state] * (G - V[state])
    return V, N


random.seed(0)
for n in [10, 100, 1000, 10000]:
    V, N = mc_prediction(random_policy, n)
    print(f"{n:6d} episodes: V = {[round(v, 2) for v in V]}")

print("\nDay 4 (with model):    V = [0.0, -8.69, -7.09, -4.84, -1.45, 3.85, 0.0]")
