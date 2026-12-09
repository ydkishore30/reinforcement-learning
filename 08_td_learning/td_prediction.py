"""Day 9: TD(0) prediction — learn V(s) after EVERY step, no model, no waiting for the end."""

import random

GAMMA = 0.9


class Corridor:
    """Same corridor. The agent can only reset() and step()."""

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


def td_prediction(policy, num_episodes, alpha):
    env = Corridor()
    V = [0.0] * 7                              # pylint: disable=invalid-name
    for _ in range(num_episodes):
        state = env.reset()
        done = False
        while not done:
            action = policy(state)
            next_state, reward, done = env.step(action)

            # TODO 1: TD target = r + γ × V(s')     (V of pit/dock stays 0)
            target = reward + GAMMA * V[next_state] 
            # TODO 2: V(s) ← V(s) + α × (target − V(s))
            V[state] = V[state] + alpha * (target - V[state])

            state = next_state                 # learn, then move on — no waiting!
    return V


DAY4 = [0.0, -8.69, -7.09, -4.84, -1.45, 3.85, 0.0]

print("--- More episodes (alpha = 0.1) ---")
random.seed(0)
for n in [10, 100, 1000, 10000]:
    V = td_prediction(random_policy, n, alpha=0.1)
    print(f"{n:6d} episodes: V = {[round(v, 2) for v in V]}")

print("\n--- Different alpha (1000 episodes) ---")
for a in [0.01, 0.1, 0.5]:
    random.seed(0)
    V = td_prediction(random_policy, 1000, alpha=a)
    print(f"alpha = {a:4}:  V = {[round(v, 2) for v in V]}")

print(f"\nDay 4 (with model):  V = {DAY4}")