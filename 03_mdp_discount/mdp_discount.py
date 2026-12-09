"""Day 3: discounted return in the corridor."""

import random


class Corridor:
    """Positions 0..size-1. Dock at right end +10, pit at 0 -10, -1 a step."""

    def __init__(self, size=7, start=3):
        """Create a corridor of `size` cells, starting at `start`."""
        self.size = size
        self.start = start
        self.pos = start

    def reset(self):
        """Put the robot back at the start; return the start state."""
        self.pos = self.start
        return self.pos

    def step(self, action):              # 0 = left, 1 = right
        """Move one cell; return (state, reward, done)."""
        self.pos += 1 if action == 1 else -1
        if self.pos == self.size - 1:
            return self.pos, 10, True
        if self.pos == 0:
            return self.pos, -10, True
        return self.pos, -1, False


def random_policy(_state):
    """Pick left or right at random."""
    return random.choice([0, 1])


def always_right_policy(_state):
    """Move right every time."""
    return 1


def evaluate(policy, gamma, size=7, start=3, episodes=10000):
    """Average discounted return G of `policy` over many episodes."""
    env = Corridor(size, start)
    total_g = 0.0
    for _ in range(episodes):
        state = env.reset()
        g, t, done = 0.0, 0, False
        while not done:
            action = policy(state)
            state, reward, done = env.step(action)
            # Discounted return: G = r0 + gamma*r1 + gamma^2*r2 + ...
            g += (gamma ** t) * reward
            t += 1
        total_g += g
    return total_g / episodes


def main():
    """Compare policies and discount factors."""
    print('--- Small corridor (size 7, start 3) ---')
    for gamma in [1.0, 0.9, 0.5]:
        g = evaluate(always_right_policy, gamma)
        print(f'always_right  gamma={gamma}: G = {g:.3f}')
    for gamma in [1.0, 0.9]:
        g = evaluate(random_policy, gamma)
        print(f'random        gamma={gamma}: G = {g:.3f}')

    print('--- Long corridor (size 101, start 50) ---')
    for gamma in [0.9, 0.99, 0.999]:
        g = evaluate(always_right_policy, gamma, size=101, start=50,
                     episodes=100)
        print(f'always_right  gamma={gamma}: G = {g:.3f}')


if __name__ == '__main__':
    main()
