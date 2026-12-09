"""Epsilon-greedy agent learning which brick grasp method works best."""

import random


class BrickGraspBandit:
    """3 grasp methods. Reward 1 = success, 0 = failure."""

    def __init__(self):
        """Set up the grasp names and their hidden success rates."""
        self.names = ['top', 'left', 'front']
        self.success_prob = [0.60, 0.30, 0.85]   # agent does NOT know these

    def pull(self, action):
        """Try grasp `action`; return 1 on success, 0 on failure."""
        return 1 if random.random() < self.success_prob[action] else 0


def run(epsilon, steps=1000000):
    """Run epsilon-greedy for `steps` pulls; return avg reward, front %, Q."""
    env = BrickGraspBandit()
    k = 3
    # pylint: disable=invalid-name  (Q and N are standard RL notation)
    Q = [0.0] * k          # one Q per action
    N = [0] * k            # one count per action
    total_reward = 0
    front_count = 0

    for _ in range(steps):
        # Step 1: epsilon-greedy action selection
        if random.random() < epsilon:
            action = random.randint(0, k - 1)
        else:
            action = Q.index(max(Q))

        reward = env.pull(action)

        # Step 2: incremental update
        N[action] += 1
        Q[action] = Q[action] + (1.0 / N[action]) * (reward - Q[action])

        total_reward += reward
        if action == 2:
            front_count += 1

    return total_reward / steps, front_count / steps * 100, Q


for eps in [0.0, 0.1, 1.0]:
    avg_r, front_pct, q_values = run(eps)
    print(f'eps={eps}: avg reward={avg_r:.3f}, '
          f'chose front={front_pct:.1f}%, '
          f'Q={[round(q, 2) for q in q_values]}')
