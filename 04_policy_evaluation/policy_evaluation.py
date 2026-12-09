"""Day 4: policy evaluation with the Bellman equation."""

GAMMA = 0.9
SIZE = 7                     # positions 0..6, 0 = pit, 6 = dock
STEP_R, DOCK_R, PIT_R = -1, 10, -10


def step(s, a):
    """Environment rules: from state s, action a (0=left, 1=right) -> (next_state, reward)."""
    s2 = s + 1 if a == 1 else s - 1
    if s2 == SIZE - 1:
        return s2, DOCK_R
    if s2 == 0:
        return s2, PIT_R
    return s2, STEP_R


def is_terminal(s):
    return s == 0 or s == SIZE - 1


def evaluate(policy_probs, sweeps=100):
    """policy_probs(s) returns [P(left), P(right)]. Returns V for every state."""
    V = [0.0] * SIZE                       # pylint: disable=invalid-name
    for _ in range(sweeps):
        new_V = V[:]                       # pylint: disable=invalid-name
        for s in range(SIZE):
            if is_terminal(s):
                continue                   # V(pit) = V(dock) = 0, no future
            v = 0.0
            for a, p in enumerate(policy_probs(s)):
                s2, r = step(s, a)
                # TODO: add this action's share:  p × (r + γ × V(s2))
                v += p * (r + GAMMA * V[s2])
            new_V[s] = v
        V = new_V
    return V


def always_right(s):
    return [0.0, 1.0]


def random_policy(s):
    return [0.5, 0.5]


for name, policy in [("always_right", always_right), ("random", random_policy)]:
    V = evaluate(policy)
    print(f"{name:13s} V = {[round(v, 2) for v in V]}")