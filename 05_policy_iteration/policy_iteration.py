"""Day 5: policy iteration on the corridor — the computer finds the best policy itself."""

GAMMA = 0.9
SIZE = 7
STEP_R, GOAL_R, PIT_R = -1, 10, -10


def make_env(dock_on_right=True):
    """Return (dock, pit) positions."""
    return (SIZE - 1, 0) if dock_on_right else (0, SIZE - 1)


def step(s, a, dock, pit):
    """Environment rules: action 0 = left, 1 = right."""
    s2 = s + 1 if a == 1 else s - 1
    if s2 == dock:
        return s2, GOAL_R
    if s2 == pit:
        return s2, PIT_R
    return s2, STEP_R


def evaluate(policy, dock, pit, sweeps=200):
    """Day 4: Bellman policy evaluation. policy[s] = [P(left), P(right)]."""
    V = [0.0] * SIZE                                   # pylint: disable=invalid-name
    for _ in range(sweeps):
        new_V = V[:]                                   # pylint: disable=invalid-name
        for s in range(SIZE):
            if s in (dock, pit):
                continue
            v = 0.0
            for a, p in enumerate(policy[s]):
                s2, r = step(s, a, dock, pit)
                v += p * (r + GAMMA * V[s2])
            new_V[s] = v
        V = new_V
    return V


def improve(V, dock, pit):                             # pylint: disable=invalid-name
    """Day 5: in every state pick the action with the higher Q."""
    new_policy = []
    for s in range(SIZE):
        if s in (dock, pit):
            new_policy.append([0.5, 0.5])              # terminal: no decision needed
            continue
        q = []
        for a in (0, 1):
            s2, r = step(s, a, dock, pit)
            q.append(r + GAMMA * V[s2])                # Q(s, a)
        # TODO: if q[0] (left) is bigger -> [1.0, 0.0], otherwise -> [0.0, 1.0]
        best = [1.0, 0.0] if q[0] > q[1] else [0.0, 1.0]
        new_policy.append(best)
    return new_policy


def show(policy, dock, pit):
    """Draw the policy as arrows."""
    out = []
    for s in range(SIZE):
        if s == dock:
            out.append("D")
        elif s == pit:
            out.append("X")
        elif policy[s] == [1.0, 0.0]:
            out.append("←")
        elif policy[s] == [0.0, 1.0]:
            out.append("→")
        else:
            out.append("?")                            # random 50/50
    return " ".join(out)


def policy_iteration(dock_on_right=True):
    dock, pit = make_env(dock_on_right)
    policy = [[0.5, 0.5] for _ in range(SIZE)]         # start: random policy
    for round_no in range(1, 20):
        V = evaluate(policy, dock, pit)                # 1. EVALUATE
        print(f"round {round_no}: {show(policy, dock, pit)}   "
              f"V = {[round(v, 2) for v in V]}")
        new_policy = improve(V, dock, pit)             # 2. IMPROVE
        if new_policy == policy:                       # 3. changed?
            print("policy stable -> optimal!\n")
            return
        policy = new_policy


print("=== Dock on the RIGHT ===")
policy_iteration(dock_on_right=True)
print("=== Dock on the LEFT ===")
policy_iteration(dock_on_right=False)