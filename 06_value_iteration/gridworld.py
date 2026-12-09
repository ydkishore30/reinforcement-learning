"""Day 6: value iteration on a 2D gridworld with a slippery floor (cliff walking)."""

GAMMA = 0.9
ROWS, COLS = 4, 6
START = (3, 0)
DOCK = (3, 5)
PITS = {(3, 1), (3, 2), (3, 3), (3, 4)}
WALLS = set()                                   # try adding walls later, e.g. {(1, 2)}
STEP_R, DOCK_R, PIT_R = -1, 10, -100

ACTIONS = {"U": (-1, 0), "D": (1, 0), "L": (0, -1), "R": (0, 1)}
ARROW = {"U": "↑", "D": "↓", "L": "←", "R": "→"}
SIDEWAYS = {"U": ("L", "R"), "D": ("L", "R"), "L": ("U", "D"), "R": ("U", "D")}


def is_terminal(s):
    return s == DOCK or s in PITS


def move(s, a):
    """One deterministic move. Hitting the edge or a wall -> stay in place."""
    dr, dc = ACTIONS[a]
    r, c = s[0] + dr, s[1] + dc
    if not (0 <= r < ROWS and 0 <= c < COLS) or (r, c) in WALLS:
        return s
    return (r, c)


def reward(s2):
    if s2 == DOCK:
        return DOCK_R
    if s2 in PITS:
        return PIT_R
    return STEP_R


def outcomes(s, a, slip):
    """Slippery floor (P): intended move with 1-slip, each sideways move with slip/2."""
    side1, side2 = SIDEWAYS[a]
    return [(1 - slip, move(s, a)),
            (slip / 2, move(s, side1)),
            (slip / 2, move(s, side2))]


def q_value(V, s, a, slip):                     # pylint: disable=invalid-name
    """Q(s,a) = sum over outcomes of P × (r + γ V(s'))."""
    return sum(p * (reward(s2) + GAMMA * V[s2]) for p, s2 in outcomes(s, a, slip))


def value_iteration(slip, sweeps=200):
    V = {(r, c): 0.0 for r in range(ROWS) for c in range(COLS)}   # pylint: disable=invalid-name
    for _ in range(sweeps):
        new_V = dict(V)                                           # pylint: disable=invalid-name
        for s in V:
            if is_terminal(s) or s in WALLS:
                continue
            # TODO: Bellman optimality — the BEST q_value over all actions
            new_V[s] = max(q_value(V, s, a, slip) for a in ACTIONS)
        V = new_V
    return V


def best_policy(V, slip):                        # pylint: disable=invalid-name
    """At the end: in every state pick the action with the highest Q."""
    return {s: max(ACTIONS, key=lambda a: q_value(V, s, a, slip))
            for s in V if not is_terminal(s) and s not in WALLS}


def show(V, policy):                             # pylint: disable=invalid-name
    for r in range(ROWS):
        arrows, values = [], []
        for c in range(COLS):
            s = (r, c)
            if s == DOCK:
                arrows.append(" D ")
            elif s in PITS:
                arrows.append(" X ")
            elif s in WALLS:
                arrows.append(" █ ")
            else:
                arrows.append(f" {ARROW[policy[s]]} ")
            values.append(f"{V[s]:6.2f}")
        print("".join(arrows), "   ", " ".join(values))


def planned_path(policy):
    """Follow the arrows from START (ignoring slips) to see the chosen route."""
    s, path = START, [START]
    for _ in range(30):
        if is_terminal(s):
            break
        s = move(s, policy[s])
        path.append(s)
    return path


for slip in [0.0, 0.1, 0.2, 0.3]:
    V = value_iteration(slip)
    policy = best_policy(V, slip)
    print(f"--- slip = {slip} ---")
    show(V, policy)
    print("route:", planned_path(policy))
    print()