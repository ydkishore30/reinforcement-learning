"""Day 10: SARSA on the cliff gridworld — learn by playing, no model."""

import random

GAMMA = 0.9
ROWS, COLS = 4, 6
ACTIONS = ["U", "D", "L", "R"]
DELTA = {"U": (-1, 0), "D": (1, 0), "L": (0, -1), "R": (0, 1)}
ARROW = {"U": "↑", "D": "↓", "L": "←", "R": "→"}


class Cliff:
    """The agent only gets reset() and step(action) — no model."""
    start, dock = (3, 0), (3, 5)
    pits = {(3, 1), (3, 2), (3, 3), (3, 4)}

    def reset(self):
        self.pos, self.t = self.start, 0
        return self.pos

    def step(self, action):
        dr, dc = DELTA[action]
        r, c = self.pos[0] + dr, self.pos[1] + dc
        self.t += 1
        if 0 <= r < ROWS and 0 <= c < COLS:
            self.pos = (r, c)                    # edge -> stay
        if self.pos == self.dock:
            return self.pos, 10, True
        if self.pos in self.pits:
            return self.pos, -50, True
        return self.pos, -1, self.t >= 100       # time limit: 100 steps


def is_terminal(s):
    return s == Cliff.dock or s in Cliff.pits


def eps_greedy(Q, s, eps):                       # pylint: disable=invalid-name
    """Day 2: with probability eps explore, otherwise take the best Q."""
    # TODO 1: if random.random() < eps -> random.choice(ACTIONS)
    #         else -> the action with the highest Q[(s, a)]
    #         hint: max(ACTIONS, key=lambda a: Q[(s, a)])
    if random.random() < eps:
        return random.choice(ACTIONS)
    else:
        return max(ACTIONS, key=lambda a: Q[(s, a)])


def sarsa(episodes, alpha=0.1, eps=0.1):
    env = Cliff()
    Q = {((r, c), a): 0.0                         # pylint: disable=invalid-name
         for r in range(ROWS) for c in range(COLS) for a in ACTIONS}
    returns = []
    for _ in range(episodes):
        s = env.reset()
        a = eps_greedy(Q, s, eps)
        done, total = False, 0
        while not done:
            s2, r, done = env.step(a)
            total += r
            a2 = eps_greedy(Q, s2, eps)          # choose NEXT action now (the second A in SARSA)
            # TODO 2: SARSA target = r + γ × Q(s', a')   (if s2 is terminal: just r)
            target = r + GAMMA * Q[(s2, a2)] if not is_terminal(s2) else r
            Q[(s, a)] += alpha * (target - Q[(s, a)])
            s, a = s2, a2
        returns.append(total)
    return Q, returns


def show(Q):                                     # pylint: disable=invalid-name
    for r in range(ROWS):
        row = ""
        for c in range(COLS):
            s = (r, c)
            if s == Cliff.dock:
                row += " D "
            elif s in Cliff.pits:
                row += " X "
            else:
                row += f" {ARROW[max(ACTIONS, key=lambda a: Q[(s, a)])]} "
        print(row)


def greedy_route(Q):                             # pylint: disable=invalid-name
    env = Cliff()
    s, route = env.reset(), [env.start]
    for _ in range(30):
        s, _, done = env.step(max(ACTIONS, key=lambda a: Q[(s, a)]))
        route.append(s)
        if done:
            break
    return route


random.seed(0)
Q, returns = sarsa(5000)

print("Learning progress (average return per 500 episodes):")
for i in range(0, 5000, 500):
    print(f"  episodes {i:4d}-{i + 499:4d}: {sum(returns[i:i + 500]) / 500:7.2f}")

print("\nLearned policy:")
show(Q)
print("route:", greedy_route(Q))