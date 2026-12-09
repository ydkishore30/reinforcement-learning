import random

class Corridor:
    """1D corridor: positions 0..6. Start at 3. Dock at 6 (+10). Pit at 0 (-10). Each step -1."""
    def __init__(self, size=7):
        self.size = size
        self.reset()

    def reset(self):
        self.pos = 3
        return self.pos                      # state

    def step(self, action):                  # action: 0 = left, 1 = right
        self.pos += 1 if action == 1 else -1
        if self.pos == self.size - 1:
            return self.pos, 10, True        # (state, reward, done)
        if self.pos == 0:
            return self.pos, -10, True
        return self.pos, -1, False

    
def random_policy(state):
    return random.choice([0, 1])

def always_right_policy(state):
    return 1

env = Corridor()
total_return = 0
docked = 0
for episode in range(500000):
    state = env.reset()
    total, steps, done = 0, 0, False
    while not done:
        action = random_policy(state)      # random policy
        state, reward, done = env.step(action)
        total += reward
        steps += 1
        if reward == 10:
            docked += 1
    total_return += total
    # print(f"Episode {episode+1}: steps={steps}, return={total}")
print(f"Average return per episode: {total_return/(episode+1)}")
print(f"Episodes docked: {docked} out of {episode+1} ({docked/(episode+1)*100:.2f}%)")