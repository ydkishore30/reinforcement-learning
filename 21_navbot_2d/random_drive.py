"""Drive NavBot with random actions and draw the paths (no learning yet)."""
import numpy as np
import matplotlib.pyplot as plt
from navbot_env import NavBot2DEnv

env = NavBot2DEnv(obstacles=[(2.5, 2.5, 0.5), (1.2, 3.8, 0.3)])

fig, ax = plt.subplots(figsize=(6, 6))
for ox, oy, r in env.obstacles:
    ax.add_patch(plt.Circle((ox, oy), r, color="gray"))

for ep in range(3):
    obs, _ = env.reset(seed=ep)
    total = 0.0
    while True:
        obs, r, term, trunc, info = env.step(env.action_space.sample())
        total += r
        if term or trunc:
            break
    result = "GOAL" if info["reached"] else ("CRASH" if info["collided"] else "timeout")
    print(f"episode {ep}: steps={env.steps:3d}  result={result:7s}  total reward={total:8.2f}")
    p = np.array(env.path)
    line, = ax.plot(p[:, 0], p[:, 1], label=f"ep {ep}: {result}")
    ax.plot(*p[0], "o", color=line.get_color())
    ax.plot(*env.goal, "*", markersize=15, color=line.get_color())

print("first lidar reading (m):", np.round(env.lidar()[:4], 2), "...")
ax.set_xlim(0, env.room); ax.set_ylim(0, env.room); ax.set_aspect("equal")
ax.set_title("Random NavBot: o = start, * = goal"); ax.legend()
plt.savefig("random_drive.png"); plt.show()