"""Watch a trained NavBot PPO model drive, drawn live with matplotlib.

Usage:  python watch_trained.py                 # newest .zip in this folder
        python watch_trained.py ppo_navbot_dense.zip
"""
import glob
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle
from stable_baselines3 import PPO

from navbot_env import NavBot2DEnv

EPISODES = 5
OBSTACLES = [(2.5, 2.5, 0.5), (1.2, 3.8, 0.3)]   # same as train_compare.py


def make_env(model_path):
    """Build the same room the model was trained/tested in."""
    name = os.path.basename(model_path)
    if 'curriculum' in name or 'direct' in name:
        return NavBot2DEnv(room=10.0, n_random_obs=20)    # HARD room
    return NavBot2DEnv(obstacles=OBSTACLES)              # sparse / dense


def draw(ax, env, title):
    """Draw room, obstacles, goal, path and robot (env has no render())."""
    ax.clear()
    ax.set_xlim(0, env.room)
    ax.set_ylim(0, env.room)
    ax.set_aspect('equal')
    ax.set_title(title)
    for ox, oy, r in env.obstacles:
        ax.add_patch(Circle((ox, oy), r, color='gray'))
    ax.add_patch(Circle(env.goal, env.goal_tol, color='green', alpha=0.5))
    path = np.array(env.path)
    ax.plot(path[:, 0], path[:, 1], 'b-', lw=1)
    x, y, th = env.pose
    ax.add_patch(Circle((x, y), env.robot_r, color='blue'))
    ax.plot([x, x + 0.3 * np.cos(th)], [y, y + 0.3 * np.sin(th)], 'r-', lw=2)


def main():
    """Load the model and play a few episodes on screen."""
    path = (sys.argv[1] if len(sys.argv) > 1
            else max(glob.glob('*.zip'), key=os.path.getmtime))
    print('model:', path)
    model = PPO.load(path, device='cpu')
    env = make_env(path)

    plt.ion()
    _, ax = plt.subplots(figsize=(6, 6))
    wins = 0
    for ep in range(EPISODES):
        obs, _ = env.reset()
        done = False
        info = {}
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, term, trunc, info = env.step(action)
            done = term or trunc
            if env.steps % 3 == 0 or done:          # draw every 3rd step
                draw(ax, env, f'{path}  episode {ep + 1}')
                plt.pause(0.001)
        result = ('goal' if info['reached']
                  else 'crash' if info['collided'] else 'timeout')
        wins += int(info['reached'])
        print(f'episode {ep + 1}: {result}')
        plt.pause(0.8)
    print(f'{wins}/{EPISODES} goal reached')
    plt.ioff()
    plt.show()


if __name__ == '__main__':
    main()
