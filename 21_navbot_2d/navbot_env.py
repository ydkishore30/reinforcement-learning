"""
NavBot 2D simulator - differential drive robot + lidar in a square room.
Action : [v, w] in [-1, 1]  ->  v = 0..0.4 m/s (forward only), w = -1.5..+1.5 rad/s
State  : 16 lidar distances + goal distance + goal angle (cos, sin) + current v, w
"""
import numpy as np
import gymnasium as gym
from gymnasium import spaces


class NavBot2DEnv(gym.Env):

    def __init__(self, room=5.0, obstacles=None, reward_mode="dense",
                 n_rays=16, max_range=3.5, n_random_obs=0):
        self.room = room                    # room size in metres (square)
        self.obstacles = obstacles or []    # list of (x, y, radius) circles
        self.n_random_obs = n_random_obs    # >0: new random obstacles every episode
        self.reward_mode = reward_mode      # "dense" or "sparse"
        self.n_rays = n_rays
        self.max_range = max_range
        self.max_steps = int(80 * room)     # bigger room -> more time allowed

        self.dt = 0.1           # 10 Hz control, like a real ROS2 loop
        self.v_max = 0.4        # m/s
        self.w_max = 1.5        # rad/s
        self.robot_r = 0.15     # robot radius (m)
        self.goal_tol = 0.2     # "reached" if closer than this

        self.action_space = spaces.Box(-1.0, 1.0, (2,), np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, (n_rays + 5,), np.float32)

    def set_level(self, room, n_random_obs):
        """Curriculum: change difficulty during training."""
        self.room = room
        self.n_random_obs = n_random_obs
        self.max_steps = int(80 * room)

    # ---------- helpers ----------
    def _free(self, x, y, margin):
        if not (margin < x < self.room - margin and margin < y < self.room - margin):
            return False
        for ox, oy, r in self.obstacles:
            if np.hypot(x - ox, y - oy) < r + margin:
                return False
        return True

    def _dist(self):
        return float(np.hypot(*(self.goal - self.pose[:2])))

    def _ray(self, x, y, ang):
        dx, dy = np.cos(ang), np.sin(ang)
        best = self.max_range
        # walls
        if dx > 1e-9:
            best = min(best, (self.room - x) / dx)
        elif dx < -1e-9:
            best = min(best, -x / dx)
        if dy > 1e-9:
            best = min(best, (self.room - y) / dy)
        elif dy < -1e-9:
            best = min(best, -y / dy)
        # round obstacles
        for ox, oy, r in self.obstacles:
            fx, fy = x - ox, y - oy
            b = fx * dx + fy * dy
            c = fx * fx + fy * fy - r * r
            disc = b * b - c
            if disc >= 0:
                t = -b - np.sqrt(disc)
                if t > 0:
                    best = min(best, t)
        return best

    def lidar(self):
        x, y, th = self.pose
        angles = th + np.linspace(-np.pi, np.pi, self.n_rays, endpoint=False)
        return np.array([self._ray(x, y, a) for a in angles])

    def _obs(self):
        x, y, th = self.pose
        rel = np.arctan2(self.goal[1] - y, self.goal[0] - x) - th
        return np.concatenate([
            self.lidar() / self.max_range,                  # 0..1
            [self._dist() / 14.0,                           # same scale in every room
             np.cos(rel), np.sin(rel),                      # goal direction
             self.v / self.v_max, self.w / self.w_max],
        ]).astype(np.float32)

    # ---------- gym API ----------
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random
        if self.n_random_obs > 0:
            self.obstacles = []
            for _ in range(self.n_random_obs):
                r = rng.uniform(0.3, 0.6)
                ox, oy = rng.uniform(r, self.room - r, 2)
                self.obstacles.append((ox, oy, r))
        while True:
            x, y = rng.uniform(0.3, self.room - 0.3, 2)
            if self._free(x, y, 0.3):
                break
        while True:
            gx, gy = rng.uniform(0.3, self.room - 0.3, 2)
            if self._free(gx, gy, 0.3) and np.hypot(gx - x, gy - y) > 1.0:
                break
        self.pose = np.array([x, y, rng.uniform(-np.pi, np.pi)])
        self.goal = np.array([gx, gy])
        self.v, self.w, self.steps = 0.0, 0.0, 0
        self.prev_dist = self._dist()
        self.path = [self.pose[:2].copy()]
        return self._obs(), {}

    def step(self, action):
        a = np.clip(action, -1.0, 1.0)
        self.v = (a[0] + 1) / 2 * self.v_max
        w_new = a[1] * self.w_max
        dw = w_new - self.w                 # how sharply steering changed
        self.w = w_new

        x, y, th = self.pose                # differential-drive kinematics
        x += self.v * np.cos(th) * self.dt
        y += self.v * np.sin(th) * self.dt
        th = (th + self.w * self.dt + np.pi) % (2 * np.pi) - np.pi
        self.pose = np.array([x, y, th])
        self.steps += 1
        self.path.append(self.pose[:2].copy())

        dist = self._dist()
        collided = not self._free(x, y, self.robot_r)
        reached = dist < self.goal_tol
        reward = self.compute_reward(dist, collided, reached, dw)
        self.prev_dist = dist

        terminated = collided or reached
        truncated = self.steps >= self.max_steps
        return self._obs(), reward, terminated, truncated, {"reached": reached, "collided": collided}

    # ---------- REWARD ----------
    def compute_reward(self, dist, collided, reached, dw):
        if reached:
            return 100.0
        if collided:
            return -100.0
        if self.reward_mode == "sparse":
            return 0.0

        progress = 10.0 * (self.prev_dist - dist)
        time_penalty = -0.01                 # don't waste time
        smooth_penalty = -0.05 * dw ** 2     # no jerky steering (motor safety)
        return progress + time_penalty + smooth_penalty