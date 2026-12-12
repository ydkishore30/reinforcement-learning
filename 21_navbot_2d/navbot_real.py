"""
"Real-like" NavBot: same simulator, but with the problems a REAL robot has.
  latency     : command reaches the motors N steps late (1 step = 0.1 s)
  lidar_noise : random error added to every lidar reading (metres)
  speed_scale : wheels give only this fraction of commanded speed
                (battery low, floor friction, wrong wheel radius ...)
  turn_bias   : left/right wheels not equal -> robot slowly curves (rad/s)
  dropout     : fraction of lidar rays that return nothing (glass, black objects)
  odom_scale  : wheel encoders over/under-count distance (1.08 = 8% too much)
  odom_drift  : odometry heading slowly drifts (rad/s)
                -> the robot's BELIEVED pose drifts from its TRUE pose, so the
                   goal distance/angle it sees are wrong (lidar stays correct)
randomize=True       -> every episode picks NEW random values = DOMAIN RANDOMIZATION
randomize_odom=True  -> also randomize the odometry errors
"""
import numpy as np
from navbot_env import NavBot2DEnv


class NavBotRealEnv(NavBot2DEnv):

    def __init__(self, latency=0, lidar_noise=0.0, speed_scale=1.0,
                 turn_bias=0.0, dropout=0.0, odom_scale=1.0, odom_drift=0.0,
                 randomize=False, randomize_odom=False, **kwargs):
        super().__init__(**kwargs)
        self.fixed = (latency, lidar_noise, speed_scale, turn_bias, dropout)
        self.fixed_odom = (odom_scale, odom_drift)
        self.randomize = randomize
        self.randomize_odom = randomize_odom
        self.odom = None

    def reset(self, seed=None, options=None):
        self.odom = None                     # no stale odom from last episode
        super().reset(seed=seed)
        rng = self.np_random
        if self.randomize:
            self.latency = int(rng.integers(0, 5))          # 0 .. 0.4 s
            self.lidar_noise = rng.uniform(0.0, 0.05)       # 0 .. 5 cm
            self.speed_scale = rng.uniform(0.6, 1.1)        # 60% .. 110%
            self.turn_bias = rng.uniform(-0.4, 0.4)         # curve left/right
            self.dropout = rng.uniform(0.0, 0.2)            # 0 .. 20% rays lost
        else:
            (self.latency, self.lidar_noise, self.speed_scale,
             self.turn_bias, self.dropout) = self.fixed
        if self.randomize_odom:
            self.odom_scale = rng.uniform(0.92, 1.08)       # +-8% encoder error
            self.odom_drift = rng.uniform(-0.02, 0.02)      # heading drift
        else:
            self.odom_scale, self.odom_drift = self.fixed_odom
        self.odom = self.pose.copy()                         # starts correct
        stop = np.array([-1.0, 0.0])                         # v = 0, w = 0
        self.queue = [stop] * self.latency
        return self._obs(), {}

    def step(self, action):
        # 1) LATENCY: the motors run an OLD command
        self.queue.append(np.array(action, dtype=float))
        delayed = self.queue.pop(0)
        # 2) SPEED ERROR: wheels are weaker/stronger than expected
        v_max, w_max = self.v_max, self.w_max
        self.v_max, self.w_max = v_max * self.speed_scale, w_max * self.speed_scale
        _, reward, term, trunc, info = super().step(delayed)
        self.v_max, self.w_max = v_max, w_max
        # 3) TURN BIAS: unequal wheels slowly rotate the robot
        self.pose[2] += self.turn_bias * self.dt
        # 5) ODOMETRY: integrate the true motion with encoder error + drift
        x, y, th = self.odom
        v = self.v * self.odom_scale
        w = (self.w + self.turn_bias) * self.odom_scale + self.odom_drift
        self.odom = np.array([x + v * np.cos(th) * self.dt,
                              y + v * np.sin(th) * self.dt,
                              th + w * self.dt])
        # observation AFTER turn bias + odometry update (fresh, not stale)
        return self._obs(), reward, term, trunc, info

    def _obs(self):
        # 4) LIDAR NOISE + DROPOUT
        obs = super()._obs()
        n = self.n_rays
        # goal distance/angle come from the BELIEVED (odometry) pose
        if self.odom is not None:
            x, y, th = self.odom
            gx, gy = self.goal
            rel = np.arctan2(gy - y, gx - x) - th
            obs[n] = np.hypot(gx - x, gy - y) / (self.room * 1.414)
            obs[n + 1], obs[n + 2] = np.cos(rel), np.sin(rel)
        noise = getattr(self, "lidar_noise", 0.0)
        if noise > 0:
            err = self.np_random.normal(0.0, noise, n) / self.max_range
            obs[:n] = np.clip(obs[:n] + err, 0.0, 1.0)
        drop = getattr(self, "dropout", 0.0)
        if drop > 0:
            lost = self.np_random.random(n) < drop
            obs[:n][lost] = 1.0                  # "nothing there" (max range)
        return obs