"""RL policy as a ROS2 node.
  in : /scan (LaserScan), /odom (Odometry), /goal_pose (PoseStamped)
  out: /cmd_vel (Twist)          every 0.1 s (10 Hz)
Brain = navbot_policy.onnx (no PyTorch needed)."""
import math
import numpy as np
import onnxruntime as ort
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist, PoseStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan

# MUST be the same numbers as in navbot_env.py
V_MAX, W_MAX, MAX_RANGE, N_RAYS, DIST_SCALE = 0.4, 1.5, 3.5, 16, 14.0
GOAL_TOL = 0.2          # stop when this close to goal (m)
SAFETY_STOP = 0.25      # emergency stop distance in front (robot radius 0.22 + 3 cm)


def yaw_from_quat(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def build_obs(ranges, angle_min, angle_inc, x, y, yaw, v, w, gx, gy):
    """Make the SAME 21 numbers the robot saw in the simulator."""
    r = np.array(ranges, dtype=float)
    r[~np.isfinite(r)] = MAX_RANGE                  # 'inf' = nothing seen
    r = np.clip(r, 0.0, MAX_RANGE)
    lidar = []
    for a in np.linspace(-math.pi, math.pi, N_RAYS, endpoint=False):
        idx = int(round(((a - angle_min) % (2 * math.pi)) / angle_inc)) % len(r)
        lidar.append(r[idx] / MAX_RANGE)
    rel = math.atan2(gy - y, gx - x) - yaw
    dist = math.hypot(gx - x, gy - y)
    return np.array(lidar + [dist / DIST_SCALE, math.cos(rel), math.sin(rel),
                             v / V_MAX, w / W_MAX], dtype=np.float32), dist


class RLPolicyNode(Node):
    def __init__(self):
        super().__init__("rl_policy")
        self.sess = ort.InferenceSession("navbot_policy.onnx",
                                         providers=["CPUExecutionProvider"])
        self.scan = self.odom = self.goal = None
        self.reached = False
        self.create_subscription(LaserScan, "/scan", self.on_scan, 10)
        self.create_subscription(Odometry, "/odom", self.on_odom, 10)
        self.create_subscription(PoseStamped, "/goal_pose", self.on_goal, 10)
        self.cmd_pub = self.create_publisher(Twist, "/cmd_vel", 10)
        self.create_timer(0.1, self.control)
        self.get_logger().info("RL policy ready - waiting for /scan, /odom, /goal_pose")

    def on_scan(self, msg):
        self.scan = msg

    def on_odom(self, msg):
        self.odom = msg

    def on_goal(self, msg):
        new = (msg.pose.position.x, msg.pose.position.y)
        if new != self.goal:
            self.get_logger().info(f"new goal: x={new[0]:.2f}  y={new[1]:.2f}")
            self.reached = False
        self.goal = new

    def control(self):
        if self.scan is None or self.odom is None or self.goal is None:
            return
        p, t = self.odom.pose.pose, self.odom.twist.twist
        obs, dist = build_obs(self.scan.ranges, self.scan.angle_min,
                              self.scan.angle_increment,
                              p.position.x, p.position.y, yaw_from_quat(p.orientation),
                              t.linear.x, t.angular.z, *self.goal)
        cmd = Twist()
        if dist < GOAL_TOL:                                   # arrived: stop
            if not self.reached:
                self.get_logger().info("GOAL REACHED - stopping")
                self.reached = True
            self.cmd_pub.publish(cmd)
            return

        a = self.sess.run(None, {"obs": obs[None, :]})[0][0]  # the RL brain
        v = (float(a[0]) + 1) / 2 * V_MAX
        w = float(a[1]) * W_MAX

        # SAFETY LAYER (not learned): stop forward motion if too close in front
        r = np.array(self.scan.ranges, dtype=float)
        ang = self.scan.angle_min + self.scan.angle_increment * np.arange(len(r))
        ang = (ang + math.pi) % (2 * math.pi) - math.pi
        ok = np.isfinite(r)
        front = r[(np.abs(ang) < math.radians(20)) & ok]
        if front.size and front.min() < SAFETY_STOP:
            v = 0.0
            # RECOVERY: if the policy also isn't turning, turn towards the freer side
            # (otherwise robot waits forever = deadlock)
            if abs(w) < 0.3:
                left = r[(ang > 0) & (ang < math.pi / 2) & ok].mean()
                right = r[(ang < 0) & (ang > -math.pi / 2) & ok].mean()
                w = 0.8 if left > right else -0.8

        cmd.linear.x, cmd.angular.z = v, w
        self.cmd_pub.publish(cmd)


def main():
    from rclpy.executors import ExternalShutdownException
    rclpy.init()
    node = RLPolicyNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if rclpy.ok():
            node.cmd_pub.publish(Twist())      # send STOP before exiting
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
