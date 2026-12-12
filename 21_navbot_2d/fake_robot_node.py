"""Fake NavBot = our 2D simulator wrapped as a ROS2 node.
Behaves like the real robot from ROS2's point of view:
  publishes : /scan, /odom, TF odom->base_link, /goal_pose, /world_markers (for RViz)
  listens   : /cmd_vel, /goal_pose (click '2D Goal Pose' in RViz to set a new goal)"""
import math
import numpy as np
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist, PoseStamped, TransformStamped, Point
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan
from visualization_msgs.msg import Marker, MarkerArray
from tf2_ros import TransformBroadcaster
from navbot_env import NavBot2DEnv

N_SCAN = 720            # 0.5 degree steps, like a real 360 lidar


class FakeRobot(Node):
    def __init__(self):
        super().__init__("fake_navbot")
        self.env = NavBot2DEnv(room=10.0, n_random_obs=20)
        self.env.reset(seed=7)
        self.cmd = (0.0, 0.0)
        self.goals = self.crashes = self.timeouts = 0
        self.goal_steps = 0             # steps spent on the current goal
        self.create_subscription(Twist, "/cmd_vel", self.on_cmd, 10)
        self.create_subscription(PoseStamped, "/goal_pose", self.on_goal, 10)
        self.scan_pub = self.create_publisher(LaserScan, "/scan", 10)
        self.odom_pub = self.create_publisher(Odometry, "/odom", 10)
        self.goal_pub = self.create_publisher(PoseStamped, "/goal_pose", 10)
        self.mark_pub = self.create_publisher(MarkerArray, "/world_markers", 10)
        self.tf = TransformBroadcaster(self)
        self.create_timer(0.1, self.tick)           # physics + sensors at 10 Hz
        self.create_timer(1.0, self.publish_world)  # goal + obstacles every 1 s
        self.get_logger().info("fake NavBot running (10 x 10 m room, 20 obstacles)")

    # ---------- inputs ----------
    def on_cmd(self, msg):
        self.cmd = (msg.linear.x, msg.angular.z)

    def on_goal(self, msg):
        g = np.array([msg.pose.position.x, msg.pose.position.y])
        if np.linalg.norm(g - self.env.goal) > 1e-3:
            self.env.goal = g
            self.get_logger().info(f"goal moved to x={g[0]:.2f} y={g[1]:.2f}")

    # ---------- simulation step ----------
    def tick(self):
        e = self.env
        v, w = self.cmd
        v = min(max(v, 0.0), e.v_max)
        w = min(max(w, -e.w_max), e.w_max)
        _, _, _, _, info = e.step([2 * v / e.v_max - 1, w / e.w_max])
        self.goal_steps += 1
        score = f"(goals={self.goals} crashes={self.crashes} timeouts={self.timeouts})"
        if info["collided"]:
            self.crashes += 1
            self.get_logger().error(f"CRASH! {score} -> new room")
            self.new_room()
        elif info["reached"]:
            self.goals += 1
            self.get_logger().info(f"GOAL reached! {score} -> new goal")
            self.goal_steps = 0
            self.new_random_goal()
            self.publish_world()
        elif self.goal_steps > e.max_steps:          # 80 s without reaching the goal
            self.timeouts += 1
            self.get_logger().warn(f"TIMEOUT (robot stuck or wandering) {score} -> new room")
            self.new_room()
        self.publish_sensors()

    def new_room(self):
        self.env.reset()                  # new random room, robot and goal
        self.goal_steps = 0
        self.publish_world()

    def new_random_goal(self):
        e, rng = self.env, self.env.np_random
        while True:
            g = rng.uniform(0.5, e.room - 0.5, 2)
            if e._free(*g, 0.4) and np.hypot(*(g - e.pose[:2])) > 2.0:
                e.goal = g
                return

    # ---------- outputs ----------
    def publish_sensors(self):
        e, now = self.env, self.get_clock().now().to_msg()
        x, y, th = e.pose
        q = (0.0, 0.0, math.sin(th / 2), math.cos(th / 2))

        scan = LaserScan()
        scan.header.stamp, scan.header.frame_id = now, "base_link"
        scan.angle_min = -math.pi
        scan.angle_increment = 2 * math.pi / N_SCAN
        scan.angle_max = scan.angle_min + scan.angle_increment * (N_SCAN - 1)
        scan.range_min, scan.range_max = 0.05, e.max_range
        scan.ranges = [float(e._ray(x, y, th + scan.angle_min + i * scan.angle_increment))
                       for i in range(N_SCAN)]
        self.scan_pub.publish(scan)

        odom = Odometry()
        odom.header.stamp, odom.header.frame_id = now, "odom"
        odom.child_frame_id = "base_link"
        odom.pose.pose.position.x, odom.pose.pose.position.y = float(x), float(y)
        o = odom.pose.pose.orientation
        o.x, o.y, o.z, o.w = q
        odom.twist.twist.linear.x, odom.twist.twist.angular.z = float(e.v), float(e.w)
        self.odom_pub.publish(odom)

        tf = TransformStamped()
        tf.header.stamp, tf.header.frame_id, tf.child_frame_id = now, "odom", "base_link"
        tf.transform.translation.x, tf.transform.translation.y = float(x), float(y)
        r = tf.transform.rotation
        r.x, r.y, r.z, r.w = q
        self.tf.sendTransform(tf)

    def publish_world(self):
        e, now = self.env, self.get_clock().now().to_msg()
        goal = PoseStamped()
        goal.header.stamp, goal.header.frame_id = now, "odom"
        goal.pose.position.x, goal.pose.position.y = float(e.goal[0]), float(e.goal[1])
        goal.pose.orientation.w = 1.0
        self.goal_pub.publish(goal)

        arr = MarkerArray()
        for i, (ox, oy, rad) in enumerate(e.obstacles):
            m = Marker()
            m.header.frame_id, m.header.stamp, m.ns, m.id = "odom", now, "obstacles", i
            m.type, m.action = Marker.CYLINDER, Marker.ADD
            m.pose.position.x, m.pose.position.y, m.pose.position.z = float(ox), float(oy), 0.25
            m.pose.orientation.w = 1.0
            m.scale.x = m.scale.y = 2 * float(rad)
            m.scale.z = 0.5
            m.color.r = m.color.g = m.color.b = 0.5
            m.color.a = 1.0
            arr.markers.append(m)
        g = Marker()
        g.header.frame_id, g.header.stamp, g.ns, g.id = "odom", now, "goal", 0
        g.type, g.action = Marker.SPHERE, Marker.ADD
        g.pose.position.x, g.pose.position.y, g.pose.position.z = float(e.goal[0]), float(e.goal[1]), 0.2
        g.pose.orientation.w = 1.0
        g.scale.x = g.scale.y = g.scale.z = 0.4
        g.color.g, g.color.a = 1.0, 1.0
        arr.markers.append(g)
        walls = Marker()
        walls.header.frame_id, walls.header.stamp, walls.ns, walls.id = "odom", now, "walls", 0
        walls.type, walls.action = Marker.LINE_STRIP, Marker.ADD
        walls.pose.orientation.w = 1.0
        walls.scale.x = 0.05
        walls.color.r = walls.color.a = 1.0
        for px, py in [(0, 0), (e.room, 0), (e.room, e.room), (0, e.room), (0, 0)]:
            walls.points.append(Point(x=float(px), y=float(py), z=0.0))
        arr.markers.append(walls)
        self.mark_pub.publish(arr)


def main():
    from rclpy.executors import ExternalShutdownException
    rclpy.init()
    node = FakeRobot()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
