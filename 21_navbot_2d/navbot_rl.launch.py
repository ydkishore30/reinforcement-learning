"""Start everything with ONE command:
    ros2 launch ./navbot_rl.launch.py            (with RViz)
    ros2 launch ./navbot_rl.launch.py rviz:=false
"""
import os
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration

HERE = os.path.dirname(os.path.abspath(__file__))     # this folder


def generate_launch_description():
    use_rviz = LaunchConfiguration("rviz")
    return LaunchDescription([
        DeclareLaunchArgument("rviz", default_value="true"),

        # 1) the robot  (later on the real NavBot: YDLidar driver + micro-ROS agent)
        ExecuteProcess(cmd=["python3", "fake_robot_node.py"], cwd=HERE,
                       output="screen", name="fake_robot"),

        # 2) the RL brain (same file on the real robot)
        ExecuteProcess(cmd=["python3", "rl_policy_node.py"], cwd=HERE,
                       output="screen", name="rl_policy"),

        # 3) RViz with displays already set up
        ExecuteProcess(cmd=["rviz2", "-d", os.path.join(HERE, "navbot.rviz")],
                       output="screen", condition=IfCondition(use_rviz)),
    ])