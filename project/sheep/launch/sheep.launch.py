"""ros2 launch sheep sheep.launch.py flee_speed:=0.08 flee_distance:=1.0 park_distance:=0.25"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

ARGS = {'flee_speed': '0.15', 'flee_distance': '1.2', 'calm_distance': '1.6',
        'look_ahead': '0.6', 'clearance': '0.06',
        'pen_side': '0.25', 'park_distance': '0.20', 'park_speed': '0.05'}


def generate_launch_description():
    return LaunchDescription([
        *[DeclareLaunchArgument(n, default_value=v) for n, v in ARGS.items()],
        Node(
            package='sheep',
            executable='sheep',
            output='screen',
            parameters=[{n: ParameterValue(LaunchConfiguration(n), value_type=float) for n in ARGS}],
        ),
    ])
