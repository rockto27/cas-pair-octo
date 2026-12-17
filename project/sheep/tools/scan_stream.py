#!/usr/bin/env python3
"""
scan_stream.py - runs ON THE TURTLEBOT. Prints every /scan as one line of JSON, and, while
the sheep node runs, every /sheep/debug message (what the sheep saw and decided).

READ-ONLY: never moves the robot. You normally don't start this yourself:
scan_viewer.py on your laptop starts it over ssh and reads its output.

Line formats:
  SCAN {"a0": angle_min, "da": angle_increment, "r": [ranges, null = invalid],
        "pose": [x, y, heading] from /odom when the scan arrived - only if /odom is there}
  SHEEP {...}      the JSON of /sheep/debug, see report() in sheep/decide.py
"""
import json
import math
import sys

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String

try:                                    # odometry is only for the viewer's world view
    from nav_msgs.msg import Odometry
except ImportError:
    Odometry = None


class ScanStream(Node):
    def __init__(self):
        super().__init__('scan_stream')
        self.create_subscription(LaserScan, '/scan', self.on_scan, qos_profile_sensor_data)
        self.create_subscription(String, '/sheep/debug', self.on_sheep, 10)
        self.pose = None
        if Odometry is not None:
            self.create_subscription(Odometry, '/odom', self.on_odom, qos_profile_sensor_data)

    def on_odom(self, msg):
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        heading = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        self.pose = [round(p.x, 3), round(p.y, 3), round(heading, 4)]

    def on_scan(self, msg):
        ranges = [round(r, 3) if (msg.range_min < r < msg.range_max and not math.isnan(r)) else None
                  for r in msg.ranges]
        data = {'a0': msg.angle_min, 'da': msg.angle_increment, 'r': ranges}
        if self.pose is not None:
            data['pose'] = self.pose
        line = json.dumps(data)
        sys.stdout.write('SCAN ' + line + '\n')
        sys.stdout.flush()

    def on_sheep(self, msg):
        sys.stdout.write('SHEEP ' + msg.data + '\n')
        sys.stdout.flush()


def main():
    rclpy.init()
    node = ScanStream()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, BrokenPipeError):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
