#!/usr/bin/env python3
"""
scan_stream.py - runs ON THE TURTLEBOT. Prints every /scan as one line of JSON.

READ-ONLY: never moves the robot. You normally don't start this yourself:
scan_viewer.py on your laptop starts it over ssh and reads its output.

Line format:  SCAN {"a0": angle_min, "da": angle_increment, "r": [ranges, null = invalid]}
"""
import json
import math
import sys

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan


class ScanStream(Node):
    def __init__(self):
        super().__init__('scan_stream')
        self.create_subscription(LaserScan, '/scan', self.on_scan, qos_profile_sensor_data)

    def on_scan(self, msg):
        ranges = [round(r, 3) if (msg.range_min < r < msg.range_max and not math.isnan(r)) else None
                  for r in msg.ranges]
        line = json.dumps({'a0': msg.angle_min, 'da': msg.angle_increment, 'r': ranges})
        sys.stdout.write('SCAN ' + line + '\n')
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
