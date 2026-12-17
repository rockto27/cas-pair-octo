"""sheep: stand still - until the dog comes close, then flee away from it through free gaps.

Same safety structure as random_walk: the scan callback only stores, a timer decides, no
recent scan means a zero command, and Ctrl+C sends a stop before shutting down.

Every tick it also publishes what it saw and decided, as JSON text on /sheep/debug, for
tools/scan_viewer.py. Nothing else listens to it; it does not change what the sheep does.
"""
import json
import math
from dataclasses import fields

import rclpy
from geometry_msgs.msg import TwistStamped
from rclpy.clock import Clock, ClockType
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String

from sheep.decide import Params, decide, new_state, report


class Sheep(Node):

    def __init__(self):
        super().__init__('sheep')
        # every field of Params becomes a ROS parameter with the same name and default
        defaults = Params()
        for f in fields(Params):
            self.declare_parameter(f.name, float(getattr(defaults, f.name)))
        self.declare_parameter('scan_timeout', 0.5)   # s without a scan -> zero
        self.declare_parameter('rate_hz', 10.0)
        self.params = Params(**{f.name: self.get_parameter(f.name).value for f in fields(Params)})
        self.scan_timeout = self.get_parameter('scan_timeout').value
        if self.params.flee_speed > 0.22:   # a TurtleBot3 Burger cannot go faster
            self.get_logger().warn(f'flee_speed {self.params.flee_speed} > burger max 0.22 - using 0.22')
            self.params.flee_speed = 0.22

        self.pub = self.create_publisher(TwistStamped, 'cmd_vel', 10)
        self.sub = self.create_subscription(LaserScan, 'scan', self.on_scan, qos_profile_sensor_data)
        self.debug_pub = self.create_publisher(String, '~/debug', 10)   # /sheep/debug, for the viewer

        self.steady = Clock(clock_type=ClockType.STEADY_TIME)
        self.timer = self.create_timer(1.0 / self.get_parameter('rate_hz').value, self.tick,
                                       clock=self.steady)
        self.scan = None
        self.scan_at = None
        self.state = new_state()
        self.mode = None

    def now(self):
        return self.steady.now().nanoseconds * 1e-9

    def on_scan(self, msg):
        self.scan = msg
        self.scan_at = self.now()

    def tick(self):
        if self.scan_at is None or self.now() - self.scan_at > self.scan_timeout:
            if self.scan_at is not None:
                self.get_logger().warn('no recent scan - stopping', throttle_duration_sec=2.0)
            self.state = new_state()
            self.send(0.0, 0.0)
            self.publish_debug(0.0, 0.0, 'no scan')
            return
        s = self.scan
        linear, angular, mode, dog = decide(self.state, self.now(), s.angle_min, s.angle_increment,
                                            s.ranges, s.range_min, s.range_max, self.params)
        if mode != self.mode:
            where = 'no dog' if dog is None else \
                f'dog {math.hypot(*dog):.2f} m at {math.degrees(math.atan2(dog[1], dog[0])):+.0f} deg'
            self.get_logger().info(f'{mode} ({where})')
            self.mode = mode
        self.send(linear, angular)
        self.publish_debug(linear, angular, mode)

    def publish_debug(self, linear, angular, mode):
        data = report(self.state, linear, angular, mode, self.params)
        self.debug_pub.publish(String(data=json.dumps(data)))

    def send(self, linear, angular):
        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'base_link'
        msg.twist.linear.x = float(linear)
        msg.twist.angular.z = float(angular)
        self.pub.publish(msg)


def main(args=None):
    # No ROS signal handler: Ctrl+C arrives as KeyboardInterrupt, the stop goes out, then shutdown.
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    node = Sheep()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.send(0.0, 0.0)
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
