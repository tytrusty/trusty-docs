"""Pose trajectories for the Franka examples: min-jerk waypoints of the tool centre point,
played through `trusty.robots.PoseController`."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

import trusty
from trusty.robots import franka


LEVER = 0.1   # m; the two off-origin frame points sit this far along the hand's x and y


def make_T(R=None, t=None):
    """(4, 4) rigid transform from a (3, 3) rotation and a (3,) translation."""
    T = np.eye(4)
    if R is not None:
        T[:3, :3] = R
    if t is not None:
        T[:3, 3] = t
    return T


def rot_z(angle):
    return Rotation.from_rotvec([0.0, 0.0, angle]).as_matrix()


def pose_error(T, T_goal):
    """(6,) world-frame error (position; rotation vector) taking T to T_goal."""
    return np.r_[T_goal[:3, 3] - T[:3, 3], Rotation.from_matrix(T_goal[:3, :3] @ T[:3, :3].T).as_rotvec()]


def interpolate(T0, T1, s):
    """Straight-line position and geodesic rotation blend from T0 to T1 at fraction s."""
    dR = Rotation.from_matrix(T0[:3, :3].T @ T1[:3, :3])
    return make_T(T0[:3, :3] @ Rotation.from_rotvec(dR.as_rotvec() * s).as_matrix(),
                  (1.0 - s) * T0[:3, 3] + s * T1[:3, 3])


def min_jerk(s):
    """Time scaling 0 to 1 with zero velocity and acceleration at both ends."""
    s = min(max(s, 0.0), 1.0)
    return s * s * s * (10.0 + s * (-15.0 + 6.0 * s))


def frame_points(T):
    """(3, 3) points that carry a frame T: its origin and LEVER along its x and y.

    Track them (`trusty.sim.track`) on the body the frame rides on, and `frame_pose` of
    their positions is the frame."""
    return T[:3, 3] + LEVER * np.vstack([np.zeros(3), T[:3, 0], T[:3, 1]])


def frame_pose(points):
    """(4, 4) frame whose `frame_points` are `points` (3, 3)."""
    x, y = points[1] - points[0], points[2] - points[0]
    x /= np.linalg.norm(x)
    y -= (y @ x) * x
    y /= np.linalg.norm(y)
    return make_T(np.c_[x, y, np.cross(x, y)], points[0])


@dataclass
class Waypoint:
    """A min-jerk move of the tool centre point to `pose` (4, 4) and the gripper to `gripper` (m).

    Either left None is held.
    """

    duration: float
    pose: np.ndarray | None = None
    gripper: float | None = None
    name: str = ""


class Trajectory:
    """A queue of waypoints played back one timestep at a time."""

    def __init__(self, pose, gripper):
        self.pose, self.gripper = np.asarray(pose, float), float(gripper)
        self.queue, self.t, self.name = [], 0.0, "done"
        self._from = None

    def add(self, waypoints):
        self.queue.extend(waypoints)
        return self

    def go(self, waypoints):
        """Drop what is left of the current move and play `waypoints` from the commanded pose."""
        self.queue, self._from = [], None
        return self.add(waypoints)

    @property
    def done(self):
        return not self.queue

    def step(self, dt):
        """Advance `dt` (s); returns the commanded (pose (4, 4), gripper width (m))."""
        if self.queue:
            wp = self.queue[0]
            if self._from is None:
                self._from, self.t, self.name = (self.pose, self.gripper), 0.0, wp.name
            self.t += dt
            s = min_jerk(self.t / wp.duration) if wp.duration > 0 else 1.0
            T1 = self._from[0] if wp.pose is None else wp.pose
            g1 = self._from[1] if wp.gripper is None else wp.gripper
            self.pose = interpolate(self._from[0], T1, s)
            self.gripper = (1.0 - s) * self._from[1] + s * g1
            if self.t >= wp.duration - 1e-12:
                self.queue.pop(0)
                self._from = None
        return self.pose.copy(), self.gripper


class Driver:
    """Plays a trajectory through the arm's pose controller: each `step()` commands the arm and the
    gripper, advances the world one timestep and records the solver's work."""

    def __init__(self, world, robot, trajectory, dt, controller=None):
        self.world, self.robot, self.trajectory, self.dt = world, robot, trajectory, dt
        self.controller = (trusty.robots.PoseController(world, robot, franka.ARM_JOINTS,
                                                        franka.TCP_LINK)
                           if controller is None else controller)
        self.width = trajectory.gripper  # m, the gripper's command at the last step
        self.steps, self.wall, self.max_iters, self.unconverged = 0, 0.0, 0, 0

    def step(self):
        T, width = self.trajectory.step(self.dt)
        self.controller.command(T)
        rate = (width - self.width) / self.dt
        self.width = width
        franka.set_gripper_target(self.world, self.robot, width, rate)
        t0 = time.perf_counter()
        self.world.step()
        self.wall += time.perf_counter() - t0
        self.controller.observe()
        report = self.world.last_report()
        self.steps += 1
        self.max_iters = max(self.max_iters, report.iterations)
        self.unconverged += not report.converged
        return T

    def summary(self):
        """One line: steps, mean step time, the most Newton iterations and unconverged steps."""
        return (f"{self.steps} steps, {1e3 * self.wall / max(self.steps, 1):.2f} ms/step, "
                f"newton max {self.max_iters}, unconverged {self.unconverged}")
