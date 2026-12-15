# Copyright 2026 The RPent Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Single and dual ARX5 primitives for the physical Harness V2 evaluator."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from robots.arx5.observation import PoseError, pose_matrix
from robots.rl.envs.real_arx_rpc import CONTACT_DRIFT_RAD, ArxStation
from robots.rl.envs.real_franka_common import resolve_parallel_jaw_orientation
from robots.rl.geometry import rpy_of, surface_geometry
from robots.rl.perception import CameraCapture, RecordedPerception
from rpent.tools import ToolResult
from rpent.utils.logging import get_logger

logger = get_logger("real_arx")


@dataclass(frozen=True)
class _Hover:
    step: int
    token: str
    xyz: np.ndarray
    tool: np.ndarray
    flipped: bool

    def description(self) -> str:
        branch = "flipped" if self.flipped else "requested"
        return (
            f"Z={self.xyz[2] * 100:.2f} cm ({branch} orientation), "
            f"xyz={(self.xyz * 100).round(2).tolist()} cm, "
            f"orientation_rpy={rpy_of(self.tool)} rad"
        )


class RealArxRLPrimitives(RecordedPerception):
    """Use the same station for either active arm or a dual-arm episode."""

    def __init__(
        self,
        *,
        env: ArxStation,
        check_cancelled: Callable[[], None],
        sam3_client: Any = None,
        state: Any = None,
        record_artifacts: bool = False,
        confirm_move_fn: Callable[[str], bool] | None = None,
    ):
        self.cameras = tuple(env.views)
        self.coordinates = env.coordinates
        self._confirm_move_fn = confirm_move_fn
        self._done = False
        self._hover: dict[str, _Hover] = {}
        self._initial_poses: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._grasps: dict[str, tuple[np.ndarray, float]] = {}
        self._init_perception(
            env=env,
            sam3_client=sam3_client,
            state=state,
            check_cancelled=check_cancelled,
            record_artifacts=record_artifacts,
            sim2real={"enabled": False},
        )
        self._save_artifact("coordinates.json", self.coordinates.metadata(), None)

    def _mask_metadata(self, cap: CameraCapture, mask: np.ndarray) -> dict:
        # Use the native mask, before any user-selected height band.
        edges = {
            "left": mask[:, 0],
            "right": mask[:, -1],
            "top": mask[0],
            "bottom": mask[-1],
        }
        touched = [name for name, edge in edges.items() if edge.any()]
        depths = cap.depth_m[mask.astype(bool, copy=False)]
        ratio = float(np.mean(np.isfinite(depths) & (depths > 0)))
        info = {"mask_edges": touched, "depth_valid_ratio": round(ratio, 4)}
        if touched or ratio < 0.5:
            info["geometry_warning"] = "Partial view or sparse depth."
        return info

    def _mask_surface_sample(
        self, samples: np.ndarray, metadata: dict, z_range_m: list[float] | None = None
    ) -> tuple[np.ndarray, np.ndarray | None]:
        points, center = self._surface_sample(samples, z_range_m)
        table_z = self.coordinates.table_height_m
        if (
            z_range_m is not None
            or center is None
            or table_z is None
            or not 0 <= center[2] - table_z < 0.020
            or len(points) < 100
        ):
            return points, center

        # A raised circular lip remains informative even when the camera crops
        # the far side. Keep the visible surface Z, not the lip height.
        top = np.percentile(points[:, 2], 95)
        if not 0.010 <= top - center[2] <= 0.040:
            return points, center
        rim = points[np.abs(points[:, 2] - top) <= 0.003]
        if len(rim) < 50:
            return points, center
        from toolkits.geometry.geometry import FitOptions, fit_circle

        rim = rim[np.linspace(0, len(rim) - 1, min(len(rim), 900), dtype=int)]
        rim[:, 2] = top
        fit = fit_circle(
            rim,
            FitOptions(
                min_circle_coverage_deg=115, min_inlier_ratio=0.75, ransac_iterations=96
            ),
        )
        if not fit.accepted:
            return points, center
        xy = np.array(fit.parameters["center"][:2])
        radius = fit.parameters["radius"]
        distance = np.linalg.norm(points[:, :2] - xy, axis=1)
        # Reject rings without a visible floor, disconnected objects and
        # circles inferred entirely outside the observed surface.
        bed = points[
            (distance <= min(0.020, radius / 3))
            & (np.abs(points[:, 2] - center[2]) < 0.005)
        ]
        if (
            radius < 0.04
            or len(bed) < 40
            or np.percentile(distance, 95) > radius + 0.006
        ):
            return points, center
        metadata["center_method"] = "circular_rim"
        return points, np.r_[xy, center[2]]

    def mark_operator_complete(self, *, success: bool = True) -> None:
        """Only the operator determines whether a physical task succeeded."""
        self._done = True
        self._success = success

    def native_success(self) -> bool:
        return self._success

    @property
    def ended(self) -> bool:
        return self._done or self.env_steps >= self._max_episode_steps

    def terminal_flags(self, state: dict) -> dict[str, bool]:
        return {
            "terminated": self._success,
            "truncated": self.ended and not self._success,
        }

    def _pose(self, side: str, reading: dict) -> tuple[np.ndarray, np.ndarray]:
        return self.env.tcp_pose(side, pose_matrix(reading["state"]))

    def robot_state(self) -> dict:
        """Report grasp poses and normalized measured motor openings."""
        result = {
            "env_steps": self.env_steps,
            "table_height_above_base_m": self.coordinates.table_height_m,
        }
        for side in self.env.active:
            reading = self.env.observe(side)
            xyz, rotation = self._pose(side, reading)
            if not self._steps and self.env_steps == 0:
                self._initial_poses.setdefault(side, (xyz, rotation))
            closed = reading["gripper_closed_rad"]
            opening = (reading["state"]["gripper_position_rad"] - closed) / (
                reading["gripper_open_rad"] - closed
            )
            arm_state = {
                "pose": {
                    "xyz": self.coordinates.points(xyz).round(4).tolist(),
                    "orientation_rpy": rpy_of(rotation),
                },
                "opening": round(float(np.clip(opening, 0, 1)), 3),
            }
            if len(self.env.active) == 1:
                result.update(arm_state)
            else:
                result[side] = arm_state
        return result

    def capture_all(self) -> dict:
        """Share a single RGB-D acquisition across the selected views."""
        return self.env.capture()

    def _side(self, arm: str | None) -> str:
        if len(self.env.active) == 1 and arm is None:
            return self.env.active[0]
        if arm is None or arm not in self.env.active:
            raise ValueError(f"Expected active arm among {self.env.active}")
        return arm

    def _send(
        self,
        side: str,
        reading: dict,
        method: str,
        *,
        flipped: bool = False,
        adjustment: str = "",
        **params: Any,
    ) -> ToolResult:
        if not self.env.allow_motion or self.ended:
            return ToolResult(data={"status": "error", "error": "motion_disabled"})
        note = (
            " (equivalent jaw target 180 degrees from requested orientation)"
            if flipped
            else ""
        )
        if adjustment:
            note += f" ({adjustment})"
        if self._confirm_move_fn and not self._confirm_move_fn(
            f"{side} {method}{note} {params}"
        ):
            self.mark_operator_complete(success=False)
            return ToolResult(data={"status": "error", "error": "operator_cancelled"})
        self._check_cancelled()
        try:
            result = self.env.command(side, reading, method, **params)
        except Exception:
            self._done = True
            raise
        if result["command_sent"]:
            self.env_steps += 1
        if not self.env.allow_motion:
            self._done = True
        data = {"arm": side, "status": "ok" if result["ok"] else "error"}
        if flipped:
            data["reason"] = "parallel_jaw_flip"
        if method == "move_interpolated_pose" and result.get("feedback") is not None:
            wrist = Rotation.from_quat(params["quaternion_xyzw"])
            center = np.asarray(params["xyz"]) + wrist.apply(self.env.offset)
            error = PoseError.measure(
                result["feedback"], center, wrist, self.env.offset
            )
            data["position_error_m"] = error.tcp_m
            data["rotation_error_rad"] = float(np.deg2rad(error.angle_deg))
        if result["status"] == "completed_within_tolerance":
            data["reason"] = (
                "parallel_jaw_flip, completed_within_tolerance"
                if flipped
                else "completed_within_tolerance"
            )
        if result.get("goal_reached") is False and result["ok"]:
            # An IK fallback can complete the midpoint only. Re-plan before gripping.
            return ToolResult(
                data={"arm": side, "status": "partial", "reason": result["status"]}
            )
        if method == "set_gripper" and result["command_sent"]:
            self._grasps.pop(side, None)
            if params["mode"] == "close" and result["status"] == "stationary_contact":
                feedback = result["feedback"]
                grasp, tool = self.env.tcp_pose(side, pose_matrix(feedback))
                if tool[2, 2] <= -np.cos(np.deg2rad(8)):
                    self._grasps[side] = (grasp, feedback["gripper_position_rad"])
        if result["status"] == "stationary_contact":
            return ToolResult(
                data={"arm": side, "status": "partial", "reason": "blocked"}
            )
        if adjustment:
            data["reason"] = ", ".join(filter(None, [adjustment, data.get("reason")]))
        if not result["ok"]:
            data["error"] = result["status"]
        return ToolResult(data=data)

    @classmethod
    def _support_height(
        cls, world: np.ndarray, xy: np.ndarray, reference: CameraCapture | None = None
    ) -> float | None:
        # Sample the local bed, excluding the gripper and its payload overhead.
        nearby = world[
            (world[..., 0] - xy[0]) ** 2 + (world[..., 1] - xy[1]) ** 2 <= 0.020**2
        ]
        bed = nearby[(nearby[:, 2] >= -0.010) & (nearby[:, 2] <= 0.035)]
        if len(bed) < 40 or len(bed) < 0.4 * len(nearby):
            return None
        delta = bed[:, :2] - xy
        coverage = min(-delta.min(axis=0).max(), delta.max(axis=0).min())
        low, mid, high = np.percentile(bed[:, 2], [10, 50, 90])
        if coverage < 0.003 or high - low > 0.008:
            return None
        # A borderline patch needs independent evidence. Never substitute old
        # depth for a missing current surface or use the object as its own bed.
        marginal = (
            len(bed) < 50
            or len(bed) < len(nearby) / 2
            or coverage < 0.005
            or high - low > 0.006
        )
        if marginal:
            if reference is None or (
                reference.world is None and reference.depth_m is None
            ):
                return None
            prior = cls._support_height(reference.materialize_world(), xy)
            if prior is None or abs(prior - mid) > 0.004:
                return None
        return float(mid)

    def _rim_support_height(
        self, world: np.ndarray, xy: np.ndarray, initial: CameraCapture
    ) -> float | None:
        """Check the same visible patch near a cropped circular centre in both frames."""
        with self._perception_lock:
            masks = [
                mask
                for step, camera, mask in self._masks.values()
                if step == 0 and camera == self.cameras[0]
            ]
        for mask in masks:
            if not (mask[[0, -1], :].any() or mask[:, [0, -1]].any()):
                continue
            metadata = {}
            samples = initial.sample_mask(mask)
            _, center = self._mask_surface_sample(samples, metadata)
            if center is None or metadata.get("center_method") != "circular_rim":
                continue
            origin = self.coordinates.world_position(center)
            if np.linalg.norm(origin[:2] - xy) > 0.008:
                continue
            # Stay inside the usual 20 mm footprint. Require a fully supported
            # patch in each frame, even when the target itself is just off screen.
            prior = samples[np.linalg.norm(samples[:, :2] - xy, axis=1) <= 0.020]
            if len(prior) < 40:
                continue
            patch = np.median(prior[:, :2], axis=0)
            old = self._support_height(prior, patch)
            if old is None or abs(old - origin[2]) > 0.004:
                continue
            current = world[
                (world[..., 0] - xy[0]) ** 2 + (world[..., 1] - xy[1]) ** 2 <= 0.020**2
            ]
            height = self._support_height(current, patch)
            if height is not None and abs(height - old) <= 0.004:
                return height
        return None

    def _placement_height(
        self, side: str, reading: dict, target: np.ndarray, rotation: np.ndarray
    ) -> float | None:
        """Bound near-vertical tabletop placement using the measured grasp and two local surfaces."""
        if side not in self._grasps:
            return float(target[2])
        grasp, opening = self._grasps[side]
        current, _ = self._pose(side, reading)
        if (
            target[2] >= current[2]
            or target[2] > grasp[2] + 0.040
            or np.linalg.norm(target[:2] - grasp[:2]) < 0.040
        ):
            return float(target[2])
        measured = reading["state"]["gripper_position_rad"]
        if not (
            abs(measured - opening) <= CONTACT_DRIFT_RAD
            and reading["gripper_closed_rad"] + 0.10
            < measured
            < reading["gripper_open_rad"] - 0.10
            and rotation[2, 2] <= -np.cos(np.deg2rad(8))
            and np.linalg.norm(target[:2] - current[:2]) <= 0.015
            and self._steps
            and self.latest_snapshot.state["env_steps"] == self.env_steps
        ):
            return None
        cap = self.latest_snapshot.cameras.get(self.cameras[0])
        if cap is None or (cap.depth_m is None and cap.world is None):
            return None
        world = cap.materialize_world()
        source = self._support_height(world, grasp[:2])
        initial = (
            self._steps[0].cameras.get(self.cameras[0])
            if len(self._steps) > 1
            else None
        )
        destination = self._support_height(world, target[:2], initial)
        if (
            destination is None
            and initial is not None
            and source is not None
            and (initial.depth_m is not None or initial.world is not None)
        ):
            destination = self._rim_support_height(world, target[:2], initial)
        if source is None or destination is None or not source < grasp[2]:
            logger.warning(
                "ARX5 %s support heights unverified: pickup_m=%s placement_m=%s",
                side,
                source,
                destination,
            )
            return None
        # Preserve the inferred TCP-to-bottom distance and leave 4 mm for release.
        floor = grasp[2] - source + destination + 0.004
        logger.info(
            "ARX5 %s placement check in table frame: grasp_z_m=%.4f source_m=%.4f "
            "destination_m=%.4f requested_z_m=%.4f minimum_z_m=%.4f",
            side,
            grasp[2],
            source,
            destination,
            target[2],
            floor,
        )
        if not (floor < current[2] and floor - target[2] <= 0.030):
            return None
        return max(float(target[2]), float(floor))

    def _matched_top(self, target: np.ndarray) -> float | None:
        # Only use masks from the current fixed view. A stale or clipped detection
        # may describe a different object at the requested XY.
        head = self.cameras[0]
        tops = []
        with self._perception_lock:
            for step, camera, mask in self._masks.values():
                if step != self.latest_step or camera != head:
                    continue
                cap = self.latest_snapshot.cameras[head]
                if "geometry_warning" in self._mask_metadata(cap, mask):
                    continue
                points, center = self._surface_sample(cap.sample_mask(mask))
                surface = surface_geometry(points, center=center)
                if surface is None:
                    continue
                if np.linalg.norm(target[:2] - surface["world_xyz"][:2]) <= 0.01:
                    tops.append(surface["top_z_m"])
        # Repeated segment calls can describe the same object.
        if not tops or max(tops) - min(tops) > 0.005:
            return None
        return max(tops)

    def _orientation_options(
        self,
        side: str,
        reading: dict,
        current: np.ndarray,
        requested: np.ndarray,
        *,
        translating: bool,
        open_jaws: bool,
    ) -> tuple[tuple[np.ndarray, str], ...]:
        """Rank jaw-equivalent targets in the same frame for every explicit move."""
        literal = ((requested, "requested"),)
        if not self.env.parallel_jaw_symmetry:
            return literal
        # Pure in-hand rotation is an intentional change of object orientation.
        # A partially closed gripper alone does not establish a grasp.
        if not open_jaws and not (translating and self.env.has_contact(side, reading)):
            return literal
        preferred = resolve_parallel_jaw_orientation(current, requested)
        flipped = not np.allclose(preferred, requested)
        options = ((preferred, "flipped" if flipped else "requested"),)
        if open_jaws:
            alternative = preferred @ np.diag([-1.0, -1.0, 1.0])
            options += ((alternative, "requested" if flipped else "flipped"),)
        return options

    def _return_orientation(
        self, side: str, current: np.ndarray, target: np.ndarray
    ) -> tuple[np.ndarray, bool] | None:
        """Use the measured start orientation on a high approach back to this arm's start."""
        initial = self._initial_poses.get(side)
        if initial is None or min(current[2], target[2], initial[0][2]) < 0.10:
            return None
        origin, tool = initial
        distance = np.linalg.norm(target - origin)
        # Only use the outer neighborhood as an alternative for an unreachable
        # translation. Do not rotate on small adjustments or while leaving home.
        if distance > 0.080 or np.linalg.norm(current - origin) < distance + 0.020:
            return None
        return tool, distance <= 0.040

    def _preview_lower_hover(
        self,
        side: str,
        reading: dict,
        target: np.ndarray,
        tools: tuple[tuple[np.ndarray, str], ...],
    ) -> str:
        xyz = self.coordinates.points(target)
        top = self._matched_top(xyz)
        if top is None or top <= self.coordinates.table_height_m:
            return ""
        for clearance in (0.07, 0.06, 0.05):
            z = round(top + clearance, 4)
            if z >= xyz[2]:
                continue
            candidate = self.coordinates.world_position(np.array([*xyz[:2], z]))
            if candidate[2] <= 0:
                continue
            for tool, branch in tools:
                flipped = branch == "flipped"
                self._check_cancelled()
                params = self.env.wrist_pose(side, candidate, tool)
                plan = self.env.preview_pose(side, reading, **params)
                status = plan["status"]
                logger.info(
                    "ARX5 %s IK preview only, requested_m=%s candidate_z_m=%.4f "
                    "top_z_m=%.4f flipped=%s status=%s",
                    side,
                    xyz.tolist(),
                    z,
                    top,
                    flipped,
                    status,
                )
                if status in ("prepared", "completed"):
                    hover = _Hover(
                        self.latest_step,
                        reading["control"]["token"],
                        np.array([*xyz[:2], z]),
                        tool,
                        flipped,
                    )
                    self._hover[side] = hover
                    return (
                        f" IK preview passed at the same XY, {hover.description()}."
                        " Clearance unverified."
                    )
                if status != "ik_rejected":
                    return ""
        return ""

    def move_to(
        self,
        xyz: list[float] | None = None,
        orientation_rpy: list[float] | None = None,
        arm: str | None = None,
    ) -> ToolResult:
        """Transform an absolute general-frame TCP target into the selected J6 frame."""
        if not self.env.allow_motion or self.ended:
            return ToolResult(data={"status": "error", "error": "motion_disabled"})
        side = self._side(arm)
        reading = self.env.observe(side)
        current, current_rotation = self._pose(side, reading)
        target = (
            current if xyz is None else self.coordinates.world_position(np.asarray(xyz))
        )
        rotation = current_rotation
        if orientation_rpy is not None:
            rotation = Rotation.from_euler("xyz", orientation_rpy).as_matrix()
        if not np.isfinite(target).all() or target[2] < 0:
            return ToolResult(
                data={"status": "error", "error": "invalid_or_below_table"}
            )

        z = self._placement_height(side, reading, target, rotation)
        if z is None:
            logger.warning("ARX5 %s placement depth unverified at %s", side, target)
            return ToolResult(
                data={
                    "arm": side,
                    "status": "error",
                    "error": "placement_depth_unverified",
                    "reason": "No motion sent. Check the grasp and both support surfaces. Changing wrist yaw cannot verify depth.",
                }
            )
        adjustment = ""
        if z > target[2]:
            requested = self.coordinates.points(target)[2]
            target = np.array([*target[:2], z])
            applied = self.coordinates.points(target)[2]
            adjustment = f"placement_z_adjusted from {100 * requested:.2f} to {100 * applied:.2f} cm"

        open_jaws = (
            abs(reading["state"]["gripper_position_rad"] - reading["gripper_open_rad"])
            <= 0.10
            and side not in self._grasps
        )
        # An IK rejection leaves both observation and command token unchanged.
        restored = False
        hover = self._hover.pop(side, None)
        if (
            hover is not None
            and hover.step == self.latest_step
            and hover.token == reading["control"]["token"]
            and open_jaws
            and xyz is not None
            and orientation_rpy is None
            and np.linalg.norm(hover.xyz[:2] - xyz[:2]) <= 0.008
        ):
            if abs(hover.xyz[2] - xyz[2]) <= 0.008:
                # Retry the selected hover as a complete pose. Always preview the
                # new path and retain the requested coordinates and confirmation.
                rotation = hover.tool
                restored = True
                adjustment = (
                    f"hover_orientation_restored orientation_rpy={rpy_of(rotation)} rad"
                )
                logger.info("ARX5 %s %s at xyz_m=%s", side, adjustment, xyz)
            elif rotation[2, 2] > -np.cos(np.deg2rad(5)):
                self._hover[side] = hover
                return ToolResult(
                    data={
                        "arm": side,
                        "status": "error",
                        "error": "approach_orientation_missing",
                        "reason": "No motion sent. Current approach is tilted. Previewed pose: "
                        + hover.description()
                        + ". Clearance unverified.",
                    }
                )

        tools = ((rotation, "requested"),)
        if orientation_rpy is not None:
            tools = self._orientation_options(
                side,
                reading,
                current_rotation,
                rotation,
                translating=xyz is not None
                and np.linalg.norm(target - current) > 0.005,
                open_jaws=open_jaws,
            )
        elif not restored and open_jaws and xyz is not None:
            reference = self._return_orientation(side, current, target)
            if reference is not None:
                return_tool, direct = reference
                if direct:
                    tools = ((return_tool, "start"),)
                elif not np.allclose(rotation, return_tool):
                    tools += ((return_tool, "start"),)
        failures = []
        for tool, branch in tools:
            self._check_cancelled()
            params = self.env.wrist_pose(side, target, tool)
            plan = self.env.preview_pose(side, reading, **params)
            status = plan["status"]
            if status in ("prepared", "completed"):
                if branch == "start":
                    adjustment = (
                        f"start_orientation_restored orientation_rpy={rpy_of(tool)} rad"
                    )
                    logger.info("ARX5 %s %s at xyz_m=%s", side, adjustment, xyz)
                # Omitting tool_offset disables the service's implicit midpoint
                # retry if a fresh IK check fails after operator confirmation.
                return self._send(
                    side,
                    reading,
                    "move_interpolated_pose",
                    flipped=branch == "flipped",
                    adjustment=adjustment,
                    **params,
                )
            failures.append(
                f"{branch} {status} at segment {plan.get('failed_segment', 'n/a')}"
            )
            if status != "ik_rejected":
                break
        suggestion = ""
        if restored and hover is not None:
            # A denied retry must not let a subsequent identical request revert
            # to the arm's tilted starting orientation.
            self._hover[side] = hover
            suggestion = " Restored approach failed the new preview."
        if (
            status == "ik_rejected"
            and open_jaws
            and xyz is not None
            and orientation_rpy is not None
            and rotation[2, 2] <= -np.cos(np.deg2rad(5))
        ):
            suggestion = self._preview_lower_hover(side, reading, target, tools)
        return ToolResult(
            data={
                "arm": side,
                "status": "error",
                "error": status,
                "reason": ", ".join(failures)
                + ". No motion sent."
                + suggestion
                + " Replan the pose.",
            }
        )

    def set_gripper(self, opening: float, arm: str | None = None) -> ToolResult:
        """Select one of the two calibrated gripper endpoints."""
        side = self._side(arm)
        self._hover.pop(side, None)
        return self._send(
            side,
            self.env.observe(side),
            "set_gripper",
            mode="open" if opening >= 0.5 else "close",
        )
