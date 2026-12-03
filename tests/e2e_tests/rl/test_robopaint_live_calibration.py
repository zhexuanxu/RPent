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

"""Measure orientation and held-out stereo geometry in a private NVIDIA SimPool."""

import hashlib
import json
import os
import re
from itertools import product
from pathlib import Path

import httpx
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import find_objects, label
from scipy.spatial.transform import Rotation

from robots.rl.server import BINARY_EXECUTE_MEDIA_TYPE, unpack_execute_response

CAMERAS = ("overhead", "side")
MAX_RESIDUAL_MM = 5.0
FIT_OFFSETS_CM = tuple(product((-4, 4), (-4, 4), (-3, 3)))
HOLDOUT_OFFSETS_CM = ((-3, -1, 1), (-2, 2, -2), (2, -3, -1), (3, 2, 2))
UNITY_POSITION = re.compile(r"Actual flange position_m=(\[[^\]]+\])")


def _unity_position(native_log, event):
    entry = json.loads(native_log.read_text(encoding="utf-8").splitlines()[-1])
    assert entry["event"] == event
    for key in ("step_context", "reset_context", "observation_context", "step_msg"):
        value = entry.get(key)
        message = "\n".join(value) if isinstance(value, list) else value or ""
        match = UNITY_POSITION.search(message)
        if match:
            right, forward, up = json.loads(match[1])
            return [forward, -right, up]
    raise AssertionError(f"Unity {event} did not report a flange position")


def capture_calibration(
    root, task, client, *, image_size, exercise_paint=False, check_stall=False
):
    root.mkdir(parents=True, exist_ok=False)
    opened = client.post(
        "/sessions/open",
        json={
            "image_size": image_size,
            "native_image_size": image_size is None,
            "task": task,
            "record_artifacts": True,
            "output_dir": str(root.resolve()),
        },
    )
    opened.raise_for_status()
    meta = opened.json()
    sid = meta["session_id"]
    expected_size = (
        (960, 720) if image_size is None else (image_size, 3 * image_size // 4)
    )
    observations = []
    native_dir = root / "native"
    native_log = native_dir / "native-observations.jsonl"

    def tool(name, args, *, wire=False):
        response = client.post(
            f"/sessions/{sid}/execute",
            json={"name": name, "arguments": args},
            headers={"Accept": BINARY_EXECUTE_MEDIA_TYPE},
        )
        response.raise_for_status()
        result, images = unpack_execute_response(response.content)
        assert not result.get("infrastructure_error"), result
        if wire:
            return result, images
        return json.loads(result["text"]), images

    def submit():
        packet, images = tool("submit_painting", {}, wire=True)
        assert packet["done"] and not images, packet
        assert packet["termination_reason"] == "submit_painting"
        canvas = native_dir / "canvas.png"
        digest = hashlib.sha256(canvas.read_bytes()).hexdigest()
        assert packet["canvas_sha256"] == digest
        metadata = json.loads(
            (native_dir / "artwork-metadata.json").read_text(encoding="utf-8")
        )
        assert metadata["physical_sha256"] == digest and metadata["explicit_submission"]
        with Image.open(canvas) as image:
            assert image.size == (1024, 725)
            inked = np.any(
                np.abs(
                    np.asarray(image.convert("RGB"), dtype=np.int16) - (251, 250, 243)
                )
                > 8,
                axis=-1,
            )
        (root / "submission.json").write_text(json.dumps(packet, indent=2))
        return {
            **metadata,
            "canvas_sha256": digest,
            "non_blank_pixel_ratio": float(inked.mean()),
        }

    def record(name, state, event):
        _, images = tool("view_env", {"camera": "all"})
        assert len(images) == len(CAMERAS)
        for cam, image in zip(CAMERAS, images, strict=True):
            path = root / f"{name}-{cam}.png"
            path.write_bytes(image)
            with Image.open(path) as frame:
                assert frame.size == expected_size
        observations.append(
            {
                "label": name,
                **state,
                "unity_flange_xyz_m": _unity_position(native_log, event),
            }
        )
        (root / "calibration.json").write_text(json.dumps(observations, indent=2))
        return observations[-1]

    def move(
        name, xyz, angles, *, duration_s=1.5, recovery_z=None, rise_duration_s=2.5
    ):
        first = {
            "action": "move_to",
            "xyz": np.asarray(xyz).tolist(),
            "duration_s": duration_s,
        }
        if angles is not None:
            first["orientation_rpy"] = angles.tolist()
        actions = [first]
        if recovery_z is not None:
            first["duration_s"] = rise_duration_s
            first["xyz"][2] = recovery_z
            actions.append({"action": "move_to", "xyz": xyz, "duration_s": duration_s})
        result, _ = tool("execute_actions", {"actions": actions})
        row = record(
            name,
            {
                **result["state"],
                "status": result["status"],
                "feedback": result["feedback"],
                "requested_waypoints": actions,
            },
            "step",
        )
        print(name, row["xyz"], row["feedback"]["action_status"], flush=True)
        return row

    def positioned(name, xyz, angles):
        row = move(name, xyz, angles)
        assert row["feedback"]["action_status"] in {"motion_complete", "completed"}, row
        position_residual_mm = np.linalg.norm(np.asarray(row["xyz"]) - xyz) * 10
        assert position_residual_mm < MAX_RESIDUAL_MM, (name, position_residual_mm)
        return float(position_residual_mm)

    def verify_stalled_retreats(angles):
        # Establish sustained physical contact in a fresh Unity session.
        tilt = angles.copy()
        tilt[0] += np.deg2rad(20)
        move("blocked_hover", [46, -6, 17], tilt)
        contact = move("blocked_contact", [46, -6, 3.0], tilt, duration_s=0.22)
        assert contact["feedback"]["action_status"] == "contact_protection"
        retreats = []
        for index in range(1, 7):
            x, y, z = contact["xyz"]
            retreat = move(
                f"blocked_retreat_{index}", [x, y, z + 2], None, duration_s=20.0
            )
            retreats.append(retreat)
            assert (
                retreat["unity_flange_xyz_m"][2] - contact["unity_flange_xyz_m"][2]
                <= 0.001
            ), retreat
            assert retreat["feedback"]["action_status"] == "contact_protection"
            if index < 6:
                assert retreat["status"] == "contact_protection"
                assert "reason" not in retreat["feedback"]
            contact = retreat
        (root / "stalled-retreats.json").write_text(json.dumps(retreats, indent=2))
        blocked = retreats[-1]
        assert blocked["status"] == "partial"
        assert blocked["feedback"]["reason"] == "blocked", blocked
        assert "submit_painting" in blocked["feedback"]["protection"]
        native_before = native_log.read_bytes()
        repeated, _ = tool(
            "execute_actions", {"actions": blocked["requested_waypoints"]}
        )
        assert repeated["status"] == "partial" and repeated["reason"] == "blocked"
        assert native_log.read_bytes() == native_before
        (root / "native-observations.jsonl").write_bytes(native_before)

    try:
        state = json.loads(meta["initial_observation"])["state"]
        home = np.asarray(state["xyz"])
        initial_angles = np.asarray(state["orientation_rpy"])
        record("initial", state, "reset")
        if check_stall:
            verify_stalled_retreats(initial_angles)
            return submit()

        movement_residuals = {}
        for purpose, offsets in (
            ("fit", FIT_OFFSETS_CM),
            ("holdout", HOLDOUT_OFFSETS_CM),
        ):
            for i, offset in enumerate(offsets):
                name = f"{purpose}_{i}"
                movement_residuals[name] = positioned(
                    name, home + offset, initial_angles
                )
        if exercise_paint:
            for i, axis in enumerate("xyz"):
                name = f"plus_{axis}"
                movement_residuals[name] = positioned(
                    name, home + np.eye(3)[i] * 5, initial_angles
                )
            angles = initial_angles.copy()
            angles[0] += np.deg2rad(22)
            positioned("tilt_a", home, angles)
            angles[2] += np.deg2rad(30)
            angles[0] -= np.deg2rad(44)
            positioned("tilt_b", home, angles)
            # Developer-only coordinates are excluded from the model contract.
            for name, xyz in (
                ("bowl_hover", [55, 25, 17]),
                ("bowl_dip", [55, 25, 7.8]),
                ("bowl_lift", [55, 25, 17]),
                ("paper_hover", [46, 0, 17]),
                ("paper_touch", [46, 0, 8]),
                ("stroke", [46, -6, 8]),
            ):
                move(name, xyz, initial_angles)
            protection = move("lower_to_protection", [46, -6, 5.4], initial_angles)
            assert protection["feedback"]["action_status"] == "contact_protection"
            assert "protection" in protection["feedback"]
            # Reproduce the successful vertical retreat in the original live fixture.
            retreat = move("retreat_direct", [46, -6, 16], initial_angles)
            displacement_mm = 1000 * np.subtract(
                retreat["unity_flange_xyz_m"], protection["unity_flange_xyz_m"]
            )
            drift_mm = float(np.linalg.norm(displacement_mm[:2]))
            (root / "retreat.json").write_text(
                json.dumps(
                    {
                        "protection": protection,
                        "attempts": [retreat],
                        "unity_vertical_travel_mm": float(displacement_mm[2]),
                        "unity_horizontal_drift_mm": drift_mm,
                    },
                    indent=2,
                )
            )
            assert retreat["feedback"]["action_status"] in {
                "motion_complete",
                "completed",
            }
            assert displacement_mm[2] > 70, displacement_mm
            assert drift_mm < 2, displacement_mm

            # Let Unity recover from the shallow contact over consecutive native calls.
            move("recovery_hover", [46, -6, 17], initial_angles)
            contact = move("recovery_contact", [46, -6, 5.8], initial_angles)
            assert contact["feedback"]["action_status"] == "contact_protection"
            recovery_contact = contact
            recovery = []
            for index in range(1, 6):
                x, y, z = contact["xyz"]
                retreat = move(
                    f"recovery_retreat_{index}", [x, y, 17], None, recovery_z=z + 2
                )
                recovery.append(retreat)
                if retreat["status"] == "ok":
                    break
                assert retreat["status"] == "contact_protection", retreat
                assert "reason" not in retreat["feedback"]
                contact = retreat
            assert recovery[-1]["status"] == "ok", recovery
            assert (
                recovery[-1]["unity_flange_xyz_m"][2]
                - recovery_contact["unity_flange_xyz_m"][2]
                > 0.07
            )
            (root / "natural-retreats.json").write_text(
                json.dumps(
                    {"contact": recovery_contact, "retreats": recovery}, indent=2
                )
            )

        submitted = submit()
        if exercise_paint:
            assert submitted["non_blank_pixel_ratio"] > 0.0001, (
                "Canvas lacks visible pigment"
            )
        return {
            "width_height": list(expected_size),
            "movement_residual_mm": movement_residuals,
            "archive": submitted,
        }
    finally:
        client.post(f"/sessions/{sid}/close").raise_for_status()


def brush_segments(image, camera):
    with Image.open(image) as frame:
        rgb = np.asarray(frame.convert("RGB"), float)
    height, width = rgb.shape[:2]
    sx, sy = width / 960, height / 720
    r, g, b = rgb.transpose(2, 0, 1)
    mask = (r > 1.15 * g) & (g > 1.13 * b) & (r < 112)
    labels, _ = label(mask)
    pieces = []
    for i, box in enumerate(find_objects(labels), 1):
        if not box:
            continue
        y0, x0 = box[0].start, box[1].start
        y_min = 150 if camera == "side" else 250
        if not (420 * sx < x0 < 670 * sx and y_min * sy < y0 < 515 * sy):
            continue
        y, x = np.where(labels[box] == i)
        if len(x) > 8 * sx * sy:
            pieces.append((len(x), np.array([x.mean() + x0, y.mean() + y0])))
    return [xy for _, xy in sorted(pieces, key=lambda v: -v[0])]


def _calibration_rows(directory):
    return {
        row["label"]: row
        for row in json.loads((directory / "calibration.json").read_text())
    }


def _projection_matrix(points, pixels):
    """Fit a projective camera from independently measured Unity positions."""
    world = np.column_stack((points, np.ones(len(points))))
    zeros = np.zeros_like(world)
    horizontal = np.column_stack((world, zeros, -pixels[:, :1] * world))
    vertical = np.column_stack((zeros, world, -pixels[:, 1:] * world))
    _, _, basis = np.linalg.svd(np.vstack((horizontal, vertical)))
    return basis[-1].reshape(3, 4)


def _triangulate(cameras, pixels):
    """Reconstruct a 3D point from both camera observations."""
    equations = [
        pixel[axis] * camera[2] - camera[axis]
        for camera, pixel in zip(cameras, pixels, strict=True)
        for axis in range(2)
    ]
    _, _, basis = np.linalg.svd(equations)
    return basis[-1, :3] / basis[-1, 3]


def verify_geometry(directory):
    rows = _calibration_rows(directory)
    fit = [name for name in rows if name.startswith("fit_")]
    holdout = [name for name in rows if name.startswith("holdout_")]
    assert len(fit) == len(FIT_OFFSETS_CM)
    assert len(holdout) == len(HOLDOUT_OFFSETS_CM)
    truth = {name: np.array(rows[name]["unity_flange_xyz_m"]) for name in fit + holdout}
    center = np.mean([truth[name] for name in fit], axis=0)
    scale_m = 0.05
    fit_world = (np.array([truth[name] for name in fit]) - center) / scale_m
    matrices = []
    observations = []
    for camera in CAMERAS:
        with Image.open(directory / f"initial-{camera}.png") as image:
            dimensions = np.asarray(image.size)
        pixels = {}
        for name in fit + holdout:
            segments = brush_segments(directory / f"{name}-{camera}.png", camera)
            assert segments, f"No brush cap detected at {name} in {camera}"
            # At fixed wrist rotation the widest dark cap is a rigid visual marker.
            pixels[name] = segments[0] / dimensions
        matrices.append(
            _projection_matrix(fit_world, np.array([pixels[name] for name in fit]))
        )
        observations.append((pixels, dimensions))

    samples = []
    for name in holdout:
        vision = _triangulate(matrices, [pixels[name] for pixels, _ in observations])
        measured = center + scale_m * vision
        true_normalized = np.append((truth[name] - center) / scale_m, 1.0)
        reprojection = {}
        for camera, matrix, (pixels, size) in zip(
            CAMERAS, matrices, observations, strict=True
        ):
            projected = matrix @ true_normalized
            error_pixels = (projected[:2] / projected[2] - pixels[name]) * size
            reprojection[camera] = float(np.linalg.norm(error_pixels))
        samples.append(
            {
                "label": name,
                "unity_flange_xyz_m": truth[name].tolist(),
                "stereo_flange_xyz_m": measured.tolist(),
                "residual_mm": float(1000 * np.linalg.norm(measured - truth[name])),
                "reprojection_residual_px": reprojection,
            }
        )

    return {
        "cameras": list(CAMERAS),
        "ground_truth": "Unity native-observations.jsonl flange pose in RPent axes",
        "fit_count": len(fit),
        "holdout_count": len(samples),
        "max_position_residual_mm": max(sample["residual_mm"] for sample in samples),
        "holdout_samples": samples,
    }


def verify_orientation(directory):
    states = _calibration_rows(directory)
    report = {}
    for cam in CAMERAS:
        pos = {
            name: brush_segments(directory / f"{name}-{cam}.png", cam)
            for name in ("initial", "plus_x", "plus_y", "plus_z", "tilt_a", "tilt_b")
        }
        measured = np.array(
            [
                np.subtract(states["plus_" + i]["xyz"], states["initial"]["xyz"])
                for i in "xyz"
            ]
        )
        pixels = np.array([pos["plus_" + i][0] - pos["initial"][0] for i in "xyz"])
        jac = np.linalg.solve(measured, pixels).T
        for name in ("tilt_a", "tilt_b"):
            origin = pos[name][0]
            # The farthest separate brown segment is the visible bristle.
            tip = max(pos[name][1:], key=lambda p: np.linalg.norm(p - origin))
            observed = tip - origin
            axis = Rotation.from_euler(
                "xyz", states[name]["orientation_rpy"]
            ).as_matrix()[:, 2]
            expected = jac @ axis
            cosine = float(
                expected
                @ observed
                / (np.linalg.norm(expected) * np.linalg.norm(observed))
            )
            report[name + "_" + cam] = {
                "pixel_delta": observed.tolist(),
                "predicted_pixels_per_cm": expected.tolist(),
                "direction_cosine": cosine,
                "measured_yaw_rad": states[name]["orientation_rpy"][2],
            }
    return report


def run_calibration(root, endpoint):
    dataset = Path(os.environ["ROBOPAINT_DATASET_ROOT"])
    relative = Path("stage1/robopaint-live-calibration.png")
    reference = dataset / relative
    reference.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", (1024, 725), (251, 250, 243))
    ImageDraw.Draw(image).line([(256, 361), (768, 361)], fill=(61, 53, 87), width=52)
    if not reference.exists():
        with reference.open("xb") as stream:
            image.save(stream, format="PNG")
    task = {
        "task_name": "robopaint_live_calibration",
        "seed": 107,
        "dataset_version": "live-calibration-v1",
        "reference_image": relative.as_posix(),
        "reference_sha256": hashlib.sha256(reference.read_bytes()).hexdigest(),
    }
    with httpx.Client(base_url=endpoint, timeout=150, trust_env=False) as client:
        try:
            report = {}
            for name, size in (("960x720", None), ("640x480", 640)):
                directory = root / name
                capture = capture_calibration(
                    directory,
                    task,
                    client,
                    image_size=size,
                    exercise_paint=size is None,
                )
                report[name] = {**capture, **verify_geometry(directory)}
            report["orientation"] = verify_orientation(root / "960x720")
            (root / "visual-calibration.json").write_text(json.dumps(report, indent=2))
            for name in ("960x720", "640x480"):
                result = report[name]
                print(
                    name,
                    result["holdout_count"],
                    result["max_position_residual_mm"],
                    "held-out poses / max residual mm",
                    flush=True,
                )
                assert result["max_position_residual_mm"] < MAX_RESIDUAL_MM
            assert all(
                row["direction_cosine"] > 0.85 for row in report["orientation"].values()
            )
            report["contact_blocked"] = capture_calibration(
                root / "stalled-retreat",
                task,
                client,
                image_size=320,
                check_stall=True,
            )
            (root / "visual-calibration.json").write_text(json.dumps(report, indent=2))
        finally:
            client.post("/pool/sleep").raise_for_status()


def test_live_calibration():
    import pytest

    if not os.environ.get("ROBOPAINT_LIVE_TEST"):
        pytest.skip("Requires private NVIDIA SimPool")
    run_calibration(
        Path(os.environ["LIVE_DIR"]),
        os.environ.get("SIM_URL", "http://127.0.0.1:28591"),
    )


if __name__ == "__main__":
    run_calibration(
        Path(os.environ["LIVE_DIR"]),
        os.environ.get("SIM_URL", "http://127.0.0.1:28591"),
    )
