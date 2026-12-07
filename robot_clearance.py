"""Signed MuJoCo distances between the right arm and the fixed robot body."""

from dataclasses import dataclass
from pathlib import Path
from threading import Lock

import mujoco
import numpy as np


@dataclass(frozen=True)
class Clearance:
    arm_geom: str
    body_geom: str
    distance_m: float
    arm_point_m: tuple[float, float, float]
    body_point_m: tuple[float, float, float]


class ArmClearance:
    """Reuse the compiled robot for calls with different shoulder/elbow/wrist points."""

    arm_geoms = ("upper_arm", "forearm", "hand")
    body_geoms = ("torso", "head")

    def __init__(self, robot_xml: str | Path):
        self._model = mujoco.MjModel.from_xml_path(str(robot_xml))
        self._data = mujoco.MjData(self._model)
        self._lock = Lock()
        mujoco.mj_forward(self._model, self._data)

        self._geom_ids = {}
        for name, geom_type in (
            ("upper_arm", mujoco.mjtGeom.mjGEOM_CAPSULE),
            ("forearm", mujoco.mjtGeom.mjGEOM_CAPSULE),
            ("hand", mujoco.mjtGeom.mjGEOM_SPHERE),
            ("torso", mujoco.mjtGeom.mjGEOM_BOX),
            ("head", mujoco.mjtGeom.mjGEOM_SPHERE),
        ):
            geom_id = self._model.geom(name).id
            if self._model.geom_type[geom_id] != geom_type:
                raise ValueError(f"{name}: expected a MuJoCo {geom_type.name} geom")
            self._geom_ids[name] = geom_id

        shoulder, elbow, wrist = (
            self._data.site(name).xpos.copy() for name in ("shoulder", "elbow", "wrist")
        )
        if not np.allclose(self._data.geom("hand").xpos, wrist, rtol=0, atol=1e-8):
            raise ValueError("The spherical hand must be centered at the wrist site")
        self._capsules = (
            self._capsule_span("upper_arm", shoulder, elbow),
            self._capsule_span("forearm", elbow, wrist),
        )

    def _capsule_span(self, name, start, end):
        geom_id = self._geom_ids[name]
        segment = end - start
        length = np.linalg.norm(segment)
        if length <= 1e-8:
            raise ValueError(f"{name}: the reference segment has zero length")
        axis = segment / length
        center = self._data.geom_xpos[geom_id]
        capsule_axis = self._data.geom_xmat[geom_id].reshape(3, 3)[:, 2]
        offset = center - start
        along = offset @ axis
        if np.linalg.norm(offset - along * axis) > 1e-8 or abs(capsule_axis @ axis) < 1 - 1e-8:
            raise ValueError(f"{name}: the capsule must lie on the line between its sites")
        radius, half_length = self._model.geom_size[geom_id, :2]
        # Fractions preserve the XML shoulder cutout if the input segment length differs.
        return geom_id, radius, (along - half_length) / length, (along + half_length) / length

    def _place_capsule(self, spec, start, segment, length):
        geom_id, radius, first, last = spec
        axis = segment / length
        reference = np.eye(3)[np.argmin(np.abs(axis))]
        x_axis = np.cross(reference, axis)
        x_axis /= np.linalg.norm(x_axis)
        y_axis = np.cross(axis, x_axis)
        self._data.geom_xmat[geom_id] = np.column_stack((x_axis, y_axis, axis)).ravel()
        self._data.geom_xpos[geom_id] = start + (first + last) * segment / 2
        half_length = (last - first) * length / 2
        self._model.geom_size[geom_id, 1] = half_length
        self._model.geom_rbound[geom_id] = radius + half_length

    def query(self, shoulder, elbow, wrist, threshold_m: float) -> list[Clearance]:
        """Return one closest-point pair for each geom pair with distance < threshold.

        Inputs and witness points are 3-vectors in MuJoCo world coordinates, in
        meters. Distances are signed: a negative value indicates penetration.
        """
        points = np.asarray([shoulder, elbow, wrist], dtype=float)
        if points.shape != (3, 3) or not np.isfinite(points).all():
            raise ValueError("Shoulder, elbow and wrist must be finite world-space 3-vectors")
        threshold_m = float(threshold_m)
        if not np.isfinite(threshold_m) or threshold_m < 0:
            raise ValueError("threshold_m must be finite and nonnegative")

        upper, lower = np.diff(points, axis=0)
        upper_length, lower_length = np.linalg.norm([upper, lower], axis=1)
        if min(upper_length, lower_length) <= 1e-8:
            raise ValueError("Shoulder-elbow and elbow-wrist must both have nonzero length")

        results = []
        with self._lock:
            self._place_capsule(self._capsules[0], points[0], upper, upper_length)
            self._place_capsule(self._capsules[1], points[1], lower, lower_length)
            self._data.geom_xpos[self._geom_ids["hand"]] = points[2]

            # Query narrow-phase distances directly, including separated shapes.
            limits = np.empty(6)
            for arm in self.arm_geoms:
                for body in self.body_geoms:
                    gap = mujoco.mj_geomDistance(
                        self._model, self._data, self._geom_ids[arm], self._geom_ids[body],
                        threshold_m, limits,
                    )
                    if gap < threshold_m:
                        points_a, points_b = (tuple(map(float, vector)) for vector in limits.reshape(2, 3))
                        results.append(Clearance(arm, body, float(gap), points_a, points_b))
        return results


def find_clearances(robot_xml: str | Path, shoulder, elbow, wrist, threshold_m: float) -> list[Clearance]:
    """Load robot geometry and query ordered shoulder/elbow/wrist 3-vectors."""
    return ArmClearance(robot_xml).query(shoulder, elbow, wrist, threshold_m)
