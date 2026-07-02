"""BlockedStacking environment planning components."""

from __future__ import annotations

import abc
from typing import Dict, List, Optional, Sequence, cast

import gymnasium as gym
from relational_structs.pddl import GroundAtom
import torch
from relational_structs import (
    Object,
    PDDLDomain,
    Predicate,
    Type,
    Variable,
)
from torch import Tensor

from skill_refactor.benchmarks.base import (
    BaseRLTAMPSystem,
    GraphData,
    TensorPlanningComponents,
)

from skill_refactor.benchmarks.obstruction_2d.obstruction_2d_env import Obstruction2DEnv, Obstruction2DEnvConfig, RobotType, TargetBlockType, TargetSurfaceType
from skill_refactor.benchmarks.wrappers import (
    MultiEnvWrapper,
    NormalizeActionMultiEnvWrapper,
)
from skill_refactor.settings import CFG
from skill_refactor.utils.structs import (
    GroundOperator,
    LiftedOperator,
    LiftedOperatorSkill,
    ObjectContainer,
    Perceiver,
    PredicateContainer,
    TypeContainer,
)
from skill_refactor.utils.task_planning import (
    get_object_combinations,
)
from kinder.envs.kinematic2d.object_types import (
    Kinematic2DRobotEnvTypeFeatures,
)


def xy_cos_sin_to_matrix(xy_cos_sin: Tensor) -> Tensor:
    """Convert (x, y, cos(theta), sin(theta)) to 3x3 transformation matrix."""
    B = xy_cos_sin.shape[0]
    assert xy_cos_sin.shape[1] == 4
    x = xy_cos_sin[:, 0]
    y = xy_cos_sin[:, 1]
    cos_theta = xy_cos_sin[:, 2]
    sin_theta = xy_cos_sin[:, 3]
    zeros = torch.zeros(B, device=xy_cos_sin.device, dtype=xy_cos_sin.dtype)
    ones = torch.ones(B, device=xy_cos_sin.device, dtype=xy_cos_sin.dtype)
    matrix = torch.stack(
        [
            torch.stack([cos_theta, -sin_theta, x], dim=1),
            torch.stack([sin_theta, cos_theta, y], dim=1),
            torch.stack([zeros, zeros, ones], dim=1),
        ],
        dim=1,
    )  # (B, 3, 3)
    return matrix


def matrix_to_xy_cos_sin(matrix: Tensor) -> Tensor:
    """Convert 3x3 transformation matrix to (x, y, cos(theta), sin(theta))."""
    assert matrix.shape[1] == 3 and matrix.shape[2] == 3
    x = matrix[:, 0, 2]
    y = matrix[:, 1, 2]
    cos_theta = matrix[:, 0, 0]
    sin_theta = matrix[:, 1, 0]
    return torch.stack([x, y, cos_theta, sin_theta], dim=1)  # (B, 4)


class Obstruction2DTypes(TypeContainer):
    """Container for Obstruction2D types."""

    def __init__(self) -> None:
        """Initialize types."""
        self.robot = RobotType
        self.target_block = TargetBlockType
        self.target_surface = TargetSurfaceType


    def as_set(self) -> set[Type]:
        """Convert to set of types."""
        return {
            self.robot,
            self.target_block,
            self.target_surface,
        }

    def as_dict(self) -> dict[str, Type]:
        """Convert to dictionary of types."""
        return {
            "robot": self.robot,
            "target_block": self.target_block,
            "target_surface": self.target_surface,
        }


class Obstruction2DPredicates(PredicateContainer):
    """Container for Obstruction2d predicates."""

    def __init__(self, types: Obstruction2DTypes) -> None:
        """Initialize predicates."""
        readygrip = Predicate("ReadyGrip", [types.robot, types.target_block])
        readyplace = Predicate("ReadyPlace", [types.robot, types.target_block, types.target_surface])
        gripping = Predicate("Gripping", [types.robot, types.target_block])
        on = Predicate("On", [types.target_block, types.target_surface])

        self.predicates = {
            "ReadyGrip": readygrip,
            "ReadyPlace": readyplace,
            "Gripping": gripping,
            "On": on,
        }


class Obstruction2DObjects(ObjectContainer):
    """Container for Obstruction2D objects."""

    def __init__(self, types: Obstruction2DTypes) -> None:
        """Initialize objects."""
        self.robot = Object("robot", types.robot)
        self.target_block = Object("target_block", types.target_block)
        self.target_surface = Object("target_surface", types.target_surface)

    def as_set(self) -> set[Object]:
        """Convert to set of objects."""
        return {
            self.robot,
            self.target_block,
            self.target_surface,
        }

    def as_dict(self) -> dict[str, Object]:
        """Convert to dictionary of objects."""
        robot_name = self.robot.name
        target_block_name = self.target_block.name
        target_surface_name = self.target_surface.name
        return {
            robot_name: self.robot,
            target_block_name: self.target_block,
            target_surface_name: self.target_surface,
        }

    @property
    def object_to_node(self) -> Dict[Object, int]:
        """Get mapping from objects to their node indices."""
        return {
            self.robot: 0,
            self.target_block: 1,
            self.target_surface: 2,
        }

# Order of object features in the obs tensor:
# robot, target_surface, target_block

def extract_robot_pose(obs: Tensor) -> Tensor:
    """Extract robot position from observation."""
    return obs[:, 0 : 3].clone()  # shape (B, 3)

def extract_target_surface_pose(obs: Tensor) -> Tensor:
    """Extract target_surface position from observation."""
    total_robot_features = len(Kinematic2DRobotEnvTypeFeatures[RobotType])
    start_index = total_robot_features
    return obs[:, start_index : start_index + 3].clone() # shape (B, 3)

def extract_target_surface_shape(obs: Tensor) -> Tensor:
    """Extract target_surface shape from observation."""
    total_robot_features = len(Kinematic2DRobotEnvTypeFeatures[RobotType])
    start_index = total_robot_features + 8
    return obs[:, start_index : start_index + 2].clone() # shape (B, 2)

def extract_target_block_pose(obs: Tensor) -> Tensor:
    """Extract target_block position from observation."""
    total_robot_features = len(Kinematic2DRobotEnvTypeFeatures[RobotType])
    total_target_surface_features = len(Kinematic2DRobotEnvTypeFeatures[TargetSurfaceType])
    start_index = total_robot_features + total_target_surface_features
    return obs[:, start_index : start_index + 3].clone() # shape (B, 3)

def extract_target_block_shape(obs: Tensor) -> Tensor:
    """Extract target_block shape from observation."""
    total_robot_features = len(Kinematic2DRobotEnvTypeFeatures[RobotType])
    total_target_surface_features = len(Kinematic2DRobotEnvTypeFeatures[TargetSurfaceType])
    start_index = total_robot_features + total_target_surface_features + 8
    return obs[:, start_index : start_index + 2].clone() # shape (B, 2)


def extract_robot_joints(obs: Tensor) -> Tensor:
    """Extract robot joint positions from observation."""
    return torch.cat([obs[:, [4, 6]]], dim=1)  # shape (B, 2) arm_joint + vacuum


def extract_object_pose(obs: Tensor, obj: Object) -> Tensor:
    """Extract object position from observation."""
    if obj.name == "robot":
        return extract_robot_pose(obs)
    if obj.name == "target_block":
        return extract_target_block_pose(obs)
    if obj.name == "target_surface":
        return extract_target_surface_pose(obs)
    raise ValueError(f"Unknown object: {obj.name}")


def extract_object_shape(obs: Tensor, obj: Object) -> Tensor:
    """Extract shape features for the given object from observation tensor."""
    if obj.name == "target_block":
        return extract_target_block_shape(obs)
    if obj.name == "target_surface":
        return extract_target_surface_shape(obs)
    if obj.name == "robot":
        return torch.zeros((obs.shape[0], 2), dtype=obs.dtype, device=obs.device)
    raise ValueError(f"Unknown object: {obj.name}")

def extract_holding_tensor(obs: Tensor) -> Tensor:
    return obs[:, 30].to(torch.bool) # bool tensor (NUM_ENVS,)


class BaseObstruction2DSkill(LiftedOperatorSkill):
    """Base class for Obstruction2D environment skills.

    Waypoints throughout this file are `[x, y, theta, arm, vacuum]`. `arm`
    (`arm_joint`) is the distance from the center of the robot's circular
    base to the center of the gripper, so `Obstruction2DEnvConfig.
    robot_base_radius` is the minimum valid value: setting the `arm` target
    to `robot_base_radius` keeps the arm fully retracted (see
    `arm_joint`'s definition in `obstruction_2d_env.py`).
    """

    def __init__(
        self, 
        env: Obstruction2DEnv, 
        operators: set[LiftedOperator],
    ) -> None:
        """Initialize skill."""
        super().__init__()
        self._all_operators = operators
        self._lifted_operator = self.get_lifted_operator()
        action_space = cast(gym.spaces.Box, env.action_space)
        self.action_dim = action_space.shape[0] if action_space.shape is not None else 0
        self._max_dx = action_space.high[0] * 0.8
        self._max_dy = action_space.high[1] * 0.8
        self._max_dtheta = action_space.high[2] * 0.8
        self._max_darm = action_space.high[3] * 0.8
        self._max_vac = action_space.high[4]
        self.device = CFG.device  # env has no device in this domain
        self._current_plan: List[Tensor] | None = []
        # NOTE: self.arm_action_low and self.arm_action_high are different
        # from self._max_d*, they are the real min/max of the action space
        # in the environment, used for normalization.
        self.normalize_action = CFG.normalize_action
        self.arm_action_low = torch.tensor(
            [
                action_space.low[0],
                action_space.low[1],
                action_space.low[2],
                action_space.low[3],
                action_space.low[4],
            ],
            dtype=torch.float32,
            device=self.device,
        )
        self.arm_action_high = torch.tensor(
            [
                action_space.high[0],
                action_space.high[1],
                action_space.high[2],
                action_space.high[3],
                action_space.high[4],
            ],
            dtype=torch.float32,
            device=self.device,
        )

    def reset(self, ground_operator: GroundOperator) -> None:
        """Reset skill with ground operator."""
        self._current_plan = []
        return super().reset(ground_operator)

    def _obs_to_kinematic_state(self, obs: Tensor) -> dict[str, Tensor]:
        """Convert observation to kinematic state."""
        return {
            "robot_pose": extract_robot_pose(obs),
            "robot_joints": extract_robot_joints(obs),
            "target_block_pose": extract_target_block_pose(obs),
            "target_block_shape": extract_target_block_shape(obs),
            "target_surface_pose": extract_target_surface_pose(obs),
            "target_surface_shape": extract_target_surface_shape(obs),
            

        }

    @abc.abstractmethod
    def _get_kinematic_plan_given_objects(
        self, objects: Sequence[Object], kinematic_state: dict
    ) -> List[Tensor]:
        """Get kinematic plan given objects and observation."""
        raise NotImplementedError

    def get_action_given_objects(
        self, objects: Sequence[Object], obs: Tensor
    ) -> Tensor:
        """Get action given objects and observation."""
        if not self._current_plan:
            kinematic_state = self._obs_to_kinematic_state(obs)
            # get kinematic plan (qpos) given objects and observation
            self._current_plan = self._get_kinematic_plan_given_objects(
                objects, kinematic_state
            )
        delta_action = torch.zeros(
            obs.shape[0], self.action_dim, dtype=obs.dtype, device=obs.device
        )
        curr_robot_base_pos = extract_robot_pose(obs)[:, 0:3]
        curr_robot_joints = extract_robot_joints(obs)
        curr_robot_state = torch.cat([curr_robot_base_pos, curr_robot_joints], dim=1)
        # NOTE: We assume the next action will always take the robot to the next
        # waypoint in the plan, unless it is forced to stop earlier due to reaching
        # desired effects. If the plan is exhausted, we will output frozon action.
        next_tgt_state = self._current_plan.pop(0)
        delta_action = next_tgt_state - curr_robot_state

        # Unlike x/y/theta/arm, the environment applies vacuum as an
        # absolute overwrite rather than an additive delta (see
        # `ObjectCentricObstruction2DEnv.step`: `state.set(robot, "vacuum",
        # vac)`). So when a waypoint's vacuum target matches the current
        # vacuum (delta == 0, i.e. "no change requested"), sending a raw
        # delta of 0 would be interpreted by the environment as "turn the
        # vacuum off" rather than "leave it as is". Keep the actual current
        # vacuum value in that case instead.
        vacuum_unchanged = delta_action[:, -1] == 0
        delta_action[vacuum_unchanged, -1] = curr_robot_state[vacuum_unchanged, -1]

        # Clip delta action to be within max ranges
        # Create min/max bounds tensor: [dx, dy, dtheta, darm, dvacuum]
        max_deltas = torch.tensor(
            [
                self._max_dx,
                self._max_dy,
                self._max_dtheta,
                self._max_darm,
                self._max_vac,
            ],
            device=delta_action.device,
            dtype=delta_action.dtype,
        )
        min_deltas = -max_deltas

        # Clip each dimension: (B, 5)
        clipped_delta_action = torch.clamp(delta_action, min_deltas, max_deltas)

        # Normalize if needed
        if self.normalize_action:
            # Normalize the delta_qpos to be within [low, high]
            # self.arm_action_low is -0.2, self.arm_action_high is 0.2
            # NOT the actual delta min/max
            low = self.arm_action_low.unsqueeze(0).repeat(
                clipped_delta_action.shape[0], 1
            )
            high = self.arm_action_high.unsqueeze(0).repeat(
                clipped_delta_action.shape[0], 1
            )
            clipped_delta_action_norm = (clipped_delta_action - 0.5 * (low + high)) / (
                0.5 * (high - low)
            )
            return clipped_delta_action_norm

        return clipped_delta_action

    def get_lifted_operator(self) -> LiftedOperator:
        """Get the operator this skill implements."""
        return next(
            op for op in self._all_operators if op.name == self.get_operator_name()
        )

    def get_operator_name(self) -> str:
        """Get the name of the operator this skill implements."""
        raise NotImplementedError

    def _waypoint_to_traj(self, way_points: List[Tensor]) -> List[Tensor]:
        """Convert sparse waypoints to fine-grained way-points considering max delta."""
        if len(way_points) <= 1:
            return way_points

        # Stack max deltas for vectorized operations: [dx, dy, dtheta, darm, dvacuum]
        max_deltas = torch.tensor(
            [
                self._max_dx,
                self._max_dy,
                self._max_dtheta,
                self._max_darm,
                self._max_vac,
            ],
            device=self.device,
            dtype=way_points[0].dtype,
        )

        fine_waypoints = [way_points[0]]  # Start with first waypoint

        for i in range(len(way_points) - 1):
            start = way_points[i]  # (B, 5)
            end = way_points[i + 1]  # (B, 5)

            # Compute differences between consecutive waypoints
            diff = end - start  # (B, 5)

            # Compute number of steps needed for each dimension and batch
            steps_needed = torch.abs(diff) / max_deltas.unsqueeze(0)  # (B, 5)

            # Take maximum across dimensions for each batch element
            max_steps_per_batch = torch.ceil(torch.max(steps_needed, dim=1)[0])  # (B,)

            # Find the maximum number of steps across all batches
            max_steps = int(torch.max(max_steps_per_batch).item())

            if max_steps == 0:
                continue

            # Generate all intermediate waypoints at once using vectorized operations
            # Create step indices: [1, 2, ..., max_steps]
            step_indices = torch.arange(
                1, max_steps + 1, device=self.device, dtype=start.dtype
            )  # (max_steps,)

            # Compute interpolation factors for all steps and batches
            # step_indices: (max_steps,), max_steps_per_batch: (B,) -> (max_steps, B)
            alpha = torch.minimum(
                step_indices.unsqueeze(1)
                / max_steps_per_batch.unsqueeze(0),  # (max_steps, B)
                torch.ones_like(max_steps_per_batch).unsqueeze(0),  # (1, B)
            )  # (max_steps, B)

            # Expand dimensions for broadcasting: start/end: (B, 5), diff: (B, 5)
            # alpha: (max_steps, B) -> (max_steps, B, 1)
            alpha = alpha.unsqueeze(-1)  # (max_steps, B, 1)
            start_expanded = start.unsqueeze(0)  # (1, B, 5)
            diff_expanded = diff.unsqueeze(0)  # (1, B, 5)

            # Generate all intermediate waypoints: (max_steps, B, 5)
            all_intermediates = start_expanded + alpha * diff_expanded

            # Convert to list of tensors with shape (B, 5)
            for step_idx in range(max_steps):
                fine_waypoints.append(all_intermediates[step_idx])  # (B, 5)

        return fine_waypoints


class ReachToGripSkill(BaseObstruction2DSkill):
    """Skill for Reach an Object for Gripping."""

    def get_operator_name(self) -> str:
        return "ReachToGrip"

    def _get_kinematic_plan_given_objects(
        self,
        objects: Sequence[Object],
        kinematic_state: dict,
    ) -> List[Tensor]:
        """Get kinematic plan for reaching to grip."""
        curr_robot_base_pos = kinematic_state["robot_pose"][:, 0:3]
        curr_robot_joints = kinematic_state["robot_joints"]
        # Waypoints = [x, y, theta, arm, vacuum]
        way_points = [torch.cat([curr_robot_base_pos, curr_robot_joints], dim=1)]
        target_obj_pose = None
        target_obj_shape = None
        if objects[1].name == "target_block":
            target_obj_pose = kinematic_state["target_block_pose"]
            target_obj_shape = kinematic_state["target_block_shape"]
        else:
            raise ValueError(f"Unknown target object: {objects[1].name}")

        assert target_obj_pose is not None
        # target_block's (x, y) is its bottom-left corner, so add half its
        # width/height to get its center.
        target_obj_center_x = target_obj_pose[:, 0:1] + target_obj_shape[:, 0:1] / 2
        target_obj_center_y = target_obj_pose[:, 1:2] + target_obj_shape[:, 1:2] / 2
        # Safe pose above everything
        way_points.append(
            torch.cat(
                [
                    curr_robot_base_pos[:, 0:1],
                    5
                    * Obstruction2DEnvConfig.robot_base_radius
                    * torch.ones_like(curr_robot_base_pos[:, 1:2]),
                    curr_robot_base_pos[:, 2:3],
                    Obstruction2DEnvConfig.robot_base_radius
                    * torch.ones_like(curr_robot_base_pos[:, 1:2]),
                    curr_robot_joints[:, -1:],
                ],
                dim=1,
            )
        )
        # Above the target object, facing down
        way_points.append(
            torch.cat(
                [
                    target_obj_center_x,
                    5
                    * Obstruction2DEnvConfig.robot_base_radius
                    * torch.ones_like(curr_robot_base_pos[:, 1:2]),
                    (-torch.pi / 2) * torch.ones_like(curr_robot_base_pos[:, 2:3]),
                    Obstruction2DEnvConfig.robot_base_radius
                    * torch.ones_like(curr_robot_base_pos[:, 1:2]),
                    curr_robot_joints[:, -1:],
                ],
                dim=1,
            )
        )
        # Approach the target object as close as possible
        way_points.append(
            torch.cat(
                [
                    target_obj_center_x,
                    target_obj_center_y,
                    (-torch.pi / 2) * torch.ones_like(curr_robot_base_pos[:, 2:3]),
                    Obstruction2DEnvConfig.robot_base_radius
                    * torch.ones_like(curr_robot_base_pos[:, 1:2]),
                    curr_robot_joints[:, -1:],
                ],
                dim=1,
            )
        )
        actions = self._waypoint_to_traj(way_points)
        return actions

    def terminate_with_objects(
        self,
        objects: Sequence[Object],
        obs: Tensor
    ) -> Tensor:
        """Terminate when close enough to the target object.

        Using ReadyGrip predicate logic.
        """
        assert len(objects) == 2
        assert objects[0].name == "robot"
        assert objects[1].name == "target_block"
        robot_pos = extract_robot_pose(obs)[:, 0:2]
        target_obj_pos = extract_object_pose(obs, objects[1])[:, 0:2]
        target_obj_shape = extract_object_shape(obs, objects[1])
        # target_block's (x, y) is its bottom-left corner, so add half its
        # width/height to get its center.
        target_obj_center = target_obj_pos + target_obj_shape / 2
        distance_x = torch.abs(robot_pos[:, 0] - target_obj_center[:, 0])
        distance_y = torch.abs(robot_pos[:, 1] - target_obj_center[:, 1])
        holding = extract_holding_tensor(obs=obs)
        dy_max = (
            target_obj_shape[:, 1] / 2
            + Obstruction2DEnvConfig.robot_gripper_width
            + Obstruction2DEnvConfig.robot_base_radius
            + CFG.obstruction2d_y_tolerance
        )
        distance_ok = (
            (distance_x == 0)
            & (distance_y < dy_max)
            & (~holding)
        )  # shape (B, num_pairs)
        assert self._current_plan is not None
        not_have_current_plan = len(self._current_plan) == 0
        not_have_current_plan_tensor = (
            torch.ones_like(distance_ok, dtype=torch.bool)
            if not_have_current_plan
            else torch.zeros_like(distance_ok, dtype=torch.bool)
        )
        terminated = distance_ok | not_have_current_plan_tensor
        return terminated


class ReachToPlaceSkill(ReachToGripSkill):
    """Skill for Reach an Object for Placing."""

    def get_operator_name(self) -> str:
        return "ReachToPlace"

    def _get_kinematic_plan_given_objects(
        self,
        objects: Sequence[Object],
        kinematic_state: dict,
    ) -> List[Tensor]:
        """Get kinematic plan for reaching to place."""
        curr_robot_base_pos = kinematic_state["robot_pose"][:, 0:3]
        curr_robot_joints = kinematic_state["robot_joints"]
        way_points = [torch.cat([curr_robot_base_pos, curr_robot_joints], dim=1)]
        target_obj_pose = None
        target_obj_shape = None
        if objects[2].name == "target_surface":
            target_obj_pose = kinematic_state["target_surface_pose"]
            target_obj_shape = kinematic_state["target_surface_shape"]
        else:
            raise ValueError(f"Unknown target object: {objects[2].name}")

        assert target_obj_pose is not None
        # target_surface's (x, y) is its bottom-left corner, so add half its
        # width/height to get its center.
        target_obj_center_x = target_obj_pose[:, 0:1] + target_obj_shape[:, 0:1] / 2
        target_obj_center_y = target_obj_pose[:, 1:2] + target_obj_shape[:, 1:2] / 2
        # Safe pose above everything
        way_points.append(
            torch.cat(
                [
                    curr_robot_base_pos[:, 0:1],
                    5
                    * Obstruction2DEnvConfig.robot_base_radius
                    * torch.ones_like(curr_robot_base_pos[:, 1:2]),
                    (-torch.pi / 2) * torch.ones_like(curr_robot_base_pos[:, 2:3]),
                    Obstruction2DEnvConfig.robot_base_radius
                    * torch.ones_like(curr_robot_joints[:, 0:1]),
                    curr_robot_joints[:, -1:],
                ],
                dim=1,
            )
        )
        # Above the target object
        way_points.append(
            torch.cat(
                [
                    target_obj_center_x,
                    5
                    * Obstruction2DEnvConfig.robot_base_radius
                    * torch.ones_like(curr_robot_base_pos[:, 1:2]),
                    (-torch.pi / 2) * torch.ones_like(curr_robot_base_pos[:, 2:3]),
                    Obstruction2DEnvConfig.robot_base_radius
                    * torch.ones_like(curr_robot_joints[:, 0:1]),
                    curr_robot_joints[:, -1:],
                ],
                dim=1,
            )
        )
        # Approach the target object as close as possible
        way_points.append(
            torch.cat(
                [
                    target_obj_center_x,
                    target_obj_center_y,
                    (-torch.pi / 2) * torch.ones_like(curr_robot_base_pos[:, 2:3]),
                    Obstruction2DEnvConfig.robot_base_radius
                    * torch.ones_like(curr_robot_joints[:, 1:2]),
                    curr_robot_joints[:, -1:],
                ],
                dim=1,
            )
        )
        actions = self._waypoint_to_traj(way_points)
        return actions

    def terminate_with_objects(self, objects, obs):
        """Terminate when close enough to the target object.

        Using ReadyPlace predicate logic.
        """
        assert len(objects) == 3
        assert objects[0].name == "robot"
        assert objects[1].name == "target_block"
        assert objects[2].name == "target_surface"
        target_obj1_pos = extract_object_pose(obs, objects[1])[:, 0:2]
        target_obj2_pos = extract_object_pose(obs, objects[2])[:, 0:2]
        target_obj1_shape = extract_object_shape(obs, objects[1])
        target_obj2_shape = extract_object_shape(obs, objects[2])
        # Both objects' (x, y) are bottom-left corners, so add half their
        # width/height to get their centers.
        target_obj1_center = target_obj1_pos + target_obj1_shape / 2
        target_obj2_center = target_obj2_pos + target_obj2_shape / 2
        distance_x = torch.abs(target_obj1_center[:, 0] - target_obj2_center[:, 0])
        distance_y = target_obj1_center[:, 1] - target_obj2_center[:, 1]
        holding = extract_holding_tensor(obs=obs)
        dy_max = (
            target_obj2_shape[:, 1] / 2
            + target_obj1_shape[:, 1] / 2
        )
        distance_ok = (
            (distance_x == 0)
            & (0 < distance_y <= dy_max)
            & holding
        )
        assert self._current_plan is not None
        not_have_current_plan = len(self._current_plan) == 0
        not_have_current_plan_tensor = (
            torch.ones_like(distance_ok, dtype=torch.bool)
            if not_have_current_plan
            else torch.zeros_like(distance_ok, dtype=torch.bool)
        )
        terminated = distance_ok | not_have_current_plan_tensor
        return terminated


class GripSkill(BaseObstruction2DSkill):
    """Skill for gripping the block."""

    def get_operator_name(self) -> str:
        return "Grip"

    def _get_kinematic_plan_given_objects(
        self,
        objects: Sequence[Object],
        kinematic_state: dict,
    ) -> List[Tensor]:
        """Get kinematic plan for gripping."""
        del objects  # unused
        curr_robot_base_pos = kinematic_state["robot_pose"][:, 0:3]
        curr_robot_joints = kinematic_state["robot_joints"]
        way_points = [torch.cat([curr_robot_base_pos, curr_robot_joints], dim=1)]
        actions = self._waypoint_to_traj(way_points)
        actions.extend(
            [
                torch.cat(
                    [
                        curr_robot_base_pos,
                        Obstruction2DEnvConfig.robot_base_radius
                        * torch.ones_like(curr_robot_joints[:, 0:1]),
                        torch.ones_like(curr_robot_joints[:, -1:]),
                    ],
                    dim=1,
                ),
                torch.cat(
                    [
                        curr_robot_base_pos,
                        Obstruction2DEnvConfig.robot_base_radius
                        * torch.ones_like(curr_robot_joints[:, 0:1]),
                        2 * torch.ones_like(curr_robot_joints[:, -1:]),
                    ],
                    dim=1,
                )
            ]
        )
        return actions

    def terminate_with_objects(self, objects, obs):
        """Terminate when the block is grasped."""
        assert len(objects) == 2
        assert objects[0].name == "robot"
        assert objects[1].name == "target_block"
        holding = extract_holding_tensor(obs=obs)
        assert self._current_plan is not None
        not_have_current_plan = len(self._current_plan) == 0
        not_have_current_plan_tensor = (
            torch.ones_like(holding, dtype=torch.bool)
            if not_have_current_plan
            else torch.zeros_like(holding, dtype=torch.bool)
        )
        terminated = holding | not_have_current_plan_tensor
        return terminated


class PlaceSkill(BaseObstruction2DSkill):
    """Skill for placing the hammar."""

    def get_operator_name(self) -> str:
        return "Place"

    def _get_kinematic_plan_given_objects(
        self,
        objects: Sequence[Object],
        kinematic_state: dict,
    ) -> List[Tensor]:
        """Get kinematic plan for placing."""
        del objects  # unused
        curr_robot_base_pos = kinematic_state["robot_pose"][:, 0:3]
        curr_robot_joints = kinematic_state["robot_joints"]
        way_points = [torch.cat([curr_robot_base_pos, curr_robot_joints], dim=1)]
        way_points.append(
            torch.cat(
                [
                    curr_robot_base_pos,
                    Obstruction2DEnvConfig.robot_base_radius
                    * torch.ones_like(curr_robot_joints[:, 0:1]),
                    torch.zeros_like(curr_robot_joints[:, -1:]),
                ],
                dim=1,
            )
        )
        actions = self._waypoint_to_traj(way_points)
        return actions

    def terminate_with_objects(self, objects, obs):
        """Terminate when the placing is done.

        Using On predicate logic.
        """
        assert len(objects) == 3
        assert objects[1].name == "target_block"
        assert objects[2].name == "target_surface"
        target_obj1_pos = extract_object_pose(obs, objects[1])[:, 0:2]
        target_obj2_pos = extract_object_pose(obs, objects[2])[:, 0:2]
        target_obj1_shape = extract_object_shape(obs, objects[1])
        target_obj2_shape = extract_object_shape(obs, objects[2])
        # Both objects' (x, y) are bottom-left corners, so add half their
        # width/height to get their centers.
        target_obj1_center = target_obj1_pos + target_obj1_shape / 2
        target_obj2_center = target_obj2_pos + target_obj2_shape / 2
        distance_x = torch.abs(target_obj1_center[:, 0] - target_obj2_center[:, 0])
        distance_y = target_obj1_center[:, 1] - target_obj2_center[:, 1]
        dy_max = target_obj2_shape[:, 1] / 2 + target_obj1_shape[:, 1] / 2
        on = (
            (distance_x == 0)
            & (0 < distance_y <= dy_max)
        )
        assert self._current_plan is not None
        not_have_current_plan = len(self._current_plan) == 0
        not_have_current_plan_tensor = (
            torch.ones_like(on, dtype=torch.bool)
            if not_have_current_plan
            else torch.zeros_like(on, dtype=torch.bool)
        )
        terminated = on | not_have_current_plan_tensor
        return terminated


class Obstruction2DPerceiver(Perceiver):
    """Perceiver for Obstruction2D environment."""

    def __init__(
        self, 
        predicates: Obstruction2DPredicates, 
        types: Obstruction2DTypes
    ) -> None:
        """Initialize with required types."""
        self.predicates_container = predicates
        self._types = types
        self.objects = Obstruction2DObjects(types)
        self.predicate_interpreters = {
            predicates["ReadyGrip"]: self._interpret_readygrip,
            predicates["ReadyPlace"]: self._interpret_readyplace,
            predicates["Gripping"]: self._interpret_gripping,
            predicates["On"]: self._interpret_on,
        }

    def reset(
        self,
        obs: Tensor,
        info: Optional[Dict] = None,
    ) -> tuple[set[Object], set[GroundAtom], set[GroundAtom]]:
        """Reset perceiver with observation and info."""
        # self.objects remains the same from any task
        assert (
            obs.shape[0] == 1
        ), "Expected batch size of 1 for observation for perceiver reset."
        # Note that for now we assume all the tasks have the same initial atoms (so the same task plan).
        atoms = self._get_atoms(obs, info)
        # hammer is at the target position
        target_block = self.objects.as_dict()["target_block"]
        target_surface = self.objects.as_dict()["target_surface"]
        goal = {self.predicates_container["On"]([target_block, target_surface])}
        return self.objects.as_set(), atoms[0], goal

    def step(
        self,
        obs: Tensor,
        info: Optional[Dict] = None,
    ) -> List[set[GroundAtom]]:
        """Step perceiver with observation."""
        return self._get_atoms(obs, info)

    def _get_atoms(
        self,
        obs: Tensor,
        info: Optional[Dict] = None,
    ) -> List[set[GroundAtom]]:
        """Convert a batch of observations into a List of GroundAtom-sets, one per batch
        element.

        Args:
            obs: Tensor of shape (B, …)

        Returns:
            List of length B, where each entry is the set of GroundAtoms for that obs.
        """
        B = obs.shape[0]
        # start with an empty set for each batch element
        atoms_List: List[set[GroundAtom]] = [set() for _ in range(B)]

        # each interpreter now returns a List[Set[GroundAtom]] of length B
        desired_predicates = list(self.predicates_container.predicates.keys())
        if info is not None and "desired_predicates" in info:
            # If info is provided, we can filter the predicates to only those desired
            desired_predicates = [
                p
                for p in info["desired_predicates"]
                if p in self.predicates_container.predicates
            ]
        for predicate, interpret_fn in self.predicate_interpreters.items():
            if predicate.name not in desired_predicates:
                # If the predicate is not desired, skip it
                continue
            # First get the arguments for the predicate
            # which will extend the number of observation inputs

            # Now we assume all the batch has the same number of objects
            # meaning that we can use the same arguments for all batches.
            input_args: List[List[Object]] = []
            for args in get_object_combinations(
                self.objects.as_set(),
                predicate.types,
                skip_self=True,
            ):
                input_args.append(args)
            # args: List[List[Object]] of length num_grounding
            # stacked_res: Tensor of shape (B, num_grounding)
            stacked_res = interpret_fn(obs, input_args)  # type: ignore[arg-type]
            assert stacked_res.shape[0] == B
            assert stacked_res.shape[1] == len(input_args)
            for b in range(B):
                for n in range(len(input_args)):
                    if stacked_res[b, n]:
                        if predicate.arity > 0:
                            atoms_List[b].add(predicate(input_args[n]))
                        else:
                            atoms_List[b].add(GroundAtom(predicate, []))
        return atoms_List
    
    def _interpret_readygrip(
        self,
        obs: Tensor,
        objects: List[Sequence[Object]],
    ) -> Tensor:
        """
        Interpret ReadyGrip(?robot, ?target_block) predicate.
        Assumptions:
        1. We assume the robot is always grasping the object right above it
        with arm joint = 0.0.
        2. We assume the robot is always facing down (theta = -pi/2).
        3. We assume that the bottom side of the robot gripper touches the 
        top side of the target block when the robot is ready to grip.
        """ 
        obj_positions = []
        obj1_shapes = []
        for obj_pair in objects:
            obj0_p = extract_object_pose(obs, obj_pair[0])[:, 0:2]
            obj1_p = extract_object_pose(obs, obj_pair[1])[:, 0:2]
            obj1_shapes.append(extract_object_shape(obs, obj_pair[1]))
            obj_positions.append(torch.stack([obj0_p, obj1_p], dim=1))
        obj_position_stacked = torch.stack(
            obj_positions, dim=1
        )  # shape (B, num_pairs, 2, 2)
        obj1_shapes_stacked = torch.stack(obj1_shapes, dim=1)  # shape (B, num_pairs, 2)
        # target_block's (x, y) is its bottom-left corner, so add half its
        # width/height to get its center.
        obj1_center = obj_position_stacked[:, :, 1, :] + obj1_shapes_stacked / 2
        distance_x = torch.abs(
            obj_position_stacked[:, :, 0, 0] - obj1_center[:, :, 0]
        )  # shape (B, num_pairs)
        distance_y = torch.abs(
            obj_position_stacked[:, :, 0, 1] - obj1_center[:, :, 1]
        )
        holding = extract_holding_tensor(obs=obs)
        holding = holding.unsqueeze(1).repeat(
            1, obj_position_stacked.shape[1]
        )  # shape (B, num_pairs)
        dy_max = (
            obj1_shapes_stacked[:, :, 1] / 2
            + Obstruction2DEnvConfig.robot_gripper_width
            + Obstruction2DEnvConfig.robot_base_radius
            + CFG.obstruction2d_y_tolerance
        )
        dx_max = CFG.obstruction2d_x_tolerance
        distance_ok = (
            (distance_x < dx_max)
            & (distance_y < dy_max)
            & (~holding)
        )  # shape (B, num_pairs)
        return distance_ok

    def _interpret_readyplace(
        self,
        obs: Tensor,
        objects: List[Sequence[Object]],
    ) -> Tensor:
        """
        Interpret ReadyPlace(?robot, ?target_block, ?target_surface) predicate.
        Assumptions:
        1. We assume the robot is grasping the target block with arm joint = 0.
        2. We assume the robot is always facing down (theta = -pi/2). 
        """
        obj_positions = []
        obj1_shapes = []
        obj2_shapes = []
        holding_obj1 = []
        for obj_pair in objects:
            # getting x,y for the target block and target surface
            obj1_p = extract_object_pose(obs, obj_pair[1])[:, 0:2]
            obj2_p = extract_object_pose(obs, obj_pair[2])[:, 0:2]
            # getting shape (width, height) for the target block and target surface
            obj1_shape = extract_object_shape(obs, obj_pair[1])
            obj2_shape = extract_object_shape(obs, obj_pair[2])
            obj1_shapes.append(obj1_shape)
            obj2_shapes.append(obj2_shape)
            obj_positions.append(torch.stack([obj1_p, obj2_p], dim=1))
            if obj_pair[1].name == "target_block":
                holding_obj1.append(extract_holding_tensor(obs=obs))
            else:
                holding_obj1.append(
                    torch.zeros((obs.shape[0],), dtype=torch.bool, device=obs.device)
                )
        obj_position_stacked = torch.stack(
            obj_positions, dim=1
        )  # shape (B, num_pairs, 2, 2)
        obj1_shapes_stacked = torch.stack(obj1_shapes, dim=1)  # shape (B, num_pairs, 2)
        obj2_shapes_stacked = torch.stack(obj2_shapes, dim=1)  # shape (B, num_pairs, 2)
        # Both objects' (x, y) are bottom-left corners, so add half their
        # width/height to get their centers.
        obj1_center = obj_position_stacked[:, :, 0, :] + obj1_shapes_stacked / 2
        obj2_center = obj_position_stacked[:, :, 1, :] + obj2_shapes_stacked / 2
        # Getting absolute distance in x and y between the target block and target surface
        distance_x = torch.abs(obj1_center[:, :, 0] - obj2_center[:, :, 0])
        # The target block has to be above the target surface, so we don't take the absolute value here
        distance_y = obj1_center[:, :, 1] - obj2_center[:, :, 1]
        holding = torch.stack(holding_obj1, dim=1)  # shape (B, num_pairs)
        dy_max = (
            obj1_shapes_stacked[:, :, 1] / 2
            + obj2_shapes_stacked[:, :, 1] / 2
        )
        # The target block needs to be perfectly aligned with the target surface in x, and above it in y
        distance_ok = (
            (distance_x == 0)
            & (0 < distance_y <= dy_max)
            & holding
        )
        return distance_ok

    def _interpret_on(
        self,
        obs: Tensor,
        objects: List[Sequence[Object]],
    ) -> Tensor:
        """
        Interpret On(?target_block, ?target_surface) predicate.
        """
        obj_positions = []
        obj0_shapes = []
        obj1_shapes = []
        holding_obj0 = []
        for obj_pair in objects:
            obj0_p = extract_object_pose(obs, obj_pair[0])[:, 0:2]
            obj1_p = extract_object_pose(obs, obj_pair[1])[:, 0:2]
            obj_positions.append(torch.stack([obj0_p, obj1_p], dim=1))
            obj0_shape = extract_object_shape(obs, obj_pair[0])
            obj1_shape = extract_object_shape(obs, obj_pair[1])
            obj0_shapes.append(obj0_shape)
            obj1_shapes.append(obj1_shape)
            if obj_pair[0].name == "target_block":
                holding_obj0.append(extract_holding_tensor(obs=obs))
            else:
                holding_obj0.append(
                    torch.zeros((obs.shape[0],), dtype=torch.bool, device=obs.device)
                )
        obj_position_stacked = torch.stack(
            obj_positions, dim=1
        )  # shape (B, num_pairs, 2, 2)
        obj0_shapes_stacked = torch.stack(obj0_shapes, dim=1)  # shape (B, num_pairs, 2)
        obj1_shapes_stacked = torch.stack(obj1_shapes, dim=1)  # shape (B, num_pairs, 2)
        # Both objects' (x, y) are bottom-left corners, so add half their
        # width/height to get their centers.
        obj0_center = obj_position_stacked[:, :, 0, :] + obj0_shapes_stacked / 2
        obj1_center = obj_position_stacked[:, :, 1, :] + obj1_shapes_stacked / 2
        distance_x = torch.abs(obj0_center[:, :, 0] - obj1_center[:, :, 0])
        distance_y = obj0_center[:, :, 1] - obj1_center[:, :, 1]
        holding = torch.stack(holding_obj0, dim=1)
        dy_max = (
            obj0_shapes_stacked[:, :, 1] / 2
            + obj1_shapes_stacked[:, :, 1] / 2
        )
        # Same condition as ReadyPlace, but the target block should not be held by the robot anymore
        is_on = (
            (distance_x == 0)
            & (0 < distance_y <= dy_max)
            & ~holding
        )
        return is_on

    def _interpret_gripping(
        self,
        obs: Tensor,
        objects: List[Sequence[Object]],
    ) -> Tensor:
        """Interpret Gripping(?robot, ?target_block) predicate."""
        holding_obj1 = []
        for obj_pair in objects:
            if obj_pair[1].name == "target_block":
                holding_obj1.append(extract_holding_tensor(obs=obs))
            else:
                holding_obj1.append(
                    torch.zeros((obs.shape[0],), dtype=torch.bool, device=obs.device)
                )
        return torch.stack(holding_obj1, dim=1)  # shape (B, num_pairs)


class Obstruction2DRLTAMPSystem(BaseRLTAMPSystem):
    """Base TAMP system for  Obstruction2D environment."""

    def __init__(
        self,
        planning_components: TensorPlanningComponents,
        seed: int | None = None,
        render_mode: str | None = None,
    ) -> None:
        """Initialize Obstruction2D TAMP system."""
        self._render_mode = render_mode
        self.env_kwargs = {
            "render_mode": render_mode,
        }
        self.env_name = "skill_ref/Obstruction2D-v0"
        super().__init__(
            planning_components, name=" Obstruction2DTAMPSystem", 
            seed=seed  # type: ignore
        )

    def _create_env(self) -> gym.Env:
        """Create base environment."""

        def make_env():
            return gym.make(
                self.env_name,
                **self.env_kwargs,
            )

        if CFG.normalize_action:
            norm_envs = NormalizeActionMultiEnvWrapper(  # type: ignore
                make_env,
                num_envs=CFG.num_envs,
                auto_reset=False,
                to_tensor=True,
                device=CFG.device,
                max_episode_steps=CFG.max_env_steps,
            )
            return norm_envs  # type: ignore
        envs = MultiEnvWrapper(
            make_env,
            num_envs=CFG.num_envs,
            auto_reset=False,
            to_tensor=True,
            device=CFG.device,
            max_episode_steps=CFG.max_env_steps,
        )
        return envs

    def _get_domain_name(self) -> str:
        """Get domain name."""
        return "Obstruction2D-domain"

    def get_domain(self) -> PDDLDomain:
        """Get domain."""
        return PDDLDomain(
            self._get_domain_name(),
            self.components.operators,
            self.components.predicate_container.as_set(),
            self.components.type_container.as_set(),
        )

    @classmethod
    def _create_planning_components(cls) -> TensorPlanningComponents:
        """Create planning components for graph-based StickButton system."""
        types_container = Obstruction2DTypes()

        predicates = Obstruction2DPredicates(types_container)
        ReadyGrip = predicates["ReadyGrip"]
        ReadyPlace = predicates["ReadyPlace"]
        Gripping = predicates["Gripping"]
        On = predicates["On"]

        perceiver = Obstruction2DPerceiver(predicates, types_container)

        robot = Variable("?robot", types_container.robot)
        target_block = Variable("?target_block", types_container.target_block)
        target_surface = Variable("?target_surface", types_container.target_surface)

        operators = {
            LiftedOperator(
                "ReachToGrip",
                [robot, target_block],
                preconditions=set(),
                add_effects={
                    ReadyGrip([robot, target_block]),
                },
                delete_effects=set(),
            ),
            LiftedOperator(
                "ReachToPlace",
                [robot, target_block, target_surface],
                preconditions={
                    Gripping([robot, target_block]),
                },
                add_effects={
                    ReadyPlace([robot, target_block, target_surface]),
                },
                delete_effects=set(),
            ),
            LiftedOperator(
                "Grip",
                [robot, target_block],
                preconditions={
                    ReadyGrip([robot, target_block]),
                },
                add_effects={
                    Gripping([robot, target_block]),
                },
                delete_effects={
                    ReadyGrip([robot, target_block]),
                },
            ),
            LiftedOperator(
                "Place",
                [robot, target_block, target_surface],
                preconditions={
                    ReadyPlace([robot, target_block, target_surface]),
                    Gripping([robot, target_block]),
                },
                add_effects={
                    On([target_block, target_surface]),
                },
                delete_effects={
                    ReadyPlace([robot, target_block, target_surface]),
                    Gripping([robot, target_block]),
                },
            ),
        }

        return TensorPlanningComponents(
            type_container=types_container,
            predicate_container=predicates,
            operators=operators,
            skills=set(),
            perceiver=perceiver,
        )

    @classmethod
    def create_default(
        cls,
        seed: int | None = None,
        render_mode: str | None = None,
    ) -> Obstruction2DRLTAMPSystem:
        """Factory method for creating system with default components."""
        planning_components = cls._create_planning_components()
        system = cls(
            planning_components,
            seed=seed,
            render_mode=render_mode,
        )
        assert isinstance(system.env.unwrapped[0], Obstruction2DEnv)  # type: ignore
        skills = {
            ReachToGripSkill(system.env.unwrapped[0], system.components.operators),  # type: ignore
            ReachToPlaceSkill(system.env.unwrapped[0], system.components.operators),  # type: ignore
            GripSkill(system.env.unwrapped[0], system.components.operators),  # type: ignore
            PlaceSkill(system.env.unwrapped[0], system.components.operators),  # type: ignore
        }
        system.components.skills.update(skills)  # type: ignore
        return system

    def state_to_graph(self, state: Tensor) -> List[GraphData]:
        """Convert Batched Obstruction2D environment state tensor to graph
        representation.

        Args:
            state: State tensor from Obstruction2D environment, batched

        Returns:
            List of GraphData with nodes representing objects and edges representing relationships
        """
        # Get objects from the perceiver's object container
        b = state.shape[0]
        num_nodes = len(self.perceiver.objects.object_to_node.keys())

        # Node features 8: arm_joint (1) + vacuum (1) + width + height (2) +
        # SE2 (x, y, cos(theta), sin(theta)) (4)
        node_feature_dim = 8
        node_features = torch.zeros(b, num_nodes, node_feature_dim)

        # Extract features for each object using existing helper functions
        robot_node_idx = 0
        for obj, i in self.perceiver.objects.object_to_node.items():
            # Extract object pose (position + rotation)
            obj_pose = extract_object_pose(state, obj)[:, :3].cpu()
            cos_theta = torch.cos(obj_pose[:, 2])
            sin_theta = torch.sin(obj_pose[:, 2])
            obj_pose_norm = torch.cat([obj_pose[:, 0:2], cos_theta, sin_theta], dim=-1)
            # Fill in node features
            node_features[:, i, 4:] = obj_pose_norm
            if obj.name == "robot":
                robot_node_idx = i
                node_features[:, i, :2] = extract_robot_joints(obs=state).cpu()
            else:
                node_features[:, i, 2:4] = extract_object_shape(obs=state, obj=obj).cpu()    

        # Create edges: fully connected graph between all objects
        edge_list = []
        edge_features_list = []
        # Edge features (10): arm_joint (1) + vacuum (1)
        # w_1, h_1, w_2, h_2 (4) +
        # SE2 relative pose (x, y, cos(theta), sin(theta)) (4)
        edge_feature_dim = 10

        for i in range(num_nodes):
            for j in range(num_nodes):
                if i != j:  # No self-loops
                    edge_list.append([i, j])
                    # Compute proper relative pose between objects using SE(2) transformation
                    pos_mat_i = xy_cos_sin_to_matrix(
                        node_features[:, i, 3:7]
                    )  # [B, 3, 3]
                    pos_mat_j = xy_cos_sin_to_matrix(
                        node_features[:, j, 3:7]
                    )  # [B, 3, 3]
                    rel_pos_mat = torch.bmm(
                        torch.inverse(pos_mat_i), pos_mat_j
                    )  # [B, 3, 3]
                    rel_pos = matrix_to_xy_cos_sin(
                        rel_pos_mat
                    )  # [B, 4] relative pose in SE(2)
                    wh_i = node_features[:, i, 1:3]  # [B, 2]
                    wh_j = node_features[:, j, 1:3]  # [B, 2]

                    if i == robot_node_idx:
                        robo_joints = node_features[:, i, 0:2]  # [B, 2]
                        edge_feat = torch.cat(
                            [robo_joints, wh_i, wh_j, rel_pos], dim=-1
                        )  # 8-dim edge features
                    else:
                        zero_grasping = torch.zeros(
                            (b, 2), dtype=rel_pos.dtype, device=rel_pos.device
                        )
                        edge_feat = torch.cat(
                            [zero_grasping, wh_i, wh_j, rel_pos], dim=-1
                        )
                    edge_features_list.append(edge_feat)

        # Convert edge list to tensor format
        if edge_list:
            edge_indices = torch.tensor(edge_list, dtype=torch.long).T  # [2, num_edges]
            edge_features = torch.stack(
                edge_features_list, dim=1
            )  # [batch_size, num_edges, edge_feature_dim]
        else:
            edge_indices = torch.empty((2, 0), dtype=torch.long)
            edge_features = torch.empty((b, 0, edge_feature_dim))

        # Create GraphData objects for each batch element
        graph_data_list = []
        for batch_idx in range(b):
            graph_data = GraphData(
                node_features=node_features[batch_idx],  # [num_nodes, node_feature_dim]
                edge_features=edge_features[batch_idx],  # [num_edges, edge_feature_dim]
                edge_indices=edge_indices,  # [2, num_edges] - same for all batch elements
                global_features=None,
                object_to_node=self.perceiver.objects.object_to_node.copy(),
            )
            graph_data_list.append(graph_data)

        return graph_data_list
