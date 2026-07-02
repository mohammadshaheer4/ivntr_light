"""Obstruction 2D env with multiple robots."""

import inspect
from typing import Any

import numpy as np
from prpl_utils.utils import wrap_angle
from relational_structs import Object, ObjectCentricState
from relational_structs.utils import create_state_from_dict

from kinder.envs.kinematic2d.base_env import (
    ObjectCentricKinematic2DRobotEnv,
    RobotActionSpace,
)
from kinder.envs.kinematic2d.object_types import (
    CRVRobotType,
    Kinematic2DRobotEnvTypeFeatures,
    RectangleType,
)
from kinder.envs.kinematic2d.obstruction2d import (
    ConstantObjectKinDEREnv,
    Obstruction2DEnvConfig,
    TargetBlockType,
    TargetSurfaceType,
)
from kinder.envs.kinematic2d.structs import MultiBody2D, SE2Pose, ZOrder
from kinder.envs.kinematic2d.utils import (
    CRVRobotActionSpace,
    create_walls_from_world_boundaries,
    get_suctioned_objects,
    is_inside,
    is_on,
    snap_suctioned_objects,
)
from kinder.envs.utils import (
    sample_se2_pose,
    state_2d_has_collision,
)

class MultiCRVRobotActionSpace(RobotActionSpace):
    """Concatenated action space for N CRV robots.

    The flat action vector is [action_robot0 | action_robot1 | ...], where each sub-
    action is (dx, dy, dtheta, darm, vac) with the same bounds for every robot.
    """

    _DIMS_PER_ROBOT = 5

    def __init__(
        self, num_robots: int, single_robot_space: CRVRobotActionSpace
    ) -> None:
        self._num_robots = num_robots
        low = np.tile(single_robot_space.low, num_robots)
        high = np.tile(single_robot_space.high, num_robots)
        super().__init__(low, high)

    def create_markdown_description(self) -> str:
        return (
            f"A flat action vector of length {self._num_robots * self._DIMS_PER_ROBOT} "
            f"composed of {self._num_robots} concatenated single-robot actions "
            "(dx, dy, dtheta, darm, vac) with identical bounds per robot."
        )

    @classmethod
    def get_dim_per_robot(cls) -> int:
        return cls._DIMS_PER_ROBOT


class ObjectCentricObstruction2DMultipleEnv(
    ObjectCentricKinematic2DRobotEnv[Obstruction2DEnvConfig]
):
    """Multi-robot variant of Obstruction2DEnv.

    All robots share a single target block and target surface. The episode ends when any robot successfully places the block onto the surface.

    **Task Description:** Two robots must cooperate to clear obstructions from a target surface and then place a target block onto it.

    **(Important) Observation:** Flat vector of length 58 (2 robots * 9 + 4 objects * 10),
    ordered as [robot_0, robot_1, target_surface, target_block, obstruction_0, obstruction_1]:

    - [0:9]:   robot_0: x, y, theta, base_radius, arm_joint, arm_length, vacuum, gripper_height, gripper_width
    - [9:18]:  robot_1: x, y, theta, base_radius, arm_joint, arm_length, vacuum, gripper_height, gripper_width
    - [18:28]: target_surface: x, y, theta, static, color_r, color_g, color_b, z_order, width, height
    - [28:38]: target_block: x, y, theta, static, color_r, color_g, color_b, z_order, width, height
    - [38:48]: obstruction_0: x, y, theta, static, color_r, color_g, color_b, z_order, width, height
    - [48:58]: obstruction_1: x, y, theta, static, color_r, color_g, color_b, z_order, width, height

    **Success Conditions:**
    - target_block is resting on target_surface
    - target_block is not held by any robot
    """
    def __init__(
        self,
        num_robots: int = 2,
        num_obstructions: int = 2,
        config: Obstruction2DEnvConfig = Obstruction2DEnvConfig(),
        **kwargs,
    ) -> None:
        # Must be set before super().__init__ because _create_action_space is called
        # there.
        self._num_robots = num_robots
        self._num_obstructions = num_obstructions
        super().__init__(config, **kwargs)

    def _create_action_space(
        self, config: Obstruction2DEnvConfig
    ) -> MultiCRVRobotActionSpace:
        single = CRVRobotActionSpace(
            min_dx=config.min_dx,
            max_dx=config.max_dx,
            min_dy=config.min_dy,
            max_dy=config.max_dy,
            min_dtheta=config.min_dtheta,
            max_dtheta=config.max_dtheta,
            min_darm=config.min_darm,
            max_darm=config.max_darm,
            min_vac=config.min_vac,
            max_vac=config.max_vac,
        )
        return MultiCRVRobotActionSpace(self._num_robots, single)

    def _sample_initial_state(self) -> ObjectCentricState:
        static_objects = set(self.initial_constant_state)
        assert not state_2d_has_collision(
            self.initial_constant_state,
            static_objects,
            static_objects,
            {},
        )
        n = self.config.max_initial_state_sampling_attempts
        for _ in range(n):
            robot_poses = [
                sample_se2_pose(self.config.robot_init_pose_bounds, self.np_random)
                for _ in range(self._num_robots)
            ]
            target_block_pose = sample_se2_pose(
                self.config.target_block_init_pose_bounds, self.np_random
            )
            target_block_shape = (
                self.np_random.uniform(*self.config.target_block_width_bounds),
                self.np_random.uniform(*self.config.target_block_height_bounds),
            )
            target_surface_pose = sample_se2_pose(
                self.config.target_surface_init_pose_bounds, self.np_random
            )
            target_surface_width_addition = self.np_random.uniform(
                *self.config.target_surface_width_addition_bounds
            )
            target_surface_shape = (
                target_block_shape[0] + target_surface_width_addition,
                self.config.target_surface_height,
            )
            obstructions: list[tuple[SE2Pose, tuple[float, float]]] = []
            for _ in range(self._num_obstructions):
                obstruction_shape = (
                    self.np_random.uniform(*self.config.obstruction_width_bounds),
                    self.np_random.uniform(*self.config.obstruction_height_bounds),
                )
                obstruction_init_on_target = (
                    self.np_random.uniform()
                    < self.config.obstruction_init_on_target_prob
                )
                if obstruction_init_on_target:
                    old_lb, old_ub = self.config.obstruction_init_pose_bounds
                    new_x_lb = target_surface_pose.x - obstruction_shape[0]
                    new_x_ub = target_surface_pose.x + target_surface_shape[0]
                    new_lb = SE2Pose(new_x_lb, old_lb.y, old_lb.theta)
                    new_ub = SE2Pose(new_x_ub, old_ub.y, old_ub.theta)
                    pose_bounds = (new_lb, new_ub)
                else:
                    pose_bounds = self.config.obstruction_init_pose_bounds
                obstruction_pose = sample_se2_pose(pose_bounds, self.np_random)
                obstructions.append((obstruction_pose, obstruction_shape))

            state = self._create_initial_state(
                robot_poses,
                target_surface_pose,
                target_surface_shape,
                target_block_pose,
                target_block_shape,
                obstructions,
            )
            if self._target_satisfied(state, {}):
                continue
            full_state = state.copy()
            full_state.data.update(self.initial_constant_state.data)
            all_objects = set(full_state)
            if state_2d_has_collision(full_state, all_objects, all_objects, {}):
                continue
            if self._surface_outside_table(full_state, {}):
                continue
            return state
        raise RuntimeError(f"Failed to sample initial state after {n} attempts")

    def _create_constant_initial_state_dict(self) -> dict[Object, dict[str, float]]:
        init_state_dict: dict[Object, dict[str, float]] = {}

        table = Object("table", RectangleType)
        init_state_dict[table] = {
            "x": self.config.table_pose.x,
            "y": self.config.table_pose.y,
            "theta": self.config.table_pose.theta,
            "width": self.config.table_width,
            "height": self.config.table_height,
            "static": True,
            "color_r": self.config.table_rgb[0],
            "color_g": self.config.table_rgb[1],
            "color_b": self.config.table_rgb[2],
            "z_order": ZOrder.ALL.value,
        }

        assert isinstance(self.action_space, MultiCRVRobotActionSpace)
        # Extract bounds from the first robot's sub-action slice.
        min_dx, min_dy = self.action_space.low[:2]
        max_dx, max_dy = self.action_space.high[:2]
        wall_state_dict = create_walls_from_world_boundaries(
            self.config.world_min_x,
            self.config.world_max_x,
            self.config.world_min_y,
            self.config.world_max_y,
            min_dx,
            max_dx,
            min_dy,
            max_dy,
        )
        init_state_dict.update(wall_state_dict)
        return init_state_dict

    def _create_initial_state(
        self,
        robot_poses: list[SE2Pose],
        target_surface_pose: SE2Pose,
        target_surface_shape: tuple[float, float],
        target_block_pose: SE2Pose,
        target_block_shape: tuple[float, float],
        obstructions: list[tuple[SE2Pose, tuple[float, float]]],
    ) -> ObjectCentricState:
        init_state_dict: dict[Object, dict[str, float]] = {}

        for i, robot_pose in enumerate(robot_poses):
            robot = Object(f"robot_{i}", CRVRobotType)
            init_state_dict[robot] = {
                "x": robot_pose.x,
                "y": robot_pose.y,
                "theta": robot_pose.theta,
                "base_radius": self.config.robot_base_radius,
                "arm_joint": self.config.robot_base_radius,
                "arm_length": self.config.robot_arm_length,
                "vacuum": 0.0,
                "gripper_height": self.config.robot_gripper_height,
                "gripper_width": self.config.robot_gripper_width,
            }

        target_surface = Object("target_surface", TargetSurfaceType)
        init_state_dict[target_surface] = {
            "x": target_surface_pose.x,
            "y": target_surface_pose.y,
            "theta": target_surface_pose.theta,
            "width": target_surface_shape[0],
            "height": target_surface_shape[1],
            "static": True,
            "color_r": self.config.target_surface_rgb[0],
            "color_g": self.config.target_surface_rgb[1],
            "color_b": self.config.target_surface_rgb[2],
            "z_order": ZOrder.NONE.value,
        }

        target_block = Object("target_block", TargetBlockType)
        init_state_dict[target_block] = {
            "x": target_block_pose.x,
            "y": target_block_pose.y,
            "theta": target_block_pose.theta,
            "width": target_block_shape[0],
            "height": target_block_shape[1],
            "static": False,
            "color_r": self.config.target_block_rgb[0],
            "color_g": self.config.target_block_rgb[1],
            "color_b": self.config.target_block_rgb[2],
            "z_order": ZOrder.ALL.value,
        }

        for i, (obstruction_pose, obstruction_shape) in enumerate(obstructions):
            obstruction = Object(f"obstruction_{i}", RectangleType)
            init_state_dict[obstruction] = {
                "x": obstruction_pose.x,
                "y": obstruction_pose.y,
                "theta": obstruction_pose.theta,
                "width": obstruction_shape[0],
                "height": obstruction_shape[1],
                "static": False,
                "color_r": self.config.obstruction_rgb[0],
                "color_g": self.config.obstruction_rgb[1],
                "color_b": self.config.obstruction_rgb[2],
                "z_order": ZOrder.ALL.value,
            }

        return create_state_from_dict(init_state_dict, Kinematic2DRobotEnvTypeFeatures)

    def _target_satisfied(
        self,
        state: ObjectCentricState,
        static_object_body_cache: dict[Object, MultiBody2D],
    ) -> bool:
        target_objects = state.get_objects(TargetBlockType)
        assert len(target_objects) == 1
        target_surfaces = state.get_objects(TargetSurfaceType)
        assert len(target_surfaces) == 1
        return is_on(
            state, target_objects[0], target_surfaces[0], static_object_body_cache
        )

    def _surface_outside_table(
        self,
        state: ObjectCentricState,
        static_object_body_cache: dict[Object, MultiBody2D],
    ) -> bool:
        target_surfaces = state.get_objects(TargetSurfaceType)
        assert len(target_surfaces) == 1
        tables = [o for o in state.get_objects(RectangleType) if o.name == "table"]
        assert len(tables) == 1
        return not is_inside(
            state,
            target_surfaces[0],
            tables[0],
            static_object_body_cache,
        )

    def _get_reward_and_done(self) -> tuple[float, bool]:
        assert self._current_state is not None
        terminated = self._target_satisfied(
            self._current_state, self._static_object_body_cache
        )
        return -1.0, terminated

    def step(self, action):  # type: ignore[override]
        assert self.action_space.contains(action)
        assert self._current_state is not None, "Need to call reset()"

        dims = MultiCRVRobotActionSpace.get_dim_per_robot()
        state = self._current_state.copy()
        robots = sorted(
            [o for o in state if o.is_instance(CRVRobotType)], key=lambda o: o.name
        )
        assert len(robots) == self._num_robots

        # Apply each sub-action to its robot and collect suction state.
        all_suctioned: list[list[tuple[Object, SE2Pose]]] = []
        for i, robot in enumerate(robots):
            sub = action[i * dims : (i + 1) * dims]
            dx, dy, dtheta, darm, vac = sub
            new_x = state.get(robot, "x") + dx
            new_y = state.get(robot, "y") + dy
            new_theta = wrap_angle(state.get(robot, "theta") + dtheta)
            min_arm = state.get(robot, "base_radius")
            max_arm = state.get(robot, "arm_length")
            new_arm = np.clip(state.get(robot, "arm_joint") + darm, min_arm, max_arm)
            state.set(robot, "x", new_x)
            state.set(robot, "y", new_y)
            state.set(robot, "arm_joint", new_arm)
            state.set(robot, "theta", new_theta)
            state.set(robot, "vacuum", vac)
            suctioned = get_suctioned_objects(self._current_state, robot)
            all_suctioned.append(suctioned)

        # Snap suctioned objects for each robot.
        for robot, suctioned in zip(robots, all_suctioned):
            snap_suctioned_objects(state, robot, suctioned)

        # Push-through for objects moved by contact.
        all_moved: set[tuple[Object, SE2Pose]] = set()
        for suctioned in all_suctioned:
            state, moved = self.get_objects_to_move(state, suctioned)
            all_moved.update(moved)

        # Collect all moving objects across all robots for collision checking.
        moving_objects: set[Object] = set(robots)
        for suctioned in all_suctioned:
            moving_objects.update(o for o, _ in suctioned)
        moving_objects.update(o for o, _ in all_moved)

        full_state = state.copy()
        full_state.data.update(self.initial_constant_state.data)
        obstacles = set(full_state) - moving_objects
        if not state_2d_has_collision(
            full_state, moving_objects, obstacles, self._static_object_body_cache
        ):
            self._current_state = state

        reward, terminated = self._get_reward_and_done()
        truncated = False
        observation = self._get_obs()
        info = self._get_info()
        return observation, reward, terminated, truncated, info



class Obstruction2DMultipleEnv(ConstantObjectKinDEREnv):
    """Obstruction 2D env with multiple robots and a constant number of objects."""

    def __init__(
        self, num_robots: int = 2, num_obstructions: int = 2, **kwargs
    ) -> None:
        self._num_robots = num_robots
        self._num_obstructions = num_obstructions
        super().__init__(
            num_robots=num_robots, num_obstructions=num_obstructions, **kwargs
        )

    def _create_object_centric_env(
        self, *args, **kwargs
    ) -> ObjectCentricObstruction2DMultipleEnv:
        return ObjectCentricObstruction2DMultipleEnv(*args, **kwargs)

    def _get_constant_object_names(
        self, exemplar_state: ObjectCentricState
    ) -> list[str]:
        constant_objects = [f"robot_{i}" for i in range(self._num_robots)]
        constant_objects += ["target_surface", "target_block"]
        for obj in sorted(exemplar_state):
            if obj.name.startswith("obstruct"):
                constant_objects.append(obj.name)
        return constant_objects

    def _create_env_markdown_description(self) -> str:
        return (
            "A 2D environment where multiple robots cooperate to place a shared target "
            "block onto a shared target surface. The block must be completely contained "
            "within the surface boundaries.\n\n"
            "The target surface may be initially obstructed. Each robot has a movable "
            "circular base and a retractable arm with a rectangular vacuum end effector. "
            "The joint action is a flat concatenation of each robot's individual action.\n"
        )

    def _create_variant_markdown_description(self) -> str:
        return (
            "The number of obstructions differs between environment variants. "
            "For example, Obstruction2DMultiple-r2-o0 has 2 robots and no obstructions, "
            "while Obstruction2DMultiple-r2-o4 has 2 robots and 4 obstructions."
        )

    def _create_variant_specific_description(self) -> str:
        obs_str = (
            "no obstructions"
            if self._num_obstructions == 0
            else f"{self._num_obstructions} obstruction"
            + ("s" if self._num_obstructions > 1 else "")
        )
        return f"This variant has {self._num_robots} robots and {obs_str}."

    def _create_reward_markdown_description(self) -> str:
        return (
            f"A penalty of -1.0 is given at every time step until termination, which "
            f'occurs when the target block is "on" the target surface. '
            f'The definition of "on" is given below:\n'
            f"```python\n{inspect.getsource(is_on)}```\n"
        )

    def _create_references_markdown_description(self) -> str:
        return (
            "Extends the single-robot Obstruction2D environment to the multi-robot "
            "setting. The single-robot variant was inspired by the "
            '"1D Continuous TAMP" environment in '
            "[PDDLStream](https://github.com/caelan/pddlstream).\n"
        )

    def get_num_robots(self) -> int:
        return self._num_robots
