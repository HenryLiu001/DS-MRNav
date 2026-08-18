import os

# Simulator v2.5 imports pynput even when keyboard teleoperation is disabled.
# DS-MRNav never enables teleoperation, so the portable dummy backend avoids
# requiring an X connection merely to import or run a headless environment.
os.environ.setdefault('PYNPUT_BACKEND', 'dummy')

from ir_sim.env import env_base
from math import sqrt, pi, cos, sin, atan2
from gym import spaces
from .orca import ORCA
import numpy as np
import math
from scipy.ndimage import rotate
import matplotlib.pyplot as plt
import sys
from PIL import Image
from pathlib import Path


class NavigationEnv(env_base):
    STATIC_SAFE_DIST = 0.6
    STATIC_MIN_DIST = 0.18
    STATIC_DANGER_TOP_K = 3
    STATIC_PROJ_PENALTY_LIMIT = -3.0

    def __init__(self, world_name, neighbors_region=5, neighbors_num=10, vxmax = 1.5, vymax = 1.5, env_train=True, acceler = 0.5, **kwargs):
        world_file = Path(world_name).resolve()
        self.world_dir = world_file.parent
        original_script_dir = sys.path[0]
        sys.path[0] = str(self.world_dir)
        try:
            # Simulator v2.5 resolves this name against sys.path[0]. Passing
            # only the basename avoids duplicating an already absolute path.
            super().__init__(world_name=world_file.name, **kwargs)
        finally:
            sys.path[0] = original_script_dir

        # DS-MRNav owns the static-risk map representation instead of relying
        # on a locally modified simulator checkout. This keeps the environment
        # compatible with the public intelligent-robot-simulator v2.5 tag.
        if self.world_map is None:
            self.Ob_map_matrix = None
        else:
            self._reload_map_matrices(self.world_map)

        self.radius_exp = kwargs.get('radius_exp', 0.2)
        self.nm = neighbors_num

        self.orca_settings = ORCA.Settings(
            max_speed=vxmax,
            radius=0.32,
            time_step=self.step_time,
            neighbor_dist=neighbors_region,
            max_neighbors=neighbors_num,
            time_horizon=2,
            velocity=np.zeros(2)
        )
        self.orca = ORCA(self.orca_settings)
        self.vxmax = vxmax

        self.observation_space = spaces.Dict({
            'state': spaces.Box(-np.inf, np.inf, shape=(7,), dtype=np.float32),
            'front_map': spaces.Box(-np.inf, np.inf, shape=(60, 60), dtype=np.float32)
        })
        
        self.action_space = spaces.Box(low=np.array([-1, -1]), high=np.array([1, 1]), dtype=np.float32)

        self.use_dynamic_close_penalty = kwargs.get('use_dynamic_close_penalty', True)
        self.dynamic_close_weight = kwargs.get('dynamic_close_weight', 0.25)
        self.dynamic_clearance_safe = kwargs.get('dynamic_clearance_safe', 0.45)
        self.dynamic_ttc_safe = kwargs.get('dynamic_ttc_safe', 1.5)
        self.dynamic_close_penalty_limit = kwargs.get('dynamic_close_penalty_limit', -2.0)
        self.current_map_file = kwargs.get('map_file_to_load') or self.world_map
        self.dynamic_obs_type = kwargs.get('dynamic_obs_type', 'orca_hp')
                
        self.reward_weights = {
            'orca': 1.0,
            'danger': 1.0,
            'collision': -5.0,
            'arrival': 5.0,
            'dynamic_close': self.dynamic_close_weight,
        }

        self.reward_ranges = {
            'orca': [-1 , 0.0], 
            'danger': [-1 , 0.0]
        }

        self.acceler = acceler
        self.orca_state_dim = 4
        
        self.previous_arrive_flags = {}
        self.last_reward_debug = []
        self._last_rvo_debug = []
        self._last_move_debug = []
        self._last_danger_debug = {}
        
        self.danger_val_list = [np.ones(32, dtype=np.float32) for _ in range(self.robot_number)]

    def _front_maps_for_robots(self):
        front_map_list = []
        for robot in self.robot_list:
            xy_pos = np.squeeze(robot.state[0:2])
            radian = np.array([np.squeeze(robot.state[2])])
            front_map = self.extract_front_obstacle_region(xy_pos, radian, region_size=60)
            front_map_list.append(front_map)
        return front_map_list

    def _build_dynamic_obs(self, robot, agent_info, orca_planes):
        obs_list = []

        if self.dynamic_obs_type == 'orca_hp':
            for p in orca_planes:
                obs_list.append([
                    float(p.normal[0]),
                    float(p.normal[1]),
                    float(p.point[0]),
                    float(p.point[1]),
                ])
        elif self.dynamic_obs_type == 'raw_neighbor':
            self_pos = np.squeeze(robot.state[0:2]).astype(np.float32)
            self_vel = np.squeeze(robot.vel_omni).astype(np.float32)
            pos_scale = max(float(self.orca_settings.neighbor_dist), 1e-6)
            vel_scale = max(float(self.vxmax), 1e-6)

            for neighbor in agent_info.get('neighbors', []):
                neigh_pos = np.asarray(neighbor['agent_coords'], dtype=np.float32)
                neigh_vel = np.asarray(neighbor['velocity'], dtype=np.float32)
                rel_pos = (neigh_pos - self_pos) / pos_scale
                rel_vel = (neigh_vel - self_vel) / vel_scale
                obs_list.append([
                    float(rel_pos[0]),
                    float(rel_pos[1]),
                    float(rel_vel[0]),
                    float(rel_vel[1]),
                ])
        else:
            raise ValueError(f"Unknown dynamic_obs_type: {self.dynamic_obs_type}")

        if len(obs_list) > self.nm:
            obs_list = obs_list[:self.nm]

        if not obs_list:
            return np.zeros((self.orca_state_dim,), dtype=np.float32)

        return np.concatenate(obs_list).astype(np.float32)
    
    def _reload_map_matrices(self, map_file_path):
        """Load a PNG obstacle map into the risk and simulator matrices."""
        full_path = Path(map_file_path)
        if not full_path.is_absolute():
            full_path = self.world_dir / full_path

        px = int(self._env_base__width / self.xy_reso)
        py = int(self._env_base__height / self.xy_reso)

        img = Image.open(full_path).convert('L')
        img = img.resize((px, py), Image.NEAREST)

        map_matrix = np.array(img)
        map_matrix = 255 - map_matrix
        map_matrix[map_matrix > 127] = 255
        map_matrix[map_matrix <= 127] = 0
        
        # Risk-encoder map: obstacle pixels are one.
        self.Ob_map_matrix = np.flipud(map_matrix)
        self.Ob_map_matrix[self.Ob_map_matrix == 255] = 1

        # Simulator map used for collision detection and rendering.
        self.map_matrix = np.fliplr(map_matrix.T)
        self.components['map_matrix'] = self.map_matrix

    def clear_static_map(self):
        """Remove the active raster map for an explicitly map-free test."""
        self.map_matrix = None
        self.Ob_map_matrix = None
        self.components['map_matrix'] = None
        self.current_map_file = None

    def cal_des_omni_list(self):
        des_vel_list = [robot.cal_des_vel_omni() for robot in self.robot_list]
        return des_vel_list

    def _static_danger_strength(self, dist):
        strength = (self.STATIC_SAFE_DIST - dist) / (self.STATIC_SAFE_DIST - self.STATIC_MIN_DIST)
        return np.clip(strength, 0.0, 1.0)

    def _static_wall_dir_from_sector(self, sector_idx, robot_angle):
        local_angle_raw = (sector_idx / 31.0) * math.pi
        rel_angle = local_angle_raw - math.pi / 2
        global_angle = robot_angle + rel_angle
        return np.array([math.cos(global_angle), math.sin(global_angle)])

    @staticmethod
    def _time_to_collision(rel_pos, rel_vel, combined_radius):
        p = np.asarray(rel_pos, dtype=np.float32)
        v = np.asarray(rel_vel, dtype=np.float32)
        a = float(np.dot(v, v))
        c = float(np.dot(p, p) - combined_radius ** 2)
        if c <= 0.0:
            return 0.0
        if a <= 1e-8:
            return math.inf
        b = 2.0 * float(np.dot(p, v))
        disc = b * b - 4.0 * a * c
        if disc < 0.0:
            return math.inf
        t = (-b - math.sqrt(disc)) / (2.0 * a)
        return t if t >= 0.0 else math.inf

    def _dynamic_safety_debug(self, robot, action_velocity, agent_info):
        self_pos = np.squeeze(robot.state[0:2]).astype(np.float32)
        action_velocity = np.asarray(action_velocity, dtype=np.float32)
        combined_radius = float(self.orca_settings.radius * 2)

        neighbor_min_dist = math.inf
        min_clearance = math.inf
        max_closing_speed = 0.0
        min_ttc = math.inf

        for neighbor in agent_info.get('neighbors', []):
            neigh_pos = np.asarray(neighbor['agent_coords'], dtype=np.float32)
            neigh_vel = np.asarray(neighbor['velocity'], dtype=np.float32)
            rel_pos = neigh_pos - self_pos
            dist = float(np.linalg.norm(rel_pos))
            neighbor_min_dist = min(neighbor_min_dist, dist)
            clearance = dist - combined_radius
            min_clearance = min(min_clearance, clearance)

            unit_rel = rel_pos / dist if dist > 1e-6 else np.zeros(2, dtype=np.float32)
            closing_speed = max(0.0, float(np.dot(action_velocity - neigh_vel, unit_rel)))
            max_closing_speed = max(max_closing_speed, closing_speed)

            ttc = self._time_to_collision(rel_pos, neigh_vel - action_velocity, combined_radius)
            if math.isfinite(ttc):
                min_ttc = min(min_ttc, ttc)

        if not math.isfinite(neighbor_min_dist):
            neighbor_min_dist = self.orca_settings.neighbor_dist
        if not math.isfinite(min_clearance):
            min_clearance = self.orca_settings.neighbor_dist
        if not math.isfinite(min_ttc):
            min_ttc = self.orca_settings.time_horizon

        return {
            'neighbor_count': float(len(agent_info.get('neighbors', []))),
            'neighbor_min_dist': float(neighbor_min_dist),
            'dynamic_min_clearance': float(min_clearance),
            'dynamic_max_closing_speed': float(max_closing_speed),
            'dynamic_min_ttc': float(min_ttc),
        }

    def _calculate_dynamic_close_penalty(self, dynamic_debug):
        clearance = dynamic_debug.get('dynamic_min_clearance', self.orca_settings.neighbor_dist)
        closing_speed = dynamic_debug.get('dynamic_max_closing_speed', 0.0)
        ttc = dynamic_debug.get('dynamic_min_ttc', self.orca_settings.time_horizon)

        clearance_penalty = 0.0
        if clearance < self.dynamic_clearance_safe:
            clearance_scale = (self.dynamic_clearance_safe - clearance) / max(self.dynamic_clearance_safe, 1e-6)
            clearance_penalty = -min(clearance_scale ** 2, abs(self.dynamic_close_penalty_limit))

        ttc_penalty = 0.0
        if closing_speed > 1e-6 and ttc < self.dynamic_ttc_safe:
            ttc_scale = (self.dynamic_ttc_safe - ttc) / max(self.dynamic_ttc_safe, 1e-6)
            speed_scale = min(closing_speed / max(self.vxmax, 1e-6), 1.0)
            ttc_penalty = -(ttc_scale ** 2) * speed_scale

        raw_penalty = clearance_penalty + ttc_penalty
        raw_penalty = max(raw_penalty, self.dynamic_close_penalty_limit)
        return raw_penalty, clearance_penalty, ttc_penalty

    def _get_obstacle_vector(self, danger_vector, robot_angle):
        """Return a global repulsion velocity away from the nearest obstacle."""
        min_idx = np.argmin(danger_vector)
        min_dist = danger_vector[min_idx]

        if min_dist > self.STATIC_SAFE_DIST:
            return np.zeros(2)

        # Sector mapping: 0 (right), 16 (front), 31 (left).
        wall_dir = self._static_wall_dir_from_sector(min_idx, robot_angle)
        rep_dir = -wall_dir
        factor = self._static_danger_strength(min_dist)
        magnitude = self.vxmax * factor
        
        return rep_dir * magnitude


    def rvo_reward_list_cal(self, action_list, danger_vectors=None, **kwargs):    
        ts = self.components['robots'].total_states()
        if danger_vectors is not None:
            self.danger_val_list = danger_vectors
        
        if not ts or not ts[0]: return []

        shaping_reward_list = []
        self._last_rvo_debug = []
        all_positions = np.array([np.squeeze(r.state[0:2]) for r in self.robot_list])
        all_velocities = np.array([np.squeeze(r.vel_omni) for r in self.robot_list])
        agent_info_list = self.orca.find_neighbors(all_positions, all_velocities)
        for i in range(len(ts[0])):
            
            robot = self.robot_list[i]
            action = action_list[i]
            danger_val = self.danger_val_list[i]

            agent_info = agent_info_list[i]
            pref_velocity = np.squeeze(robot.cal_des_vel_omni())

            orca_planes = self.orca.compute_orca_planes(pref_velocity, agent_info)
            new_velocity = self.orca.compute_new_velocity(pref_velocity, orca_planes)
            is_compliant, penetration_depth = self.orca.is_velocity_in_orca_planes(action, orca_planes)

            dis_des = sqrt((action[0] - pref_velocity[0] )**2 + (action[1] - pref_velocity[1])**2)
            dis_des0 = sqrt((action[0] - new_velocity[0] )**2 + (action[1] - new_velocity[1])**2)
            # Penalize ORCA constraint penetration and preferred-velocity error.
            raw_orca_reward = -(penetration_depth + dis_des / 3)

            raw_danger_reward = self.calculate_danger_reward(danger_val, action, robot.state[2])
            danger_debug = getattr(self, '_last_danger_debug', {})
            dynamic_debug = self._dynamic_safety_debug(robot, action, agent_info)
            if self.use_dynamic_close_penalty:
                raw_dynamic_close_penalty, dynamic_clearance_penalty, dynamic_ttc_penalty = \
                    self._calculate_dynamic_close_penalty(dynamic_debug)
            else:
                raw_dynamic_close_penalty, dynamic_clearance_penalty, dynamic_ttc_penalty = 0.0, 0.0, 0.0

            final_shaping_reward = (self.reward_weights['orca'] * raw_orca_reward +
                                    self.reward_weights['danger'] * raw_danger_reward +
                                    self.reward_weights['dynamic_close'] * raw_dynamic_close_penalty) 

            shaping_reward_list.append(final_shaping_reward)
            self._last_rvo_debug.append({
                'shaping_reward': float(final_shaping_reward),
                'raw_orca_reward': float(raw_orca_reward),
                'raw_danger_reward': float(raw_danger_reward),
                'raw_dynamic_close_penalty': float(raw_dynamic_close_penalty),
                'dynamic_clearance_penalty': float(dynamic_clearance_penalty),
                'dynamic_ttc_penalty': float(dynamic_ttc_penalty),
                'orca_penetration': float(penetration_depth),
                'orca_des_vel_error': float(dis_des),
                'current_map_file': self.current_map_file if self.current_map_file is not None else 'default',
                **danger_debug,
                **dynamic_debug,
            })


        return shaping_reward_list


    def calculate_danger_reward(self, danger_vector, action_velocity, robot_angle):

        base_penalty = 0.0
        min_dist_norm = np.min(danger_vector)
        if min_dist_norm < self.STATIC_MIN_DIST:
            base_penalty = -1.5

        repulsion_vel = self._get_obstacle_vector(danger_vector, robot_angle)

        if np.linalg.norm(repulsion_vel) < 0.01:
            return base_penalty

        wall_dir = - repulsion_vel / np.linalg.norm(repulsion_vel)

        projection = np.dot(action_velocity, wall_dir)

        proj_penalty = 0.0
        if projection > 0:
            dist_weight = max(0.0, self.STATIC_SAFE_DIST - min_dist_norm) / self.STATIC_SAFE_DIST
            proj_penalty = -2.0 * projection * (dist_weight ** 2)

        return base_penalty + proj_penalty

    def extract_front_obstacle_region(self, robot_pos, robot_orientation, region_size=60):
            if self.Ob_map_matrix is None:
                return np.zeros((region_size, region_size))

            O_robot_orientation = robot_orientation
            
            if 0 <= robot_orientation <= math.pi / 2:
                robot_orientation = math.pi / 2 - robot_orientation
            elif math.pi / 2 < robot_orientation <= math.pi:
                robot_orientation = -(robot_orientation - math.pi / 2)
            elif -math.pi / 2 <= robot_orientation < 0:
                robot_orientation = -robot_orientation + math.pi / 2
            elif -math.pi <= robot_orientation < -math.pi / 2:
                robot_orientation = -(3 * math.pi / 2 + robot_orientation)
            else:
                robot_orientation = (robot_orientation + math.pi) % (2 * math.pi) - math.pi
                if 0 <= robot_orientation <= math.pi / 2:
                    robot_orientation = math.pi / 2 - robot_orientation
                elif math.pi / 2 < robot_orientation <= math.pi:
                    robot_orientation = -(robot_orientation - math.pi / 2)
                elif -math.pi / 2 <= robot_orientation < 0:
                    robot_orientation = -robot_orientation + math.pi / 2
                elif -math.pi <= robot_orientation < -math.pi / 2:
                    robot_orientation = -(3 * math.pi / 2 + robot_orientation)

            robot_x, robot_y = robot_pos
            map_x = robot_x / self.xy_reso
            map_y = robot_y / self.xy_reso

            map_height, map_width = self.Ob_map_matrix.shape
            map_center_x = map_width / 2
            map_center_y = map_height / 2

            rel_x = map_x - map_center_x
            rel_y = map_y - map_center_y

            cos_theta = math.cos(robot_orientation)
            sin_theta = math.sin(robot_orientation)
            rotated_rel_x = rel_x * cos_theta - rel_y * sin_theta
            rotated_rel_y = rel_x * sin_theta + rel_y * cos_theta
            rotated_map_x = rotated_rel_x + map_center_x
            rotated_map_y = rotated_rel_y + map_center_y

            rotated_map = rotate(self.Ob_map_matrix, angle=-math.degrees(robot_orientation), reshape=False, order=0, mode='constant', cval=0)

            half_size = region_size // 2
            min_x = int(rotated_map_x) - half_size
            max_x = int(rotated_map_x) + half_size
            min_y = int(rotated_map_y)
            max_y = int(rotated_map_y) + region_size

            pad_x_before = max(0, -min_x)
            pad_y_before = max(0, -min_y)
            pad_x_after = max(0, max_x - rotated_map.shape[1])
            pad_y_after = max(0, max_y - rotated_map.shape[0])

            min_x_clipped = max(min_x, 0)
            min_y_clipped = max(min_y, 0)
            max_x_clipped = min(max_x, rotated_map.shape[1])
            max_y_clipped = min(max_y, rotated_map.shape[0])

            front_map = rotated_map[min_y_clipped:max_y_clipped, min_x_clipped:max_x_clipped]

            if pad_x_before or pad_y_before or pad_x_after or pad_y_after:
                front_map = np.pad(front_map, 
                                ((pad_y_before, pad_y_after), (pad_x_before, pad_x_after)), 
                                'constant', constant_values=0)

            front_map = front_map[:region_size, :region_size]
            
            return front_map

    def obs_move_reward_list(self, action_list, **kwargs):
        ts = self.components['robots'].total_states()
        
        if not self.robot_list: return [], [], [], []
        self._last_move_debug = []

        current_front_map_list = self._front_maps_for_robots()

        all_positions = np.array([np.squeeze(r.state[0:2]) for r in self.robot_list])
        all_velocities = np.array([np.squeeze(r.vel_omni) for r in self.robot_list])
        agent_info_list = self.orca.find_neighbors(all_positions, all_velocities)

        obs_reward_list = list(map(
            lambda robot, action, dvec, agent_info: self.observation_reward(
                robot, ts[1], ts[2], ts[3], action, danger_vec=dvec, agent_info=agent_info, **kwargs
            ),
            self.robot_list,
            action_list,
            self.danger_val_list,
            agent_info_list
        ))

        obs_list = [l[0] for l in obs_reward_list]
        reward_list = [l[1] for l in obs_reward_list]
        done_list = [l[2] for l in obs_reward_list]
        info_list = [l[3] for l in obs_reward_list]
        self._last_move_debug = [l[4] for l in obs_reward_list]
        front_map_list = current_front_map_list

        obs_dict_list = [{'state': o, 'front_map': fm} for o, fm in zip(obs_list, front_map_list)]

        return obs_dict_list, reward_list, done_list, info_list
    def observation_reward(self, robot, nei_state_list, obs_circular_list, obs_line_list, action, danger_vec=None, agent_info=None, **kwargs):
        
        if agent_info is None:
            all_positions = np.array([np.squeeze(r.state[0:2]) for r in self.robot_list])
            all_velocities = np.array([np.squeeze(r.vel_omni) for r in self.robot_list])
            agent_info = self.orca.find_neighbors(all_positions, all_velocities)[robot.id]
        des_vel = np.squeeze(robot.cal_des_vel_omni())
        pref_velocity = des_vel
        orca_planes = self.orca.compute_orca_planes(pref_velocity, agent_info)
        new_velocity = self.orca.compute_new_velocity(pref_velocity, orca_planes)

        cur_vel = np.squeeze(robot.vel_omni)

        radian = np.array([np.squeeze(robot.state[2])])

        if danger_vec is not None:
            danger_val = danger_vec
        else:
            # A unit vector represents no detected static risk.
            danger_val = np.ones(32)

        repulsion_vel = self._get_obstacle_vector(danger_val, radian[0])

        # Proprioceptive state has seven dimensions.
        propri_obs = np.concatenate([cur_vel, new_velocity, radian, repulsion_vel])
        exter_obs = self._build_dynamic_obs(robot, agent_info, orca_planes)

        observation = np.round(np.concatenate([propri_obs, exter_obs]), 2)

        flag_before_check = self.previous_arrive_flags.get(robot.id, False)
        is_arrived_now = robot.arrive()

        if is_arrived_now and not flag_before_check:
            arrive_reward_flag = True
        else:
            arrive_reward_flag = False
        
        self.previous_arrive_flags[robot.id] = robot.arrive_flag
        

        collision_flag = robot.collision_check(self.components)
        
        mov_reward = self.mov_reward(collision_flag, arrive_reward_flag)
        reward = mov_reward
        done = True if collision_flag else False
        info = True if robot.arrive_flag else False
        move_debug = {
            'move_reward': float(mov_reward),
            'collision_reward': float(-10 if collision_flag else 0.0),
            'arrival_reward': float(10 if arrive_reward_flag else 0.0),
            'collision': float(bool(collision_flag)),
            'arrival': float(bool(robot.arrive_flag)),
        }

        return [observation, reward, done, info, move_debug]

    def mov_reward(self, collision_flag, arrive_reward_flag, reward_parameter=(0.2, 0.1, 0.1, 0.2, 0.2, 1, -10, 10), min_exp_time=100, dis2goal=100):
        p1, p2, p3, p4, p5, p6, p7, p8 = reward_parameter
        collision_reward = -10.0 if collision_flag else 0
        arrive_reward = 10.0 if arrive_reward_flag else 0
        return collision_reward + arrive_reward

    def observation(self, robot, nei_state_list, obs_circular_list, obs_line_list):

        all_positions = np.array([np.squeeze(r.state[0:2]) for r in self.robot_list])
        all_velocities = np.array([np.squeeze(r.vel_omni) for r in self.robot_list])

        agent_info = self.orca.find_neighbors(all_positions, all_velocities)[robot.id]
        des_vel = np.squeeze(robot.cal_des_vel_omni())
        pref_velocity = des_vel
        orca_planes = self.orca.compute_orca_planes(pref_velocity, agent_info)
        new_velocity = self.orca.compute_new_velocity(pref_velocity, orca_planes)

        cur_vel = np.squeeze(robot.vel_omni)

        
        radian = np.array([np.squeeze(robot.state[2])])

        xy_pos = np.squeeze(robot.state[0:2])
        front_map = self.extract_front_obstacle_region(xy_pos, radian, region_size=60)

        danger_val = np.ones(32)
        repulsion_vel = self._get_obstacle_vector(danger_val, radian[0])

        propri_obs = np.concatenate([cur_vel, new_velocity, radian, repulsion_vel])
        exter_obs = self._build_dynamic_obs(robot, agent_info, orca_planes)
            
        observation = np.round(np.concatenate([propri_obs, exter_obs]), 2)
        

        return observation, front_map

 
    def env_reset(self, reset_mode=1, reset_obstacles=False, obstacle_area=None, **kwargs):
        
        map_file_to_load = kwargs.get('map_file_to_load', None)
        if map_file_to_load:
            print(f"正在加载新地图: {map_file_to_load}")
            self._reload_map_matrices(map_file_to_load)
            self.current_map_file = map_file_to_load
        

        self.previous_arrive_flags.clear()

        self.components['robots'].robots_reset(reset_mode, **kwargs)
        ts = self.components['robots'].total_states()
        
        if not self.robot_list: return []
        
        obs_reward_list = list(map(lambda robot: self.observation(robot, ts[1], ts[2], ts[3]), self.robot_list))
        
        obs_list = [l[0] for l in obs_reward_list]
        front_map_list = [l[1] for l in obs_reward_list]
        
        obs_dict_list = [{'state': o, 'front_map': fm} for o, fm in zip(obs_list, front_map_list)]

        return obs_dict_list

    def env_reset_one(self, id):
        self.components['robots'].robot_reset(id)

    def env_observation(self):
        ts = self.components['robots'].total_states()
        
        if not self.robot_list: return []

        obs_reward_list = list(map(lambda robot: self.observation(robot, ts[1], ts[2], ts[3]), self.robot_list))
        
        obs_list = [l[0] for l in obs_reward_list]
        front_map_list = [l[1] for l in obs_reward_list]

        obs_dict_list = [{'state': o, 'front_map': fm} for o, fm in zip(obs_list, front_map_list)]
        return obs_dict_list
