import numpy as np
from scipy.spatial import KDTree
from typing import List, Dict, Any, Tuple
from dataclasses import dataclass
import copy
import math

RVO_EPSILON = 0.00001

class ORCA:
    @dataclass
    class Settings:
        """ORCA agent and neighborhood settings."""
        max_speed: float
        radius: float
        time_step: float
        neighbor_dist: float
        max_neighbors: int
        time_horizon: float
        velocity: np.ndarray

    class Plane:
        """A linear velocity constraint."""
        def __init__(self, point: np.ndarray = np.zeros(2), normal: np.ndarray = np.zeros(2)):
            self.point: np.ndarray = point
            self.normal: np.ndarray = normal

    def __init__(self, settings: Settings):
        self.settings = settings

    def find_neighbors(self, agents: np.ndarray, velocities: np.ndarray) -> List[Dict[str, Any]]:
        """Find the neighbors of every agent."""
        tree = KDTree(agents)
        distances, indices = tree.query(agents, k=self.settings.max_neighbors + 1)

        neighbors_list = []
        for i, (agent, agent_velocity, agent_distances, agent_indices) in enumerate(
            zip(agents, velocities, distances, indices)):
            agent_info = {
                'agent': {
                    'id': i,
                    'me_coords': agent,
                    'velocity': agent_velocity
                },
                'neighbors': []
            }
            for dist, idx in zip(agent_distances[1:], agent_indices[1:]):
                if dist < self.settings.neighbor_dist and idx < len(agents):
                    agent_info['neighbors'].append({
                        'agent_id': idx,
                        'agent_coords': agents[idx],
                        'velocity': velocities[idx],
                        'distance': dist,
                        'collision': dist <= self.settings.radius
                    })
            neighbors_list.append(agent_info)

        return neighbors_list

    def compute_orca_planes(self, pref_velocity: np.ndarray, agent_info: Dict[str, Any]) -> List[Plane]:
        """Compute the ORCA constraints for one agent."""
        if not agent_info.get('neighbors'):
            return []

        orca_planes = []
        current_velocity = np.array(agent_info['agent']['velocity'])
        self_coords = np.array(agent_info['agent']['me_coords'])
        
        inv_time_horizon = 1.0 / self.settings.time_horizon

        for neighbor in agent_info['neighbors']:
            neighbor_coords = np.array(neighbor['agent_coords'])
            neighbor_velocity = np.array(neighbor['velocity'])

            relative_position = neighbor_coords - self_coords
            relative_velocity = current_velocity - neighbor_velocity
            dist_sq = np.dot(relative_position, relative_position)
            
            combined_radius = self.settings.radius * 2
            combined_radius_sq = combined_radius ** 2

            plane = self.Plane()
            u = np.zeros(2)

            # Agents are currently separated.
            if dist_sq > combined_radius_sq:
                w = relative_velocity - relative_position * inv_time_horizon
                w_length_sq = np.dot(w, w)
                dot_product = np.dot(w, relative_position)

                if dot_product < 0.0 and dot_product ** 2 > combined_radius_sq * w_length_sq:
                    w_length = math.sqrt(w_length_sq)
                    unit_w = w / w_length
                    plane.normal = np.array([unit_w[1], -unit_w[0]])
                    u = (combined_radius * inv_time_horizon - w_length) * unit_w
                else:
                    leg = math.sqrt(dist_sq - combined_radius_sq)
                    if self._cross(relative_position, w) > 0.0:
                        plane.normal = np.array([
                            relative_position[0] * leg - relative_position[1] * combined_radius,
                            relative_position[0] * combined_radius + relative_position[1] * leg
                        ]) / dist_sq
                    else:
                        plane.normal = -np.array([
                            relative_position[0] * leg + relative_position[1] * combined_radius,
                            -relative_position[0] * combined_radius + relative_position[1] * leg
                        ]) / dist_sq
                    
                    dot_product2 = np.dot(relative_velocity, plane.normal)
                    u = dot_product2 * plane.normal - relative_velocity

            # Agents are currently colliding.
            else:
                inv_time_step = 1.0 / self.settings.time_step
                w = relative_velocity - inv_time_step * relative_position
                w_length = np.linalg.norm(w)
                unit_w = w / w_length if w_length > 0 else np.zeros(2)
                
                plane.normal = np.array([unit_w[1], -unit_w[0]])
                u = (combined_radius * inv_time_step - w_length) * unit_w
            
            plane.point = current_velocity + 0.5 * u
            orca_planes.append(plane)
            
        return orca_planes

    def compute_new_velocity(self, pref_velocity: np.ndarray, orca_planes: List[Plane]) -> np.ndarray:
        """Solve for the optimal velocity under the supplied constraints."""

        if not orca_planes:
            pref_velocity_norm = np.linalg.norm(pref_velocity)
            if pref_velocity_norm > self.settings.max_speed:
                return (pref_velocity / pref_velocity_norm) * self.settings.max_speed
            return pref_velocity
        
        plane_fail, new_velocity = self._linear_program2(orca_planes, self.settings.max_speed, pref_velocity, False, np.zeros(2))

        if plane_fail < len(orca_planes):
            new_velocity = self._linear_program3(orca_planes, 0, plane_fail, self.settings.max_speed, new_velocity)
            
        return new_velocity


    def compute_new_velocity_beifen(self, pref_velocity: np.ndarray, agent_info: Dict[str, Any]) -> np.ndarray:
        """Compute constraints and solve for the optimal velocity."""
        orca_planes = self.compute_orca_planes(pref_velocity, agent_info)

        if not orca_planes:
            pref_velocity_norm = np.linalg.norm(pref_velocity)
            if pref_velocity_norm > self.settings.max_speed:
                return (pref_velocity / pref_velocity_norm) * self.settings.max_speed
            return pref_velocity
        
        plane_fail, new_velocity = self._linear_program2(orca_planes, self.settings.max_speed, pref_velocity, False, np.zeros(2))

        if plane_fail < len(orca_planes):
            new_velocity = self._linear_program3(orca_planes, 0, plane_fail, self.settings.max_speed, new_velocity)
            
        return new_velocity

    def is_velocity_in_orca_planes(self, velocity: np.ndarray, orca_planes: List['ORCA.Plane']) -> Tuple[bool, float]:
        """Return whether a velocity is feasible and its penetration depth."""
        if not orca_planes:
            return True, 0.0

        total_penetration_depth = 0.0
        is_compliant = True

        for plane in orca_planes:
            violation_dist = self._cross(plane.normal, plane.point - velocity)
            
            if violation_dist > 0.0:
                is_compliant = False
                norm_mag = np.linalg.norm(plane.normal)
                if norm_mag > RVO_EPSILON:
                    depth = violation_dist / norm_mag
                    total_penetration_depth += depth

        return is_compliant, total_penetration_depth

    @staticmethod
    def _cross(v1: np.ndarray, v2: np.ndarray) -> float:
        """Two-dimensional cross product."""
        return v1[0] * v2[1] - v1[1] * v2[0]

    def _linear_program1(self, planes: List[Plane], plane_no: int, radius: float, 
                         opt_velocity: np.ndarray, direction_opt: bool, result: np.ndarray) -> Tuple[bool, np.ndarray]:
        """Solve one ORCA linear-program constraint."""
        line_point = planes[plane_no].point
        line_normal = planes[plane_no].normal 

        dot_product = np.dot(line_point, line_normal)
        discriminant = dot_product**2 + radius**2 - np.dot(line_point, line_point)

        if discriminant < 0.0:
            return False, result

        sqrt_discriminant = math.sqrt(discriminant)
        t_left = -dot_product - sqrt_discriminant
        t_right = -dot_product + sqrt_discriminant

        for i in range(plane_no):
            denominator = self._cross(line_normal, planes[i].normal)
            numerator = self._cross(planes[i].normal, line_point - planes[i].point)

            if abs(denominator) <= RVO_EPSILON:
                if numerator < 0.0:
                    return False, result
                continue
            
            t = numerator / denominator
            if denominator >= 0.0:
                t_right = min(t_right, t)
            else:
                t_left = max(t_left, t)

            if t_left > t_right:
                return False, result

        if direction_opt:
            if np.dot(opt_velocity, line_normal) > 0.0:
                result = line_point + t_right * line_normal
            else:
                result = line_point + t_left * line_normal
        else:
            t = np.dot(line_normal, opt_velocity - line_point)
            if t < t_left:
                result = line_point + t_left * line_normal
            elif t > t_right:
                result = line_point + t_right * line_normal
            else:
                result = line_point + t * line_normal
                
        return True, result

    def _linear_program2(self, planes: List[Plane], radius: float, opt_velocity: np.ndarray, 
                         direction_opt: bool, result: np.ndarray) -> Tuple[int, np.ndarray]:
        """
        线性规划求解器2
        """
        if direction_opt:
            result = opt_velocity * radius
        elif np.dot(opt_velocity, opt_velocity) > radius**2:
            norm = np.linalg.norm(opt_velocity)
            result = (opt_velocity / norm) * radius if norm > 0 else np.zeros(2)
        else:
            result = opt_velocity

        for i in range(len(planes)):
            if self._cross(planes[i].normal, planes[i].point - result) > 0.0:
                temp_result = copy.copy(result)
                success, new_result = self._linear_program1(planes, i, radius, opt_velocity, direction_opt, result)
                if not success:
                    return i, temp_result
                result = new_result
        
        return len(planes), result

    def _linear_program3(self, planes: List[Plane], num_obst_lines: int, begin_line: int, 
                         radius: float, result: np.ndarray) -> np.ndarray:
        """
        线性规划求解器3
        """
        distance = 0.0

        for i in range(begin_line, len(planes)):
            if self._cross(planes[i].normal, planes[i].point - result) > distance:
                proj_planes = []
                for j in range(num_obst_lines, i):
                    plane = self.Plane()
                    determinant = self._cross(planes[i].normal, planes[j].normal)

                    if abs(determinant) <= RVO_EPSILON:
                        if np.dot(planes[i].normal, planes[j].normal) > 0.0:
                            continue
                        else:
                            plane.point = 0.5 * (planes[i].point + planes[j].point)
                    else:
                        plane.point = planes[i].point + (self._cross(planes[j].normal, planes[i].point - planes[j].point) / determinant) * planes[i].normal
                    
                    p_norm = planes[j].normal - planes[i].normal
                    norm_mag = np.linalg.norm(p_norm)
                    plane.normal = p_norm / norm_mag if norm_mag > RVO_EPSILON else np.zeros(2)
                    proj_planes.append(plane)
                
                temp_result = copy.copy(result)
                
                direction_vec = np.array([-planes[i].normal[1], planes[i].normal[0]])
                
                len_line, new_result = self._linear_program2(proj_planes, radius, direction_vec, True, result)
                
                if len_line < len(proj_planes):
                    result = temp_result
                else:
                    result = new_result

                distance = self._cross(planes[i].normal, planes[i].point - result)
        
        return result
