import torch
import numpy as np
from pathlib import Path
import platform
from ds_mrnav.policy.dual_stream_policy import DualStreamActorCritic
from math import pi, sin, cos, sqrt
import time 
import csv
import re
from datetime import datetime


def wilson_ci(k, n, z=1.96):
    if n <= 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * np.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return max(0.0, center - half), min(1.0, center + half)


def fmt_rate(k, n):
    rate = 0.0 if n <= 0 else k / n
    lo, hi = wilson_ci(k, n)
    return f"{rate:.1%} [{lo * 100:.1f}, {hi * 100:.1f}]"


def safe_name(name):
    return re.sub(r'[^A-Za-z0-9_.-]+', '_', str(name)).strip('_') or 'none'

class Evaluator:
    def __init__(self, env, num_episodes=100, max_ep_len=150, acceler_vel = 1.0, reset_mode=3, render=True, save=False, neighbor_region=4, neighbor_num=5, args=None, **kwargs):

        self.env = env
        self.num_episodes=num_episodes
        self.max_ep_len = max_ep_len
        self.acceler_vel = acceler_vel
        self.reset_mode = reset_mode
        self.render=render
        self.save=save
        self.robot_number = self.env.navigation_env.robot_number
        self.step_time = self.env.navigation_env.step_time

        self.inf_print = kwargs.get('inf_print', True)
        self.std_factor = kwargs.get('std_factor', 0.001)
        self.show_traj = kwargs.get('show_traj', False)
        self.traj_type = ''
        self.figure_format = kwargs.get('figure_format', 'png')

        self.nr = neighbor_region
        self.nm = neighbor_num
        self.args = args

    def policy_test(self, policy_type='drl', policy_path=None, policy_name='policy', result_path=None, result_name='summary.txt', figure_save_path=None, ani_save_path=None, policy_dict=False, once=False, map_file=None, stable_output_names=False):
        
        if policy_type == 'drl':
            model_action = self.load_policy(policy_path, self.std_factor, policy_dict=policy_dict)

        configured_map = getattr(self.env.navigation_env, 'world_map', None)
        map_info = str(map_file or configured_map or "None")
        seed = getattr(self.args, 'seed', '')
        result_dir = Path(result_path or '.')
        result_dir.mkdir(parents=True, exist_ok=True)
        raw_log_dir = result_dir if stable_output_names else result_dir / 'raw_logs'
        raw_log_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        raw_prefix = f"{safe_name(policy_name)}_{safe_name(map_info)}_{timestamp}"
        episode_csv_path = raw_log_dir / ('episode.csv' if stable_output_names else f"{raw_prefix}_episode.csv")
        robot_csv_path = raw_log_dir / ('robot.csv' if stable_output_names else f"{raw_prefix}_robot.csv")

        reset_kwargs = {'mode': self.reset_mode}
        if map_file:
            reset_kwargs['map_file_to_load'] = map_file
        obs_dict_list = self.env.reset(**reset_kwargs)
        
        if map_info != "None" and self.inf_print:
            print(f"Policy Test: 已加载地图 {map_info}")

        r, d, ep_ret, ep_len, n = 0, False, 0, 0, 0
        ep_ret_list, speed_list, mean_speed_list, ep_len_list = [], [], [], []

        jitter_list = []
        pr_list = []
        episode_records = []
        robot_records = []
        
        total_jitter = np.zeros(self.robot_number) 
        max_step_jitter = np.zeros(self.robot_number)
        last_radian = None 
        robot_done = np.zeros(self.robot_number, dtype=bool)
        robot_success = np.zeros(self.robot_number, dtype=bool)
        robot_collision = np.zeros(self.robot_number, dtype=bool)
        robot_timeout = np.zeros(self.robot_number, dtype=bool)
        robot_time_to_goal = np.full(self.robot_number, np.nan)
        robot_speed_sum = np.zeros(self.robot_number)
        robot_speed_count = np.zeros(self.robot_number)
        robot_active_steps = np.zeros(self.robot_number)

        init_pos_list = np.array([r.state[0:2] for r in self.env.navigation_env.robot_list]).reshape(self.robot_number, 2)
        goal_pos_list = np.array([r.goal[0:2] for r in self.env.navigation_env.robot_list]).reshape(self.robot_number, 2)
        straight_dist_list = np.linalg.norm(goal_pos_list - init_pos_list, axis=1) + 1e-6
        travel_dist_list = np.zeros(self.robot_number)
        last_pos_list = init_pos_list.copy()

        print('Policy Test Start !')

        figure_id = 0
        while n < self.num_episodes:
            if self.render or self.save:
                self.env.render(save=self.save, path=figure_save_path, i = figure_id, show_traj=self.show_traj, traj_type=self.traj_type)
            
            if policy_type == 'drl': 
                abs_action_list =[]
                danger_vector_list = [] 

                current_radians = np.array([o['state'][4] for o in obs_dict_list])
                active_before_step = ~robot_done
                
                if last_radian is not None:
                    delta = np.abs(current_radians - last_radian)
                    delta = np.where(delta > np.pi, 2*np.pi - delta, delta)
                    total_jitter[active_before_step] += delta[active_before_step]
                    max_step_jitter[active_before_step] = np.maximum(
                        max_step_jitter[active_before_step],
                        delta[active_before_step]
                    )
                
                last_radian = current_radians

                for i in range(self.robot_number):
                    if robot_done[i]:
                        danger_vector_list.append(np.ones(32, dtype=np.float32))
                        abs_action_list.append(np.zeros(2, dtype=np.float32))
                        continue

                    a_inc, danger_vector = model_action(obs_dict_list[i])
                    a_inc = np.round(a_inc, 2)
                    danger_vector_list.append(danger_vector)

                    cur_vel = self.env.navigation_env.robot_list[i].vel_omni
                    abs_action = self.acceler_vel * a_inc + np.squeeze(cur_vel)
                    abs_action_list.append(abs_action)

            next_obs_dict_list, r, d, info = self.env.step(abs_action_list, danger_vectors=danger_vector_list, vel_type = 'omni')
            
            curr_pos_list = np.array([r.state[0:2] for r in self.env.navigation_env.robot_list]).reshape(self.robot_number, 2)
            step_dist = np.linalg.norm(curr_pos_list - last_pos_list, axis=1)
            travel_dist_list[active_before_step] += step_dist[active_before_step]
            last_pos_list = curr_pos_list.copy()

            obs_dict_list = next_obs_dict_list

            robot_speed_list = [np.linalg.norm(robot.vel_omni) for robot in self.env.navigation_env.robot_list]
            robot_speed_arr = np.asarray(robot_speed_list, dtype=np.float32)
            robot_speed_sum[active_before_step] += robot_speed_arr[active_before_step]
            robot_speed_count[active_before_step] += 1
            robot_active_steps[active_before_step] += 1
            avg_speed = np.average(robot_speed_list)
            speed_list.append(avg_speed)

            ep_ret += r[0]
            ep_len += 1
            figure_id += 1

            d_arr = np.asarray(d, dtype=bool)
            info_arr = np.asarray(info, dtype=bool)
            new_collisions = d_arr & ~robot_done
            new_successes = info_arr & ~robot_done & ~new_collisions
            robot_collision[new_collisions] = True
            robot_success[new_successes] = True
            robot_time_to_goal[new_successes] = ep_len * self.step_time
            robot_done |= new_collisions | new_successes

            if ep_len == self.max_ep_len:
                remaining = ~robot_done
                robot_timeout[remaining] = True
                robot_done[remaining] = True

            if np.all(robot_done):
                episode_success = bool(np.all(robot_success))
                episode_collision = bool(np.any(robot_collision))
                episode_timeout = bool((not episode_success) and (not episode_collision) and np.any(robot_timeout))

                robot_jitter_mean = np.divide(
                    total_jitter,
                    np.maximum(robot_active_steps, 1),
                    out=np.zeros_like(total_jitter),
                    where=np.maximum(robot_active_steps, 1) > 0
                ) * 180 / np.pi
                robot_jitter_max = max_step_jitter * 180 / np.pi
                avg_jitter_per_robot_deg = float(np.mean(robot_jitter_mean))
                max_jitter_per_robot_deg = float(np.max(robot_jitter_max))
                jitter_list.append(avg_jitter_per_robot_deg)

                speed = np.mean(speed_list)
                figure_id = 0
                path_ratios = travel_dist_list / straight_dist_list
                avg_pr = float(np.mean(path_ratios))
                if episode_success:
                    ep_len_list.append(ep_len)
                    pr_list.append(avg_pr)

                    if self.inf_print: print('Successful, Episode %d \t EpRet %.3f \t EpLen %d \t EpSpeed  %.3f \t PR %.3f'%(n, ep_ret, ep_len, speed, avg_pr))
                else:
                    if self.inf_print: print('Fail, Episode %d \t EpRet %.3f \t EpLen %d \t EpSpeed  %.3f'%(n, ep_ret, ep_len, speed))

                episode_records.append({
                    'policy_name': policy_name,
                    'map_name': map_info,
                    'seed': seed,
                    'episode_id': n,
                    'N': self.robot_number,
                    'episode_success': int(episode_success),
                    'episode_collision': int(episode_collision),
                    'episode_timeout': int(episode_timeout),
                    'episode_length': ep_len,
                    'episode_avg_speed': float(speed),
                    'episode_mean_jitter': avg_jitter_per_robot_deg,
                    'episode_max_jitter': max_jitter_per_robot_deg,
                    'episode_mean_PR': avg_pr,
                })

                robot_avg_speed = np.divide(
                    robot_speed_sum,
                    np.maximum(robot_speed_count, 1),
                    out=np.zeros_like(robot_speed_sum),
                    where=np.maximum(robot_speed_count, 1) > 0
                )
                for robot_id in range(self.robot_number):
                    robot_records.append({
                        'policy_name': policy_name,
                        'map_name': map_info,
                        'seed': seed,
                        'episode_id': n,
                        'robot_id': robot_id,
                        'robot_success': int(robot_success[robot_id]),
                        'robot_collision': int(robot_collision[robot_id]),
                        'robot_timeout': int(robot_timeout[robot_id]),
                        'robot_time_to_goal': '' if np.isnan(robot_time_to_goal[robot_id]) else float(robot_time_to_goal[robot_id]),
                        'robot_path_length': float(travel_dist_list[robot_id]),
                        'robot_straight_length': float(straight_dist_list[robot_id]),
                        'robot_PR': float(path_ratios[robot_id]),
                        'robot_avg_speed': float(robot_avg_speed[robot_id]),
                        'robot_jitter_mean': float(robot_jitter_mean[robot_id]),
                        'robot_jitter_max': float(robot_jitter_max[robot_id]),
                    })
    
                ep_ret_list.append(ep_ret)
                mean_speed_list.append(speed)
                speed_list = []

                obs_dict_list = self.env.reset(mode=self.reset_mode)
                
                total_jitter = np.zeros(self.robot_number) 
                max_step_jitter = np.zeros(self.robot_number)
                last_radian = None 
                robot_done = np.zeros(self.robot_number, dtype=bool)
                robot_success = np.zeros(self.robot_number, dtype=bool)
                robot_collision = np.zeros(self.robot_number, dtype=bool)
                robot_timeout = np.zeros(self.robot_number, dtype=bool)
                robot_time_to_goal = np.full(self.robot_number, np.nan)
                robot_speed_sum = np.zeros(self.robot_number)
                robot_speed_count = np.zeros(self.robot_number)
                robot_active_steps = np.zeros(self.robot_number)

                init_pos_list = np.array([r.state[0:2] for r in self.env.navigation_env.robot_list]).reshape(self.robot_number, 2)
                goal_pos_list = np.array([r.goal[0:2] for r in self.env.navigation_env.robot_list]).reshape(self.robot_number, 2)
                straight_dist_list = np.linalg.norm(goal_pos_list - init_pos_list, axis=1) + 1e-6
                travel_dist_list = np.zeros(self.robot_number)
                last_pos_list = init_pos_list.copy()

                r, d, ep_ret, ep_len = 0, False, 0, 0

                n += 1

                if episode_success:
                    if once:
                        self.env.navigation_env.world_plot.save_gif_figure(figure_save_path, 0, format='eps')
                        break
                        
                    if self.save:
                        self.env.navigation_env.save_ani(figure_save_path, ani_save_path, ani_name=policy_name)
                        break

        mean_len = 0 if len(ep_len_list) == 0 else np.round(np.mean(ep_len_list), 3)
        std_len = 0 if len(ep_len_list) == 0 else np.round(np.std(ep_len_list), 3)

        average_speed = np.round(np.mean(mean_speed_list), 3)
        std_speed = np.round(np.std(mean_speed_list), 3)

        mean_jitter_deg = np.mean(jitter_list) if jitter_list else 0.0
        std_jitter_deg = np.std(jitter_list) if jitter_list else 0.0
        max_jitter_deg = np.max(jitter_list) if jitter_list else 0.0

        mean_pr = np.mean(pr_list) if pr_list else 0.0
        std_pr = np.std(pr_list) if pr_list else 0.0

        episode_total = len(episode_records)
        robot_total = len(robot_records)
        episode_success_count = sum(row['episode_success'] for row in episode_records)
        episode_collision_count = sum(row['episode_collision'] for row in episode_records)
        episode_timeout_count = sum(row['episode_timeout'] for row in episode_records)
        robot_success_count = sum(row['robot_success'] for row in robot_records)
        robot_collision_count = sum(row['robot_collision'] for row in robot_records)
        robot_timeout_count = sum(row['robot_timeout'] for row in robot_records)

        if episode_records:
            with open(episode_csv_path, 'w', newline='') as f_ep:
                writer = csv.DictWriter(f_ep, fieldnames=list(episode_records[0].keys()))
                writer.writeheader()
                writer.writerows(episode_records)
        if robot_records:
            with open(robot_csv_path, 'w', newline='') as f_robot:
                writer = csv.DictWriter(f_robot, fieldnames=list(robot_records[0].keys()))
                writer.writeheader()
                writer.writerows(robot_records)

        episode_csv_display = episode_csv_path.relative_to(result_dir)
        robot_csv_display = robot_csv_path.relative_to(result_dir)
        output_str = (
            f"policy_name: {policy_name} map: {map_info} "
            f"episodes: {episode_total} robots per episode: {self.robot_number} "
            f"Episode SR: {fmt_rate(episode_success_count, episode_total)} "
            f"Robot SR: {fmt_rate(robot_success_count, robot_total)} "
            f"Episode CR: {fmt_rate(episode_collision_count, episode_total)} "
            f"Episode TR: {fmt_rate(episode_timeout_count, episode_total)} "
            f"Robot CR: {fmt_rate(robot_collision_count, robot_total)} "
            f"Robot TR: {fmt_rate(robot_timeout_count, robot_total)} "
            f"EpLen: {mean_len} ± {std_len} "
            f"Speed: {average_speed} ± {std_speed} "
            f"PR: {mean_pr:.3f} ± {std_pr:.3f} "
            f"Jitter: {mean_jitter_deg:.3f} ± {std_jitter_deg:.3f} deg "
            f"Max Jitter: {max_jitter_deg:.3f} deg "
            f"raw_episode_csv: {episode_csv_display} raw_robot_csv: {robot_csv_display}"
        )

        summary_path = result_dir / str(result_name).lstrip('/\\')
        write_mode = 'w' if stable_output_names else 'a'
        with open(summary_path, write_mode) as summary_file:
            print(output_str, file=summary_file)

        print(output_str)
        return output_str


    def load_policy(self, filename, std_factor=1, policy_dict=False):

        if policy_dict == True:
            model = DualStreamActorCritic(self.env.observation_space, self.env.action_space, self.args)
        
            device = torch.device('cuda' if getattr(self.args, 'use_gpu', False) else 'cpu')
            check_point = torch.load(filename, map_location=device, weights_only=True)
            
            loaded_state_dict = check_point['model_state']
            clean_state_dict = {k: v for k, v in loaded_state_dict.items() if 'resmodel' not in k}
            model.load_state_dict(clean_state_dict, strict=False)
            print(f"已加载测试模型 {filename}，并跳过冻结的 Risk Encoder 参数。")
            
            model.eval()

        else:
            model = torch.load(filename)
            model.eval()

        def get_action(obs_dict):
            with torch.no_grad():
                action, _, _, danger_vector, _, _, _ = model.step(obs_dict, std_factor)
            return action, danger_vector

        return get_action
    
    def dis(self, p1, p2):
        return sqrt( (p2.py - p1.py)**2 + (p2.px - p1.px)**2 )
