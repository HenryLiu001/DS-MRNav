import numpy as np
import torch
from torch.optim import Adam
import scipy
import scipy.signal
import time
import os
import random
from ds_mrnav.policy_test.evaluator import Evaluator
import threading

def add_debug_value(stats, key, value):
    try:
        arr = np.asarray(value, dtype=np.float32).reshape(-1)
    except (TypeError, ValueError):
        return
    if arr.size == 0:
        return
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return
    stats.setdefault(key, []).extend(finite.tolist())

def summarize_debug_values(values):
    arr = np.asarray(values, dtype=np.float32)
    if arr.size == 0:
        return "n=0"
    return (
        f"n={arr.size} mean={np.mean(arr):.4f} std={np.std(arr):.4f} "
        f"min={np.min(arr):.4f} max={np.max(arr):.4f}"
    )

def combined_shape(length, shape=None):
    if shape is None:
        return (length,)
    return (length, shape) if np.isscalar(shape) else (length, *shape)

def discount_cumsum(x, discount):
    """
    magic from rllab for computing discounted cumulative sums of vectors.

    input: 
        vector x, 
        [x0, 
         x1, 
         x2]

    output:
        [x0 + discount * x1 + discount^2 * x2,  
         x1 + discount * x2,
         x2]
    """
    return scipy.signal.lfilter([1], [1, float(-discount)], x[::-1], axis=0)[::-1]


class RolloutBuffer:
    def __init__(self, obs_space, act_dim, size, gamma=0.99, lam=0.95):

        # Store vector state and local map separately for Dict observations.
        self.obs_state_buf = [0] * size
        self.obs_fm_buf = [0] * size
        
        self.act_buf = np.zeros(combined_shape(size, act_dim), dtype=np.float32)
        self.adv_buf = np.zeros(size, dtype=np.float32)
        self.rew_buf = np.zeros(size, dtype=np.float32)
        self.ret_buf = np.zeros(size, dtype=np.float32)
        self.val_buf = np.zeros(size, dtype=np.float32)
        self.logp_buf = np.zeros(size, dtype=np.float32)
        self.valid_buf = np.zeros(size, dtype=np.float32)
        self.gamma, self.lam = gamma, lam
        self.ptr, self.path_start_idx, self.max_size = 0, 0, size
        
    def store(self, obs_dict, act, rew, val, logp):
        assert self.ptr < self.max_size
        self.obs_state_buf[self.ptr] = obs_dict['state'].copy()
        self.obs_fm_buf[self.ptr] = obs_dict['front_map'].copy()
        
        self.act_buf[self.ptr] = act
        self.rew_buf[self.ptr] = rew
        self.val_buf[self.ptr] = val
        self.logp_buf[self.ptr] = logp
        self.valid_buf[self.ptr] = 1.0
        self.ptr += 1

    def finish_path(self, last_val=0):
        if self.ptr == self.path_start_idx:
            return

        path_slice = slice(self.path_start_idx, self.ptr)
        rews = np.append(self.rew_buf[path_slice], last_val)
        vals = np.append(self.val_buf[path_slice], last_val)
        
        deltas = rews[:-1] + self.gamma * vals[1:] - vals[:-1]
        self.adv_buf[path_slice] = discount_cumsum(deltas, self.gamma * self.lam)
        
        self.ret_buf[path_slice] = discount_cumsum(rews, self.gamma)[:-1]        
        self.path_start_idx = self.ptr

    def get(self):     
        assert self.ptr == self.max_size
        self.ptr, self.path_start_idx = 0, 0

        act_ten = torch.as_tensor(self.act_buf, dtype=torch.float32)
        ret_ten = torch.as_tensor(self.ret_buf, dtype=torch.float32)
        adv_ten = torch.as_tensor(self.adv_buf, dtype=torch.float32)
        logp_ten = torch.as_tensor(self.logp_buf, dtype=torch.float32)
        mask_ten = torch.as_tensor(self.valid_buf, dtype=torch.float32)
        
        obs_tensor_list = list(map(lambda o: torch.as_tensor(o, dtype=torch.float32), self.obs_state_buf))
        front_map_tensor_list = list(map(lambda fm: torch.as_tensor(fm, dtype=torch.float32), self.obs_fm_buf))

        obs_dict = {'state': obs_tensor_list, 'front_map': front_map_tensor_list}

        data = dict(obs=obs_dict, act=act_ten, ret=ret_ten,
                    adv=adv_ten, logp=logp_ten, mask=mask_ten)

        return data

    def complete(self):
        self.ptr, self.path_start_idx = 0, 0
        self.valid_buf.fill(0.0)

class PPOTrainer:
    def __init__(self, env, ac_policy, test_env, config):

        torch.manual_seed(config.seed)
        torch.cuda.manual_seed(config.seed) 
        np.random.seed(config.seed)

        self.env = env
        self.ac = ac_policy
        self.con_train=config.con_train
        self.robot_num = env.navigation_env.robot_number
        self.reset_mode = config.reset_mode

        self.obs_space = env.observation_space
        self.act_dim = env.action_space.shape

        self.pi_optimizer = Adam(
            filter(lambda p: p.requires_grad, self.ac.pi.parameters()), 
            lr=config.pi_lr
        )
        self.vf_optimizer = Adam(
            filter(lambda p: p.requires_grad, self.ac.v.parameters()), 
            lr=config.vf_lr
        )

        self.rnn_mode = getattr(config, 'rnn_mode', 'biGRU')

        if config.con_train:
            map_location = None if config.use_gpu else torch.device('cpu')
            check_point = torch.load(config.load_fname, map_location=map_location)
            
            loaded_state_dict = check_point['model_state']
            clean_state_dict = {k: v for k, v in loaded_state_dict.items() if 'resmodel' not in k}
            self.ac.load_state_dict(clean_state_dict, strict=False)
            print(f"已从 {config.load_fname} 加载 RL 模型，并跳过冻结的 Risk Encoder 参数。")

            self.ac.train()
            self.ac.pi.rnn_reader.resmodel.eval()
            self.ac.v.rnn_reader.resmodel.eval()


        self.epoch = config.train_epoch
        self.max_ep_len = config.max_ep_len
        self.steps_per_epoch = config.steps_per_epoch
        
        self.buf_list = [RolloutBuffer(self.obs_space, self.act_dim, config.steps_per_epoch, config.gamma, config.lam) for i in range(self.robot_num)]

        self.clip_ratio = config.clip_ratio
        self.train_pi_iters = config.train_pi_iters
        self.train_v_iters = config.train_v_iters
        self.target_kl = config.target_kl    
        self.max_grad_norm = 0.5
        self.train_std_factor = getattr(config, 'train_std_factor', 1.0)
        self.use_feature_reg_loss = getattr(config, 'use_feature_reg_loss', False)
        self.feature_reg_coef = getattr(config, 'feature_reg_coef', 0.01)
        self.ent_coef = getattr(config, 'ent_coef', 0.0)
        self.dynamic_obs_type = getattr(config, 'dynamic_obs_type', 'orca_hp')

        self.render = config.render
        self.render_freq = config.render_freq

        self.save_freq = config.save_freq
        self.save_path = config.save_path
        self.figure_save_path = config.figure_save_path
        self.save_name = config.save_name
        self.save_figure = config.save_figure
        self.use_gpu = config.use_gpu

        self.save_result = config.save_result
        self.counter = config.counter
        self.pt = Evaluator(test_env, reset_mode=config.reset_mode, inf_print=False, render=False, args=config)
        if self.use_gpu:
            torch.cuda.synchronize()

        self.lr_decay_epoch = config.lr_decay_epoch
        self.max_update_num = config.max_update_num
        
        self.predefined_map_paths = config.predefined_map_paths
        self.map_idx_counter = 0
        self.current_map_file = None
        self.use_map_switching = getattr(config, 'use_map_switching', False)
        self.map_switch_freq = getattr(config, 'map_switch_freq', 50)
        self.map_switch_phase_epoch = getattr(config, 'map_switch_phase_epoch', 400)
        self.trained_map_file = None

        self.debug_log = getattr(config, 'debug_log', True)
        self.debug_print = getattr(config, 'debug_print', True)
        self.debug_log_to_file = getattr(config, 'debug_log_to_file', True)
        self.debug_log_freq = max(1, int(getattr(config, 'debug_log_freq', 1)))
        self.debug_log_path = os.path.join(self.save_path, f"{self.save_name}_debug_log.txt")


        self.mpi = config.mpi

        if self.mpi:
            from mpi4py import MPI
            self.comm = MPI.COMM_WORLD
            self.rank = self.comm.Get_rank()
        
        self.max_mean_reward = -float('inf')


    def training_loop(self):

        map_to_load = None
        self.trained_map_file = self.current_map_file
        obs_dict_list = self.env.reset(mode=self.reset_mode, map_file_to_load=map_to_load)

        ep_ret_list = [0] * self.robot_num
        ep_len_list = [0] * self.robot_num
        ep_ret_list_mean = [[] for i in range(self.robot_num)]

        for epoch in range(self.epoch + 1):
            start_time = time.time()
            print('current epoch', epoch)
            collect_debug = self.debug_log and (epoch % self.debug_log_freq == 0)
            epoch_stats = {} if collect_debug else None
            epoch_events = dict(
                active_samples=0,
                collisions=0,
                arrivals=0,
                timeouts=0,
                epoch_cutoffs=0,
                terminal_resets=0,
                map_file=self.current_map_file if self.current_map_file is not None else 'default',
                dynamic_obs_type=self.dynamic_obs_type,
                rnn_mode=self.rnn_mode,
            ) if collect_debug else None

            if self.mpi:
                state_dict = self.comm.bcast(self.ac.state_dict(), root=0)
                self.ac.load_state_dict(state_dict)

            for t in range(self.steps_per_epoch):

                if self.render and (epoch % self.render_freq == 0 or epoch == self.epoch):
                    self.env.render(save=self.save_figure, path=self.figure_save_path, i = t )

                obs_batch_dict = {
                    'state': [torch.as_tensor(obs_dict['state'], dtype=torch.float32) for obs_dict in obs_dict_list],
                    'front_map': [torch.as_tensor(obs_dict['front_map'], dtype=torch.float32) for obs_dict in obs_dict_list],
                }
                if collect_debug:
                    a_batch, v_batch, logp_batch, danger_batch, _, _, _, policy_debug = self.ac.step(
                        obs_batch_dict, std_factor=self.train_std_factor, return_debug=True
                    )
                    for key, value in policy_debug.items():
                        add_debug_value(epoch_stats, key, value)
                else:
                    a_batch, v_batch, logp_batch, danger_batch, _, _, _ = self.ac.step(
                        obs_batch_dict, std_factor=self.train_std_factor
                    )
                a_batch = np.round(np.asarray(a_batch, dtype=np.float32), 2)
                v_batch = np.asarray(v_batch, dtype=np.float32).reshape(-1)
                logp_batch = np.asarray(logp_batch, dtype=np.float32).reshape(-1)
                danger_batch = np.asarray(danger_batch, dtype=np.float32)

                a_list, v_list, logp_list, abs_action_list, danger_vector_list = [], [], [], [], []
                for i in range(self.robot_num):
                    a_inc = a_batch[i]
                    cur_vel = np.squeeze(self.env.navigation_env.robot_list[i].vel_omni)
                    abs_action = np.round(self.env.navigation_env.acceler * a_inc + cur_vel, 2)

                    a_list.append(a_inc)
                    v_list.append(float(v_batch[i]))
                    logp_list.append(float(logp_batch[i]))
                    danger_vector_list.append(danger_batch[i])
                    abs_action_list.append(abs_action)

                if collect_debug:
                    add_debug_value(epoch_stats, 'action_inc_norm', np.linalg.norm(a_batch, axis=1))
                    add_debug_value(epoch_stats, 'abs_speed', [np.linalg.norm(a) for a in abs_action_list])
                    add_debug_value(epoch_stats, 'value_pred', v_batch)
                    add_debug_value(epoch_stats, 'logp', logp_batch)
                    epoch_events['active_samples'] += self.robot_num

                next_obs_dict_list, reward_list, done_list, info_list = self.env.step(abs_action_list, danger_vectors=danger_vector_list, vel_type = 'omni')

                if collect_debug:
                    for reward_debug in getattr(self.env.navigation_env, 'last_reward_debug', []):
                        for key, value in reward_debug.items():
                            add_debug_value(epoch_stats, key, value)
                    epoch_events['collisions'] += int(np.sum(done_list))
                    epoch_events['arrivals'] += int(np.sum(info_list))

                for i in range(self.robot_num):
                    self.buf_list[i].store(obs_dict_list[i], a_list[i], reward_list[i], v_list[i], logp_list[i])
                    ep_ret_list[i] += reward_list[i]
                    ep_len_list[i] += 1

                epoch_ended = t == self.steps_per_epoch-1
                arrive_all = min(info_list) == True
                terminal = max(done_list) == True or max(ep_len_list) > self.max_ep_len
                if collect_debug and epoch_ended:
                    epoch_events['epoch_cutoffs'] += self.robot_num

                if epoch_ended or arrive_all:
                    
                    map_to_load = None
                    self.trained_map_file = self.current_map_file

                    if self.use_map_switching and epoch_ended and epoch > 0 \
                            and self.map_switch_freq > 0 \
                            and (epoch % self.map_switch_freq == 0) \
                            and self.predefined_map_paths:
                        num_maps = len(self.predefined_map_paths)
                        if epoch < self.map_switch_phase_epoch:
                            # Early training emphasizes simpler maps.
                            if num_maps == 5:
                                weights = [0.20, 0.25, 0.25, 0.15, 0.15]
                            elif num_maps == 7:
                                weights = [0.2, 0.2, 0.2, 0.066, 0.067, 0.067, 0.2]
                            else:
                                weights = [1.0 / num_maps] * num_maps
                        else:
                            # Later training emphasizes harder maps.
                            if num_maps == 5:
                                weights = [0.05, 0.10, 0.20, 0.30, 0.35]
                            elif num_maps == 7:
                                weights = [0.1, 0.1, 0.1, 0.2, 0.2, 0.2, 0.1]
                            else:
                                weights = [1.0 / num_maps] * num_maps
                        map_to_load = random.choices(self.predefined_map_paths, weights=weights, k=1)[0]
                        if map_to_load == self.current_map_file:
                            map_to_load = None
                        else:
                            self.current_map_file = map_to_load
                            switch_line = (
                                f"[Map Switch] Epoch {epoch}: "
                                f"{self.trained_map_file if self.trained_map_file is not None else 'default'} -> {map_to_load}"
                            )
                            print(switch_line)
                            if self.debug_log and self.debug_log_to_file:
                                os.makedirs(self.save_path, exist_ok=True)
                                with open(self.debug_log_path, 'a') as f:
                                    f.write(switch_line + '\n')

                    for i in range(self.robot_num):
                        if arrive_all:
                            ep_ret_list_mean[i].append(ep_ret_list[i])
                        ep_ret_list[i] = 0
                        ep_len_list[i] = 0
                        self.buf_list[i].finish_path(0)

                    obs_dict_list = self.env.reset(
                        mode=self.reset_mode,
                        map_file_to_load=map_to_load
                    )

                elif terminal:
                    if collect_debug:
                        epoch_events['timeouts'] += int(np.sum(np.asarray(ep_len_list) > self.max_ep_len))
                    for i in range(self.robot_num):
                        self.buf_list[i].finish_path(0)

                    for i in range(self.robot_num):
                        if done_list[i] or ep_len_list[i] > self.max_ep_len:
                            if collect_debug:
                                epoch_events['terminal_resets'] += 1
                            self.env.reset_one(i)
                            ep_ret_list_mean[i].append(ep_ret_list[i])
                            ep_ret_list[i] = 0
                            ep_len_list[i]= 0
                    
                    obs_dict_list = self.env.navigation_env.env_observation()
                else:
                    obs_dict_list = next_obs_dict_list[:]


            if (epoch % self.save_freq == 0) or (epoch == self.epoch):
                self.save_model(epoch) 

                if self.save_result and epoch != 0:
                    policy_model = self.save_path + self.save_name+'_check_point_'+str(epoch)+'.pt'
                    result_path = self.save_path
                    policy_name = self.save_name+'_'+str(epoch)
                    
                    thread = threading.Thread(
                        target=self.pt.policy_test, 
                        kwargs={
                            'policy_type': 'drl',
                            'policy_path': policy_model,
                            'policy_name': policy_name,
                            'result_path': result_path,
                            'result_name': '/results.txt',
                            'map_file': self.trained_map_file,
                            'policy_dict': True
                        }
                    )
                    thread.start()

            mean = [round(np.mean(r), 2) if r else 0 for r in ep_ret_list_mean]               
            max_ret = [round(np.max(r), 2) if r else 0 for r in ep_ret_list_mean]   
            min_ret = [round(np.min(r), 2) if r else 0 for r in ep_ret_list_mean]   
            print('The reward in this epoch: ', 'min', min_ret, 'mean', mean, 'max', max_ret)
            
            current_epoch_avg = np.mean(mean)
            
            if current_epoch_avg > self.max_mean_reward:
                print(f"  >>> 发现新最优模型！当前平均奖励: {current_epoch_avg:.2f} (旧最佳: {self.max_mean_reward:.2f})")
                print("  >>> 正在保存 best model ...")
                self.max_mean_reward = current_epoch_avg
                self.save_model('best')
            
            ep_ret_list_mean = [[] for i in range(self.robot_num)]

            update_start_time = time.perf_counter()
            data_list = [buf.get() for buf in self.buf_list]
            update_stats = None
            if self.mpi:
                rank_data_list = self.comm.gather(data_list, root=0)
                if self.rank == 0:
                    merged_data_list = [data for rank_item in rank_data_list for data in rank_item]
                    update_stats = self.update(merged_data_list)
            else:
                update_stats = self.update(data_list)

            if collect_debug and update_stats:
                for key, value in update_stats.items():
                    add_debug_value(epoch_stats, f'update_{key}', value)

            if (not self.mpi) or self.rank == 0:
                print(f"cost: {time.perf_counter() - update_start_time:.6f}s")
                if collect_debug:
                    self._emit_epoch_debug(epoch, epoch_stats, epoch_events)
    
            if self.mpi:
                if self.rank == 0:
                    time_cost = time.time()-start_time 
                    print('time cost in one epoch', time_cost, 'estimated remain time', time_cost*(self.epoch-epoch)/3600, 'hours' )
            else:
                time_cost = time.time()-start_time 
                print('time cost in one epoch', time_cost, 'estimated remain time', time_cost*(self.epoch-epoch)/3600, 'hours' )

    def _emit_epoch_debug(self, epoch, stats, events):
        lines = [
            (
                f"[debug][epoch {epoch}] events "
                f"active_samples={events['active_samples']} "
                f"collisions={events['collisions']} "
                f"arrivals={events['arrivals']} "
                f"timeouts={events['timeouts']} "
                f"epoch_cutoffs={events['epoch_cutoffs']} "
                f"terminal_resets={events['terminal_resets']} "
                f"map_file={events.get('map_file', 'default')} "
                f"dynamic_obs_type={events.get('dynamic_obs_type', 'orca_hp')} "
                f"rnn_mode={events.get('rnn_mode', 'biGRU')}"
            )
        ]
        groups = {
            'reward': [
                'total_reward', 'shaping_reward', 'move_reward',
                'raw_orca_reward', 'raw_danger_reward',
                'raw_dynamic_close_penalty',
                'collision_reward', 'arrival_reward',
            ],
            'static_safety': [
                'danger_min', 'danger_mean', 'danger_top3_mean',
                'danger_warn_count', 'danger_critical_count',
                'danger_base_penalty', 'danger_proj_penalty',
                'danger_topk_active_count', 'repulsion_norm',
            ],
            'dynamic_safety': [
                'neighbor_count', 'neighbor_min_dist',
                'dynamic_min_clearance', 'dynamic_max_closing_speed',
                'dynamic_min_ttc', 'orca_penetration', 'orca_des_vel_error',
            ],
            'dynamic_penalty': [
                'raw_dynamic_close_penalty',
                'dynamic_clearance_penalty',
                'dynamic_ttc_penalty',
            ],
            'events': ['collision', 'arrival'],
            'action': ['action_inc_norm', 'abs_speed', 'value_pred', 'logp'],
            'policy_branch': [
                'dynamic_head_abs', 'static_head_abs', 'fusion_mean_abs',
                'static_dynamic_abs_ratio',
                'cnn_feature_abs', 'hnv_abs', 'log_std_mean',
            ],
            'update': [
                'update_pi_steps', 'update_vf_steps', 'update_kl',
                'update_entropy', 'update_clip_frac', 'update_feature_reg',
                'update_loss_pi', 'update_loss_v',
            ],
        }

        for group_name, keys in groups.items():
            present = [key for key in keys if key in stats and stats[key]]
            if not present:
                continue
            lines.append(f"[debug][epoch {epoch}] {group_name}")
            for key in present:
                lines.append(f"  {key}: {summarize_debug_values(stats[key])}")

        if self.debug_print:
            for line in lines:
                print(line)

        if self.debug_log_to_file:
            os.makedirs(self.save_path, exist_ok=True)
            with open(self.debug_log_path, 'a') as f:
                for line in lines:
                    f.write(line + '\n')

    def _value_batch(self, obs_dict_list):
        obs_batch_dict = {
            'state': [torch.as_tensor(obs_dict['state'], dtype=torch.float32) for obs_dict in obs_dict_list],
            'front_map': [torch.as_tensor(obs_dict['front_map'], dtype=torch.float32) for obs_dict in obs_dict_list],
        }
        with torch.no_grad():
            values, _, _, _, _ = self.ac.v(obs_batch_dict)
            if self.use_gpu:
                values = values.cpu()
        return np.asarray(values.numpy(), dtype=np.float32).reshape(-1)

    @staticmethod
    def _concat_data_list(data_list):
        data_list = [data for data in data_list if float(data['mask'].sum()) > 0.0]
        if not data_list:
            return None

        obs_state, front_map = [], []
        for data in data_list:
            obs_state.extend(data['obs']['state'])
            front_map.extend(data['obs']['front_map'])

        return dict(
            obs={'state': obs_state, 'front_map': front_map},
            act=torch.cat([data['act'] for data in data_list], dim=0),
            ret=torch.cat([data['ret'] for data in data_list], dim=0),
            adv=torch.cat([data['adv'] for data in data_list], dim=0),
            logp=torch.cat([data['logp'] for data in data_list], dim=0),
            mask=torch.cat([data['mask'] for data in data_list], dim=0),
        )

    def update(self, data_list):
        data = self._concat_data_list(data_list)
        if data is None:
            return {}

        pi_steps = 0
        vf_steps = 0
        last_pi_loss = 0.0
        last_v_loss = 0.0
        last_pi_info = dict(kl=0.0, ent=0.0, cf=0.0, feature_reg=0.0)
        for i in range(self.train_pi_iters):
            self.pi_optimizer.zero_grad()
            loss_pi, pi_info = self.compute_loss_pi(data)
            kl = pi_info['kl']
            last_pi_loss = float(loss_pi.item())
            last_pi_info = pi_info

            if kl > self.target_kl:
                print('Early stopping at step %d due to reaching max kl.' % i)
                break

            loss_pi.backward()
            torch.nn.utils.clip_grad_norm_(self.ac.pi.parameters(), self.max_grad_norm)
            self.pi_optimizer.step()
            if hasattr(self.ac.pi, 'clamp_log_std_'):
                self.ac.pi.clamp_log_std_()
            pi_steps += 1

        for i in range(self.train_v_iters):
            self.vf_optimizer.zero_grad()
            loss_v = self.compute_loss_v(data)
            loss_v.backward()
            torch.nn.utils.clip_grad_norm_(self.ac.v.parameters(), self.max_grad_norm)
            self.vf_optimizer.step()
            vf_steps += 1
            last_v_loss = float(loss_v.item())

        return {
            'pi_steps': float(pi_steps),
            'vf_steps': float(vf_steps),
            'kl': float(last_pi_info.get('kl', 0.0)),
            'entropy': float(last_pi_info.get('ent', 0.0)),
            'clip_frac': float(last_pi_info.get('cf', 0.0)),
            'feature_reg': float(last_pi_info.get('feature_reg', 0.0)),
            'loss_pi': float(last_pi_loss),
            'loss_v': float(last_v_loss),
        }


    def compute_loss_v(self, data):
        obs_dict, ret, mask = data['obs'], data['ret'], data['mask']
        if self.use_gpu:
            ret = ret.cuda()
            mask = mask.cuda()
        
        v, _, _, _, _ = self.ac.v(obs_dict)
        mask_sum = mask.sum().clamp_min(1.0)
        return (((v - ret) ** 2) * mask).sum() / mask_sum

    def compute_loss_pi(self, data):
        obs_dict, act, adv, logp_old, mask = data['obs'], data['act'], data['adv'], data['logp'], data['mask']

        if self.use_gpu:
            logp_old = logp_old.cuda()
            adv = adv.cuda()
            mask = mask.cuda()

        mask_sum = mask.sum().clamp_min(1.0)
        adv_mean = (adv * mask).sum() / mask_sum
        adv_var = (((adv - adv_mean) ** 2) * mask).sum() / mask_sum
        adv = (adv - adv_mean) / (torch.sqrt(adv_var) + 1e-8)

        feature_reg_loss = torch.as_tensor(0.0, device=mask.device)
        if self.use_feature_reg_loss:
            pi, logp, cnn_features_enhanced = self.ac.pi(
                obs_dict, act, std_factor=self.train_std_factor, return_features=True
            )
            feature_reg_per_sample = torch.mean(torch.abs(cnn_features_enhanced), dim=-1)
            feature_reg_loss = -self.feature_reg_coef * (feature_reg_per_sample * mask).sum() / mask_sum
        else:
            pi, logp = self.ac.pi(obs_dict, act, std_factor=self.train_std_factor)

        ratio = torch.exp(logp - logp_old)
        clip_adv = torch.clamp(ratio, 1-self.clip_ratio, 1+self.clip_ratio) * adv
        loss_pi = -(torch.min(ratio * adv, clip_adv) * mask).sum() / mask_sum
        loss_pi = loss_pi + feature_reg_loss

        ent_tensor = (pi.entropy().sum(axis=-1) * mask).sum() / mask_sum
        loss_pi = loss_pi - self.ent_coef * ent_tensor

        approx_kl = (((logp_old - logp) * mask).sum() / mask_sum).item()
        ent = ent_tensor.item()
        clipped = ratio.gt(1+self.clip_ratio) | ratio.lt(1-self.clip_ratio)
        clipfrac = (torch.as_tensor(clipped, dtype=torch.float32, device=mask.device) * mask).sum().div(mask_sum).item()
        pi_info = dict(kl=approx_kl, ent=ent, cf=clipfrac, feature_reg=feature_reg_loss.item())

        return loss_pi, pi_info

    def save_model(self, index=0):
       
        dir_name = self.save_path
        fname_check_point = self.save_path + self.save_name+'_check_point_{}.pt'
        
        raw_state_dict = self.ac.state_dict()
        clean_model_state = {k: v for k, v in raw_state_dict.items() if 'resmodel' not in k}

        state_dict = dict(
            model_state=clean_model_state,
            pi_optimizer=self.pi_optimizer.state_dict(), 
            vf_optimizer=self.vf_optimizer.state_dict() 
        )

        if os.path.exists(dir_name):
            torch.save(state_dict, fname_check_point.format(index))
        else:
            os.makedirs(dir_name)
            torch.save(state_dict, fname_check_point.format(index))
