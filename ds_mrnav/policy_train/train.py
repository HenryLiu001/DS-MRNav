import os
import gym
import pickle
import shutil
import gym_env
from torch import nn
from pathlib import Path

from ds_mrnav.policy.dual_stream_policy import DualStreamActorCritic
from ds_mrnav.policy_train.ppo_trainer import PPOTrainer

cur_path = Path(__file__).parent

counter = 0


class TrainConfig:
    """
    训练参数配置类
    """
    def __init__(self):
        # Environment configuration
        self.env_name = 'DSMRNav-v0'
        self.world_path = str(cur_path / 'train_world.yaml')
        self.robot_number = 4
        self.init_mode = 3
        self.reset_mode = 3
        self.mpi = False
        self.neighbors_region = 2.5
        self.neighbors_num = 5
        self.reward_parameter = (3.0, 0.3, 0.8, 6.0, 0.3, 3.0, 0, 0)
        self.env_train = True
        self.random_bear = True
        self.random_radius = False
        self.full = False
        
        self.predefined_map_paths = [
            'maps/map0.png','maps/map1.png',
            'maps/map2.png', 'maps/map3.png',
            'maps/map4.png'
        ]
        self.dynamic_obs_type = 'orca_hp'  # 'orca_hp' or 'raw_neighbor'

        # State: velocity (2), preferred velocity (2), heading (1), repulsion (2)
        self.state_dim = 7 
        self.rnn_input_dim = 4  # ORCA half-plane or raw-neighbor feature size
        self.rnn_hidden_dim = 128
        self.hidden_sizes_ac = (256, 256)
        self.hidden_sizes_v = (256, 256)
        self.activation = nn.ReLU
        self.output_activation = nn.Tanh
        self.output_activation_v = nn.Identity
        self.use_gpu = True
        self.rnn_mode = 'biGRU'  # LSTM or biGRU

        # PPO configuration
        self.pi_lr = 4e-6
        self.vf_lr = 6e-5
        self.train_epoch = 1000
        self.steps_per_epoch = 500
        self.max_ep_len = 150
        self.gamma = 0.99
        self.lam = 0.97
        
        self.clip_ratio = 0.2
        self.train_pi_iters = 40
        self.train_v_iters = 40
        self.target_kl = 0.05
        self.train_std_factor = 1.0
        self.ent_coef = 0.005
        self.use_feature_reg_loss = True
        self.feature_reg_coef = 0.005
        self.use_dynamic_close_penalty = False
        self.dynamic_close_weight = 0.25
        self.dynamic_clearance_safe = 0.45
        self.dynamic_ttc_safe = 1.5
        self.dynamic_close_penalty_limit = -2.0
        self.render = True
        self.render_freq = 50
        self.con_train = False
        self.seed = 7
        self.save_freq = 50
        self.save_figure = False
        self.figure_save_path = 'figure'
        self.save_path = str(cur_path / 'model_save') + '/'
        self.save_name = 'ds_mrnav'
        self.load_path = str(cur_path / 'model_save') + '/'
        self.load_name = ''
        self.save_result = True
        self.lr_decay_epoch = 1000
        self.max_update_num = 10
        self.use_map_switching = False
        self.map_switch_freq = 20
        self.map_switch_phase_epoch = 100
        self.debug_log = True
        self.debug_print = False
        self.debug_log_to_file = True
        self.debug_log_freq = 5

def main():
    config = TrainConfig()
    run_index = 0

    model_path_check = config.save_path + config.save_name + str(config.robot_number) + '_{}'
    model_name_check = config.save_name + str(config.robot_number) + '_{}'
    while os.path.isdir(model_path_check.format(run_index)):
        run_index += 1

    model_abs_path = model_path_check.format(run_index) + '/'
    model_name = model_name_check.format(run_index)
    config.save_path = model_abs_path
    config.save_name = model_name
    config.load_fname = config.load_path + config.load_name
    config.counter = run_index

    env_kwargs = dict(
        world_name=config.world_path,
        robot_number=config.robot_number,
        neighbors_region=config.neighbors_region,
        neighbors_num=config.neighbors_num,
        robot_init_mode=config.init_mode,
        random_bear=config.random_bear,
        random_radius=config.random_radius,
        reward_parameter=config.reward_parameter,
        full=config.full,
        use_dynamic_close_penalty=config.use_dynamic_close_penalty,
        dynamic_close_weight=config.dynamic_close_weight,
        dynamic_clearance_safe=config.dynamic_clearance_safe,
        dynamic_ttc_safe=config.dynamic_ttc_safe,
        dynamic_close_penalty_limit=config.dynamic_close_penalty_limit,
        dynamic_obs_type=config.dynamic_obs_type,
    )
    env = gym.make(config.env_name, env_train=config.env_train, **env_kwargs).unwrapped
    test_env = gym.make(config.env_name, env_train=False, plot=False, **env_kwargs).unwrapped

    policy = DualStreamActorCritic(env.observation_space, env.action_space, config)
    trainer = PPOTrainer(env, policy, test_env, config)

    os.makedirs(model_abs_path, exist_ok=True)
    with open(model_abs_path + model_name, 'wb') as config_file:
        pickle.dump(config, config_file)
    with open(model_abs_path + model_name + '.txt', 'w') as config_text:
        print(vars(config), file=config_text)
    shutil.copyfile(str(cur_path / 'train_world.yaml'), model_abs_path + model_name + '_world.yaml')

    trainer.training_loop()


if __name__ == '__main__':
    main()
