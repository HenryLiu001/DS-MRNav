import gym
from gym_env.envs.navigation_env import NavigationEnv

class DSMRNavEnv(gym.Env):
    def __init__(self, world_name=None, neighbors_region=5, neighbors_num=10, **kwargs):
        self.navigation_env = NavigationEnv(world_name, neighbors_region, neighbors_num, **kwargs)

        self.observation_space = self.navigation_env.observation_space
        self.action_space = self.navigation_env.action_space
        
        self.neighbors_region = neighbors_region
        self.circular = kwargs.get('circle', [5, 5, 4])
        self.square = kwargs.get('square', [0, 0, 10, 10])
        self.interval = kwargs.get('interval', 1)

    
    def step(self, action, danger_vectors=None, vel_type='omni', stop=True, **kwargs):

        if not isinstance(action, list):
            action = [action]

        rvo_reward_list = self.navigation_env.rvo_reward_list_cal(action, danger_vectors=danger_vectors, **kwargs)
        self.navigation_env.robot_step(action, vel_type=vel_type, stop=stop)
        self.navigation_env.obs_cirs_step()
        
        obs_dict_list, mov_reward, done_list, info_list = self.navigation_env.obs_move_reward_list(action, **kwargs)

        reward_list = [x+y for x, y in zip(rvo_reward_list, mov_reward)]
        rvo_debug = getattr(self.navigation_env, '_last_rvo_debug', [])
        move_debug = getattr(self.navigation_env, '_last_move_debug', [])
        self.navigation_env.last_reward_debug = []
        for i, total_reward in enumerate(reward_list):
            debug_item = {'total_reward': float(total_reward)}
            if i < len(rvo_debug):
                debug_item.update(rvo_debug[i])
            if i < len(move_debug):
                debug_item.update(move_debug[i])
            self.navigation_env.last_reward_debug.append(debug_item)
        
        return obs_dict_list, reward_list, done_list, info_list

    def render(self, mode = 'human', save=False, path=None, i = 0, **kwargs):
        self.navigation_env.render(0.01, **kwargs)

        if save:
            self.navigation_env.save_fig(path, i)

    def reset(self, mode=0, reset_obstacles=False, obstacle_area=None, **kwargs):
        return self.navigation_env.env_reset(mode, reset_obstacles=reset_obstacles, obstacle_area=obstacle_area, circular=self.circular, square=self.square, interval=self.interval, **kwargs)

    def reset_one(self, id):
        self.navigation_env.env_reset_one(id)

    def show(self):
        self.navigation_env.show()
