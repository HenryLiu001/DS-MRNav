from gym.envs.registration import register

register(
    id='DSMRNav-v0',
    entry_point='gym_env.envs:DSMRNavEnv',
)
