"""Shared command-line runner for the two DS-MRNav paper demonstrations."""

from __future__ import annotations

import argparse
import os
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
for source_root in (REPOSITORY_ROOT, REPOSITORY_ROOT / 'gym_env'):
    source_root_text = str(source_root)
    if source_root_text not in sys.path:
        sys.path.insert(0, source_root_text)

if '--no-render' in sys.argv:
    # intelligent-robot-simulator v2.5 imports pynput eagerly. Its dummy
    # backend allows a genuinely display-free smoke test.
    os.environ.setdefault('PYNPUT_BACKEND', 'dummy')
    import matplotlib
    matplotlib.use('Agg')

import gym
import numpy as np
import torch
from torch import nn

import gym_env
from ds_mrnav.policy_test.evaluator import Evaluator


POLICY_TEST_DIR = Path(__file__).resolve().parent


@dataclass(frozen=True)
class TestScenario:
    name: str
    checkpoint_name: str
    world_name: str
    default_robot_number: int


OPEN_SPACE_SCENARIO = TestScenario(
    name='open_space',
    checkpoint_name='ds_mrnav_open_space_pretrained.pt',
    world_name='open_space_world.yaml',
    default_robot_number=4,
)

OBSTACLE_SCENARIO = TestScenario(
    name='obstacle',
    checkpoint_name='ds_mrnav_obstacle_pretrained.pt',
    world_name='obstacle_world.yaml',
    default_robot_number=6,
)

SCENARIOS = {
    OPEN_SPACE_SCENARIO.name: OPEN_SPACE_SCENARIO,
    OBSTACLE_SCENARIO.name: OBSTACLE_SCENARIO,
}


class TestConfig:
    """Portable model metadata shared by the two published checkpoints."""

    def __init__(
        self,
        *,
        use_gpu: bool,
        seed: int,
    ):
        self.neighbors_region = 2.5
        self.neighbors_num = 5
        self.random_radius = False
        self.reward_parameter = (3.0, 0.3, 0.8, 6.0, 0.3, 3.0, 0, 0)
        self.state_dim = 7
        self.rnn_input_dim = 4
        self.rnn_hidden_dim = 128
        self.hidden_sizes_ac = (256, 256)
        self.hidden_sizes_v = (256, 256)
        self.activation = nn.ReLU
        self.output_activation = nn.Tanh
        self.output_activation_v = nn.Identity
        self.use_gpu = use_gpu
        self.rnn_mode = 'biGRU'
        self.dynamic_obs_type = 'orca_hp'
        self.seed = seed


def build_parser(scenario: TestScenario) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=f'Run the DS-MRNav {scenario.name.replace("_", " ")} demonstration.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        '--model-path', '--model_path',
        default='.',
        help='Checkpoint directory, relative to ds_mrnav/policy_test unless absolute.',
    )
    parser.add_argument(
        '--model-name', '--model_name', '--checkpoint',
        default=scenario.checkpoint_name,
        help='Checkpoint filename, relative to --model-path unless absolute.',
    )
    parser.add_argument(
        '--world-name', '--world_name',
        default=scenario.world_name,
        help='World YAML, relative to ds_mrnav/policy_test unless absolute.',
    )
    parser.add_argument(
        '--robot-number', '--robot_number',
        dest='robot_number', type=int, default=scenario.default_robot_number,
    )
    parser.add_argument(
        '--num-episodes', '--num_episodes',
        dest='num_episodes', type=int, default=100,
    )
    parser.add_argument(
        '--dis-mode', '--dis_mode',
        dest='dis_mode', type=int, default=3,
        help='Robot initialization/reset mode (3: circular opposite-side, 2: random).',
    )
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    render_group = parser.add_mutually_exclusive_group()
    render_group.add_argument('--render', action='store_true', dest='render')
    render_group.add_argument('--no-render', '--no_render', action='store_false', dest='render')
    parser.add_argument('--save', action='store_true')
    parser.add_argument('--full', action='store_true')
    parser.add_argument('--show-traj', '--show_traj', dest='show_traj', action='store_true')
    parser.add_argument('--once', action='store_true', help='Stop after the first successful episode.')
    parser.add_argument(
        '--policy-name', '--policy_name',
        dest='policy_name', default=None,
        help='Identifier stored in summaries and CSV files.',
    )
    parser.add_argument(
        '--output-dir', '--output_dir',
        dest='output_dir', default=None,
        help='Output directory, relative to ds_mrnav/policy_test unless absolute.',
    )
    parser.set_defaults(render=True)
    return parser


def resolve_test_path(value: str, *, base: Path = POLICY_TEST_DIR) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = base / path
    return path.resolve()


def resolve_device(requested_device: str) -> torch.device:
    if requested_device == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA was requested with --device cuda, but no CUDA device is available.')
        return torch.device('cuda')
    if requested_device == 'auto' and torch.cuda.is_available():
        return torch.device('cuda')
    return torch.device('cpu')


def run_scenario(scenario: TestScenario, argv: Optional[Sequence[str]] = None) -> str:
    args = build_parser(scenario).parse_args(argv)
    if args.robot_number <= 0:
        raise ValueError('--robot-number must be greater than zero.')
    if args.num_episodes <= 0:
        raise ValueError('--num-episodes must be greater than zero.')
    device = resolve_device(args.device)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(args.seed)

    config = TestConfig(
        use_gpu=device.type == 'cuda',
        seed=args.seed,
    )
    model_path = resolve_test_path(args.model_path)
    checkpoint_name = Path(args.model_name).expanduser()
    checkpoint_path = (
        checkpoint_name.resolve()
        if checkpoint_name.is_absolute()
        else (model_path / checkpoint_name).resolve()
    )
    world_path = resolve_test_path(args.world_name)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f'Missing published checkpoint: {checkpoint_path}')
    if not world_path.is_file():
        raise FileNotFoundError(f'Missing world configuration: {world_path}')

    env = gym.make(
        'DSMRNav-v0',
        world_name=str(world_path),
        robot_number=args.robot_number,
        neighbors_region=config.neighbors_region,
        neighbors_num=config.neighbors_num,
        robot_init_mode=args.dis_mode,
        env_train=False,
        random_bear=True,
        random_radius=config.random_radius,
        reward_parameter=config.reward_parameter,
        goal_threshold=0.2,
        full=args.full,
        circle=[5, 5, 4],
        square=[0, 0, 10, 10],
        interval=1,
        dynamic_obs_type=config.dynamic_obs_type,
    ).unwrapped

    output_dir = (
        resolve_test_path(args.output_dir)
        if args.output_dir
        else POLICY_TEST_DIR / 'outputs' / scenario.name
    )
    figure_dir = output_dir / 'figures'
    animation_dir = output_dir / 'animations'
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.save:
        figure_dir.mkdir(parents=True, exist_ok=True)
        animation_dir.mkdir(parents=True, exist_ok=True)

    evaluator = Evaluator(
        env,
        num_episodes=args.num_episodes,
        reset_mode=args.dis_mode,
        render=args.render,
        std_factor=0.001,
        acceler_vel=1.0,
        max_ep_len=300,
        neighbor_region=config.neighbors_region,
        neighbor_num=config.neighbors_num,
        args=config,
        save=args.save,
        show_traj=args.show_traj,
        figure_format='eps',
    )
    policy_name = args.policy_name or f'ds_mrnav_{scenario.name}_{args.robot_number}'
    try:
        return evaluator.policy_test(
            policy_type='drl',
            policy_path=str(checkpoint_path),
            policy_name=policy_name,
            result_path=output_dir,
            result_name='summary.txt',
            figure_save_path=figure_dir,
            ani_save_path=animation_dir,
            policy_dict=True,
            once=args.once,
            stable_output_names=True,
        )
    finally:
        close = getattr(env, 'close', None)
        if callable(close):
            close()


def main(argv: Optional[Sequence[str]] = None) -> str:
    parser = argparse.ArgumentParser(description='Run a published DS-MRNav scenario.')
    parser.add_argument('scenario', choices=tuple(SCENARIOS), nargs='?', default='open_space')
    parsed, remaining = parser.parse_known_args(argv)
    return run_scenario(SCENARIOS[parsed.scenario], remaining)


if __name__ == '__main__':
    main()
