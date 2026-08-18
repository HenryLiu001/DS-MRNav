#!/bin/sh
set -eu

python -m pip install -e ./intelligent-robot-simulator
python -m pip install -e .
python -m pip install -e ./gym_env
