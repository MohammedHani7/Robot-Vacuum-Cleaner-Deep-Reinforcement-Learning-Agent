#!/usr/bin/env bash
set -e
python3 train.py --name double
python3 train.py --name dqn --no-double
python3 evaluate.py
python3 visualize.py --gif demo.gif
