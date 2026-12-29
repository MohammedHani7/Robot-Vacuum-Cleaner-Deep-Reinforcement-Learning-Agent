@echo off
python train.py --name double
python train.py --name dqn --no-double
python evaluate.py
python visualize.py --gif demo.gif
pause
