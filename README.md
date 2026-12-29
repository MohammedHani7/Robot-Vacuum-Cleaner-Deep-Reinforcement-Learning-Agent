# Intelligent Robot Vacuum Cleaner (DQN)

A robot vacuum learns, with a Deep Q-Network, to clean a furnished room while saving energy and avoiding unnecessary movement.

## Run it

```
pip install -r requirements.txt
python visualize.py --live      # Windows: or double-click run_app.bat
```

**Window:** four buttons: Model (DQN, Double DQN or Dueling DQN), Manual, Restart, Next room.
In Manual, drive with the arrow keys or the arrows on the panel.
When a room is finished, a report compares the three models on it and on all 8 rooms.
Keys `1` to `8` open a room, `G` lets the greedy planner drive (to compare), `Esc` quits.

The 8 rooms in `test_rooms/` were generated with seeds 2000001 to 2000008, which were not used in training.

## Files

| Path | Content |
|---|---|
| `config.yaml` | all settings and reward values |
| `env/` | room generator and Gymnasium environment |
| `agent/` | Q-network, replay buffer, DQN / Double / Dueling |
| `baselines/` | random, greedy (nearest dirt), zig-zag coverage |
| `render/` | drawing, window and end-of-room report |
| `train.py`, `evaluate.py` | training, comparison on 500 unseen rooms |
| `notebooks/the_agent.ipynb` | the Kaggle training run, with its output |
| `results/` | trained models, training logs, table and figures |
| `presentation/` | slides |
| `architecture.html` | animated architecture page |
| `REPORT.md` | report |

## Train again

`python train.py --name dqn --no-double --no-dueling` (a GPU is recommended). The other two models are `--name double --no-dueling` and `--name dueling_double`.
