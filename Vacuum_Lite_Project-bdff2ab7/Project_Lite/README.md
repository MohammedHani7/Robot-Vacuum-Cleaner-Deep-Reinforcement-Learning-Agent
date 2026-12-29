# Vacuum Lite — a small Deep Q-Network that learns to clean a room

A robot vacuum learns to clean a 6×6 room by itself. No map is given to it and no
cleaning plan is written by hand: it sees the room around itself, picks one of four
moves, and gets a small reward for every step. After 200,000 steps it cleans about
99% of the dirt in rooms it has never seen.

This is the light version of the full project: same idea, same code shape,
much smaller scale so it trains in about a minute on a laptop CPU.

## What the robot has to do

* Clean every dirty cell, in as few steps as possible.
* Avoid furniture, and do not drive over the same floor again and again.
* Finish before the battery (120 energy) or the step limit (120 steps) runs out.

## What it sees

| part | shape | meaning |
|---|---|---|
| `map` | `3 × 11 × 11` | walls, dirt, already-visited floor (a window centred on the robot) |
| `vector` | `5` | battery left, dirt left, steps left, heading `dx`, heading `dy` |

## How it learns

* **Reward**: `+1` per cleaned cell, `+5` for finishing, `-0.2` for hitting something,
  `-0.05` for revisiting a cell, `+0.02` for new floor, `-0.01` per step and per turn.
* **epsilon-greedy**: random moves from 100% down to 5% over the first 30% of training.
* **replay buffer**: 50,000 past transitions, 64 sampled at random per update.
* **target network**: a frozen copy of the network, synced every 500 updates.
* **Double DQN**: the online network chooses the next action, the target network scores it.
* **Huber loss** + Adam (`lr = 5e-4`), gamma `0.99`, gradient clipping at 10.

## Files

```
config.yaml          every setting, nothing hidden in the code
env/room.py          the room, the rewards, the observation
agent/network.py     the Q-network (2 conv layers + a small head)
agent/dqn.py         replay buffer + the learning step
baselines.py         random, zig-zag and greedy-BFS policies
train.py             trains one model, writes results/<name>/log.csv and best.pt
evaluate.py          compares the models with the baselines on 200 unseen rooms
visualize.py         records a GIF (or one frame) of one episode
results/             logs, checkpoints, table.csv and the figures
presentation/        the deck (Light_Vacuum_DQN.pptx) and the script that builds it
```

## Run it

```bash
pip install -r requirements.txt

python train.py --name double                 # ~1 minute on a laptop CPU
python train.py --name dqn --no-double        # the plain DQN, for comparison
python evaluate.py                            # 200 unseen rooms -> results/table.csv
python visualize.py --gif demo.gif            # watch one episode
```

`run_all.bat` (Windows) and `run_all.sh` (Linux/macOS) run the whole chain.

## Results

`results/table.csv` holds the numbers; `results/learning_curves.png`,
`results/comparison.png` and `results/heatmaps.png` hold the figures, and
`results/room.gif` / `results/frame.png` show one episode.
Both models are scored on 200 rooms drawn from seeds `800000–800199`,
which are not the rooms they trained on.

## Honest notes

* One training seed per model. The gap between DQN and Double DQN here is small;
  it is not proof that one is better, only that both work.
* The proximity mask (`action_mask`) is used when acting but not during training,
  where the agent learns from slightly different conditions.
* Greedy BFS is a strong baseline: it knows the whole map, the network does not.
