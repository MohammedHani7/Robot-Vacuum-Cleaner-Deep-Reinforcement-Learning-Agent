# Intelligent Robot Vacuum Cleaner using Deep Q-Networks

## 1. Problem
A robot vacuum operates in a room that contains furniture and dirty areas. It has a limited battery. The goal is to learn a policy that cleans as much of the dirt as possible while avoiding collisions, unnecessary movement and wasted energy.

## 2. Environment
- Room of 10 x 10 cells, generated at random for every episode: two large and three small pieces of furniture, and 14 to 22 dirty cells grouped in patches. Every free cell is reachable.
- Actions: up, down, left, right. A move costs 1 energy unit and a change of direction 0.5 more. The battery holds 220 units.
- An episode ends when the room is clean, the battery is empty, or after 200 steps.

**State.** A map centred on the robot (19 x 19) with three channels (furniture and walls, dirt, visited cells), plus the battery level, the share of dirt left, the time left and the heading. Centring the map on the robot means the network does not have to locate the robot, which helps it generalise to new rooms.

**Reward.**

| Event | Reward |
|---|---|
| Clean a dirty cell | +1.0 |
| Visit a new cell | +0.05 |
| Every step | -0.01 |
| Change direction | -0.01 |
| Visit a cell again | -0.05 |
| Hit furniture or a wall | -0.2 |
| Whole room clean | +5.0 |

## 3. Method
- **Q-network:** three convolution layers (32, 64, 64 filters), a 256-unit layer and a dueling head.
- **DQN** with a replay buffer of 200,000 transitions, a target network updated every 1,000 gradient steps, 3-step returns and the Huber loss.
- **Double DQN:** the online network chooses the next action and the target network evaluates it, which reduces over-estimation.
- **Dueling DQN:** separate estimates of the state value and of the action advantages.
- **Training:** 2 million environment steps in 16 parallel rooms, Adam (learning rate 0.0005), discount 0.99, batch 128, epsilon from 1.0 to 0.05 over the first 30%.
- **Proximity sensors:** during evaluation, moves into an obstacle are excluded. Results without this filter are reported too.

## 4. Baselines
- **Random:** a random free direction.
- **Greedy:** shortest path to the nearest dirty cell.
- **Zig-zag:** row-by-row coverage that ignores where the dirt is.

Greedy and Zig-zag are hand-written planners with full knowledge of the map. Greedy is therefore a strong reference.

## 5. Results
Evaluation on 500 rooms that were not used in training.

| Agent | Dirt cleaned | Rooms fully cleaned | Steps | Energy | Turns | Collisions | Revisit rate |
|---|---|---|---|---|---|---|---|
| Dueling Double DQN | 99.1% | 98.0% | 41.5 | 52.8 | 22.7 | 0.00 | 8.2% |
| Dueling Double DQN, no sensors | 98.0% | 95.4% | 46.2 | 57.3 | 22.1 | 5.79 | 7.5% |
| Double DQN | 99.4% | 98.6% | 40.8 | 51.9 | 22.1 | 0.00 | 7.3% |
| DQN | 99.7% | 99.0% | 40.1 | 50.9 | 21.6 | 0.00 | 7.1% |
| Greedy (nearest dirt) | 100.0% | 100.0% | 37.3 | 46.1 | 17.6 | 0.00 | 12.4% |
| Zig-zag coverage | 100.0% | 100.0% | 109.8 | 128.7 | 37.8 | 0.00 | 26.5% |
| Random | 51.3% | 0.2% | 159.0 | 219.9 | 122.7 | 0.00 | 73.0% |

![Learning curves](results/learning_curves.png)
![Comparison](results/comparison.png)
![Visit heatmaps](results/heatmap.png)

## 6. Discussion
- **The agent learned to clean.** All three DQN variants remove more than 99% of the dirt and finish at least 98% of the rooms, using about 40 to 42 steps.
- **Against the baselines.** The agents need about 2.7 times fewer steps than zig-zag coverage (110) and are close to the greedy planner (37), which is hand-written and searches the shortest path on the full map. The agents learned this behaviour from rewards alone.
- **Collisions.** Without the proximity-sensor filter the Dueling Double agent still finishes 95.4% of the rooms, with 5.8 collisions per room on average. It learned to avoid most obstacles, but not all.
- **Double and Dueling did not help here.** Plain DQN scored slightly best (99.0% of rooms, 40.1 steps). The differences are small and come from one training seed, so they should not be read as a ranking. A likely reason is that the task is small and rewards arrive often, which leaves little over-estimation to correct.
- **Where greedy stays ahead.** The agents use more turns (about 22 against 18), and so more energy.

## 7. Limitations and future work
- The robot knows where the dirt is. A real robot would have to discover it (partial observability, for example with memory in the network).
- The room is a grid and the moves are discrete.
- One training seed per variant; several seeds would give confidence intervals.
- Possible extensions: prioritized replay, returning to the charging dock, larger rooms.
