# Urban driving with reinforcement learning in CARLA

**This repository is the rebirth of my BSc thesis project. It rebuilds the project on current versions of CARLA, Ray and PyTorch.**

The project trains one neural network to drive a car in the [CARLA](https://carla.org/) simulator, from camera images to steering and pedal. The goal is an agent that follows a route through a town, including intersections and turns, with driving tests that measure it.

I wrote the first version for [my thesis](thesis/End-To-End%20On-Policy%20Reinforcement%20Learning%20on%20a%20Self-Driving%20Car%20in%20Urban%20Settings.pdf) at the National and Kapodistrian University of Athens in October 2023. It trained a PPO agent with several CARLA simulators in parallel on AWS, using Ray RLlib and PyTorch.

> **Status:** in progress. The project runs on one Windows computer. Trainings of 100,000 decisions have been done on it, and there is no finished agent yet. The scripts for AWS use CARLA 0.9.11 and Ray 1.1.0, and do not work with the current code.

## Contents

- [What I implemented](#what-i-implemented)
- [How the system works](#how-the-system-works)
- [Goals](#goals)
- [Roadmap](#roadmap)
- [Repository structure](#repository-structure)
- [Setup and use](#setup-and-use)

## What I implemented

- **Current versions.** The code runs on Windows with CARLA 0.9.16, PyTorch 2.14 and the new API of Ray RLlib 2.61.
- **A reward for driving along a route.** The car earns points for progress on its route, for the right speed and for keeping to its lane. The rules also work inside intersections.
- **Three rewards to choose from.** The settings file selects the reward of the thesis, the v2 reward for driving along a route, or the v3 reward, which pays only in the lane of the route.
- **Reward weights checked with driving cases.** 29 scripted drives, such as stopping at a red light, changing the lane or crashing, have a wanted order. The tests check that the v3 reward follows it.
- **Random routes.** The route picks one of the possible directions at every intersection. The network gets the next one as an input: follow the lane, left, right or straight.
- **Traffic lights and other vehicles.** The network gets the state of the traffic light ahead and the distance to it. The target speed falls in front of a red or yellow light and behind another vehicle.
- **Images as class layers.** The classes of the segmentation cameras are grouped into eight layers, such as road, road lines and road users.
- **Cameras where a real car can carry them.** One looks forward from the front edge of the roof, and two look left and right from the door mirrors.
- **One pedal.** A single value goes from full brake to full throttle.
- **One decision every 0.2 seconds.** The car holds the steering and the pedal in between, and the cameras draw only the images that the network uses.
- **Difficult starts and recovery.** About half of the episodes start beside the lane and turned away from it, so that the car can learn to return.
- **Training in stages.** The car first learns to drive in any lane, then to follow one lane, then to change the lane on a signal, and then to turn at junctions. Each stage starts from the network of an earlier one.
- **Lane changes on a signal.** The network gets a signal for left or right between two junctions. In the training starts, the two sides take turns.
- **A navigator for turns.** It chooses the lane before and after a turn, looks at the turn after this one, and explains its choice in one sentence. The reward gets the line of the turn, and the network gets both directions.
- **One last layer for each task.** Five last layers with an optional hidden part share the image layers: follow or straight, left, right, change left and change right. Single layers can learn while the others are locked.
- **One training for the whole network.** All layers learn together from a mix of lane following, lane changes and junctions, with fixed shares of the driving time. The image layers have a learning rate of their own.
- **A steering wheel that sweeps.** The wheel follows a running average of the decisions, can ignore small changes and has a top speed. The reward gets the steering that the car really has.
- **A training loop for one computer.** It works with 16 GB of RAM and 6 GB of graphics memory, stops cleanly with Ctrl+C and continues from the newest save.
- **Tests without the simulator.** They check the reward, the route, the images, the network inputs, the length of a decision and the choice of the newest save.

## How the system works

![The simulator gives camera images and driving data to the network, which returns steering and pedal every 0.2 seconds. The reward goes to PPO, which updates the network.](docs/images/system.png)

The values below are the settings of `ppo_config_local_v8.yaml`.

### Input

| Input | Content |
|---|---|
| Cameras | Semantic segmentation to the front, left and right, 90 degrees each, as eight class layers of 150 × 150 pixels |
| Time | The last four images of each camera, 0.2 seconds apart |
| Next direction | Follow the lane, left, right or straight, from about 20 m before an intersection until its end |
| Traffic light ahead | None, green, yellow or red, and the distance to its stop line, up to 20 m ahead |
| Speed | The speed of the car |

The class layers are road, road lines, other ground such as pavements, road users, traffic lights, objects, plants and everything else. The cameras take images of 300 × 300 pixels. Each value in a layer is the share of a square of 2 × 2 pixels that belongs to it, so thin lane lines stay visible.

### Output

Steering from -1 to 1, and one pedal from -1 (full brake) to 1 (full throttle).

### Reward

The reward is calculated at every simulator step of 0.05 seconds. A decision gets the sum of its four steps, multiplied by 0.05.

| Rule | Value at each step |
|---|---|
| Progress along the route | +1 for each metre, and nothing outside the lanes |
| Speed | +1 at the target speed, and less the further the speed is from it. Nothing outside the lanes |
| Heading, compared with the route | 0 to -1 |
| Distance from the lane centre | 0 to -1 |
| Not steering back when turned more than about 24 degrees from the route | -0.05 |
| Facing against the route | -0.5 |
| Outside the lanes, or far from the route | -0.5, and -0.1 more for each metre |
| Returning to the lanes | About +1 for each metre closer, and -1 for each metre further away |
| Missed turn | -10 once, then the car gets a new route |
| Optional `turn_bonus`: an intersection passed in the direction of the route | +50 once in v11 and v13, when the car is back in its lane at most 10 m after the intersection |
| Collision, not returning to the lanes, standing still too long or falling off the map | -100, and the episode ends |

With `own_lane_only: True`, only the lane of the route counts as inside, except at intersections. The next lane of the same road then pays nothing for progress and speed. `recovery_seconds` sets the time to come back.

These settings of the v2 reward are optional:

| Setting | Effect |
|---|---|
| `change_lanes` | The route moves to the lane where the car is, if it has the same direction. Needs `own_lane_only` |
| `crash_penalty` | Cost of a collision, of not returning to the lanes and of falling off the map, instead of 100 |
| `turn_starts` | Share of the starts that are 10 to 30 m before a junction where the road only goes to the left or to the right. Lanes for both directions are used equally often |
| `change_town_seconds` | With more than one town: driving time until the next town of the list is loaded, always between two episodes |
| `idle_speed`, `idle_grace` | Speed up to which the car counts as standing still, and the steps at the start that do not count |
| `idle_cost` | Cost at each step of standing still |
| `driving_bonus` | Added at each step of driving along the lane |
| `all_ways` | The reward does not depend on the route: every lane with the direction of the car and every way through a junction pays the same, and there is no cost for a missed turn |
| `one_lane` | With `all_ways`: only the lane of the start pays, until the next junction. There every way is right, and the lane where the car comes out is the next one |
| `same_lane` | With `one_lane`: a car that drives straight on through a junction has to stay in its lane. After a turn every lane is right. The episode ends without a cost where the lane only goes to the left or to the right |
| `between_junctions` | With `one_lane`: the episode ends without a cost at the next junction, and the direction is always "follow the lane" |
| `lane_change_input` | Two more inputs for the network, for lane changes to the left and to the right. They are always 0 without `lane_change_share` |
| `lane_starts` | With `equal_lane_time`: starts between two junctions, most of them shortly after one, on roads with more than one lane in the direction of the car |
| `wide_road_starts` | With `lane_starts`: share of the starts on roads with at least three lanes in the direction of the car, in towns that have them |
| `edge_starts` | With `lane_starts`: share of the drives that start near the line, on the side of another lane, turned a little to the centre and already moving |
| `lane_change_share` | With `between_junctions` and `lane_change_input`: share of the drives with enough room that get a signal for a lane change. The lane on that side becomes the lane of the car, and for 5 seconds the old one pays too |
| `signal_starts` | With `lane_starts` and `lane_change_share`: share of the drives that start in the middle of a lane change, with the signal on. They start nearer to the old lane when the car finishes most of them |
| `always_signal` | With `signal_starts`: every other drive also gets a signal, left and right in turns, on roads with enough room |
| `signal_starts_from` | With `signal_starts`: how near to the old lane these starts begin at first, in meters (default: 1.5) |
| `signal_starts_to` | With `signal_starts`: how far towards the new lane these starts can be, in meters (default: 3) |
| `seconds_after_change` | With `lane_change_share`: the drive ends this long after a finished lane change |
| `signal_off_at_line` | With `lane_change_share`: the network sees the signal only until the centre of the car is in the new lane. Then the layer that follows the lane drives |
| `new_lane_after_line` | With `lane_change_share`: the old lane stops paying as soon as the centre of the car is in the new lane, also when the car comes back |
| `change_heading` | With `lane_change_share`: from the signal until the centre of the car is in the new lane, the best heading is a lean to this lane. `cost`: for 180 degrees at each step, `look_ahead`: distance in meters of the point to drive to, `max_angle`: the largest lean in degrees |
| `lane_heading` | With `one_lane`: the best heading is a lean back to the centre of the lane, with the same three settings as `change_heading`. Before the line of a lane change, `change_heading` counts instead |
| `calm_steering` | With `one_lane`: near the centre of the lane and along it, the car pays for steering more or less than the bend needs. `cost`: for the square of the difference, `max_side` and `max_angle`: up to where this counts |
| `bend_starts` | With `lane_starts`: share of the drives that start shortly before a sharp bend |
| `signal_share` | With `lane_starts`: share of the drives that start with a signal for a lane change, left and right in turns |
| `turn_drives` | Every drive is one turn. `sides`: left, right or also straight on, `meters_before`: from where to the junction, `later_share`: share of the starts in the turn, `own_ways`: half of the turns lead to the farthest lane, `nearest_shares`: another share of turns to the nearest lane for a side, `only_lane`: all turns lead to the `nearest` or the `farthest` lane, `wide_starts`: how many meters beside the line and how many degrees turned a drive can start, `test_junctions`: only for the test. A side can be in the list more than once |
| `drive_mix` | Shares of the driving time for three kinds of drives: `follow` the lane, `change` the lane on a signal, and `junction` with the settings of `turn_drives` |
| `turn_line` | With `turn_drives`: the lane of the car is a band around the line of the navigator, also inside the junction. `command_before`: how many meters before the junction the layer for the turn starts to drive. The other values set the best speed in the bend |
| `next_turn_input` | With `turn_line`: the network also gets the direction at the junction after this one |
| `line_input` | With `next_turn_input`: the network also gets the distance and the angle to the line, and where it is 5 m and 10 m ahead |
| `line_target` | With `next_turn_input`: the place of the line for the line exercise of `whole_network` and `junction_layers`. The network that drives never gets it |
| `other_lane_seconds`, `other_lane_penalty` | Time to come back from another lane of the same direction, and the cost at the end of the episode after that |
| `lane_centre_cost` | Cost at each step at the edge of the lane, instead of 1. With 0, every place on the side of the road of the car pays the same |

These settings turn the decisions of the network into the movement of the steering wheel. They work in this order, and all of them are off by default:

| Setting | Effect |
|---|---|
| `wheel_trend` | Weight of the new decision in a running average of the steering, for example 0.5. 1 is without the average |
| `wheel_play` | The wheel only moves when the steering is further away than this, and only as far as needed |
| `wheel_speed` | The most that the steering, from -1 to 1, changes in a second. The wheel moves at every simulator step |
| `wheel_input` | The place of the wheel is an input of the network |

The target speed is 20 km/h. In front of a red or yellow light, or behind a vehicle on the path of the car, up to 20 m ahead, it falls to the speed from which the car can still stop 2 m before it.

#### The v3 reward

The table above is the v2 reward. The settings `ppo_config_local_v4.yaml`, `v5` and `v6` use the v3 reward, which has these differences:

- **Only the lane of the route pays.** In another lane there is no reward for progress or speed, even if that lane is closer. A new route is only planned after a wrong turn at an intersection, not after a lane change.
- **Red lights.** Crossing a stop line at red has a cost. It ends the episode with `red_light_ends: True`, which also works with the v2 reward.
- **Position in the lane.** With `lane_penalty: "subtract"`, the distance from the lane centre and the heading are subtracted. With `"multiply"`, the reward for progress and speed is multiplied by them: it is full in the centre and along the lane, and 0 at the edge or across it.
- **Waiting.** Standing still only counts as waiting less than 10 m before a red or yellow light, or behind a vehicle.
- **Weights in the settings file.** Every rule has its own weight, also each bad ending: collision, not returning to the lane, standing still and falling off the map.

### Episodes

- **Route:** a random direction at each intersection, planned about 60 m ahead.
- **Start:** about half of the starts are difficult. The car stands up to 3 m to the side and is turned by up to 60 degrees, and sometimes it is already rolling at up to 15 km/h. These errors start at about 30% of their full size and grow during the first 400 episodes.
- **Recovery:** a car that leaves the lanes has time to return. The episode ends when it is more than 8 m outside, or outside for 10 seconds. This time starts again when the car has been back for 1 second.
- **End:** a collision, not returning to the lanes, standing still for 5 seconds, falling off the map, or the time limit of 60 seconds. Waiting at a red light or behind a vehicle does not count as standing still, and touching a kerb does not count as a collision. The time limit has no penalty.
- **Console:** one line for each new direction, such as `Next: left in 40 m`, and one after a missed turn. `print_route: False` switches it off.

### Network and training

- **Network:** seven convolution layers with about 2 million weights. One network chooses the action, and a second one with the same layers estimates the value of the situation. The next direction, the traffic light and the speed join the image features before the output layer. Optional layers can process these values first and combine them with the image features (`extra_layer` and `joint_layers` in the settings). `extra_scale` multiplies them, so that the network learns faster from them. With `command_layers: True`, each direction (follow, left, right, straight) has its own last layer, and the direction chooses the one that drives.
- **Optional last layers:** `signal_layers` gives both networks five last layers. The signal for a lane change, or else the next direction, chooses the one that drives.
- **Training:** PPO, with an update after every 400 decisions, which are 80 seconds of driving.
- **Efficiency:** the images are stored only once, with 2 bytes for each square of 2 × 2 pixels, and the first layer of both networks is calculated together. On a GTX 1060, a round of driving and learning takes about 40 seconds.

### Training in stages

| Stage | The car learns to | Settings | State |
|---|---|---|---|
| 1 | Drive in any lane, without other vehicles | `v18` | Trained |
| 2 | Follow one lane between two junctions | `v25`, `v35` and `v36` | Trained |
| 3 | Change to the next lane on a signal, and drive on in it | `v26` to `v41` | Trained. The network of `v38` is the current one for following a lane and changing it |
| 4 | Turn at junctions from the right lane and into the right lane | `v42` to `v61` | In progress. `v59` trains the whole network for lane following, lane changes, left turns, right turns and straight on together, and its network is the current one. `v60` adds the sweeping steering wheel and `v61` starts farther from the line. Both are trained |

All stages use green traffic lights and no other vehicles. A stage starts with `--start-from` and the checkpoint of an earlier one.

These settings in the `model` part of a settings file are optional:

| Setting | Effect |
|---|---|
| `mirror_loss` | Weight of a rule for mirrored pictures: the car should steer the same to the other side |
| `signal_layers` | Five last layers: follow or straight, left, right, change left and change right. They start as copies of the last layer of the loaded network |
| `train_only_signals` | With `signal_layers`: only the two last layers for a lane change learn to drive. The value network learns everything |
| `train_only_follow` | With `signal_layers`: only the last layer that follows the lane learns to drive. The value network learns everything |
| `signal_hidden_size` | With `signal_layers`: each last layer also has a hidden part of this size next to it, which adds 0 at the start |
| `smooth_steering` | With `train_only_follow`: a part of the loss for the steps of the steering from one decision to the next |
| `train_only_turns` | With `signal_layers`: only the last layers for a turn learn to drive, or only `"left"` or `"right"`. They start as copies of the ones for a lane change |
| `turn_eyes` | With `train_only_turns`: the last layer for a turn also sees the newest image itself, as the share of each class in `blocks` × `blocks` parts, through a hidden layer of `hidden_size`. `by_lane`: one hidden layer for the nearest and one for the farthest lane, `sides`: the turns that have it |
| `mirror_right` | With `turn_eyes`: a right turn is driven as a left turn in a mirror. The layer for right turns starts as a copy of the one for left turns |
| `right_steering` | With `mirror_right`: the copy starts with this many times the steering |
| `right_push` | A constant steering that the layer for right turns starts with, to the nearest and to the farthest lane |
| `whole_network` | With `signal_layers`: all layers learn. `image_lr`: learning rate of the image layers that drive, `renew_below`: image channels that are active in a smaller share of the images start again in the first update, `exercise_size` and `exercise_weight`: a small part learns to guess the line of the turn from the image features, and this guess never drives. `value_sees_line`: the value network, which only judges the drives in the training, also gets the true place on the line of the turn |
| `junction_layers` | With `signal_layers`: a second network with its own image layers drives and learns inside the junctions. The first one is locked and drives everywhere else |

## Goals

1. **Measure driving, not only reward.** Report route completion and collisions per kilometre, separately for straight roads and intersections.
2. **Drive through intersections.** The agent should follow a given route and turn left, turn right or go straight.
3. **Compare with a simple driver.** Every result is shown next to a rule-based driver on the same routes.
4. **Generalise.** The agent is tested in a town that it has never seen in training.
5. **Make every run repeatable.** Settings, code version, cost, logs and results are saved for each run.

Target numbers will be set once the rule-based driver has been measured on the test routes.

## Roadmap

Each phase has a check that shows when it is finished.

- [x] **Phase 1: Run the project locally.** Check the settings and library versions, then make a short training run.
  *Check: a short run starts, saves a checkpoint and can be loaded again.*
- [ ] **Phase 2: Build the driving test.** 20 fixed routes, half of them with turns, in a town kept only for testing. Add the rule-based driver.
  *Check: the same driver gets similar results when the test is repeated.*
- [ ] **Phase 3: Build and test the reward.** Reward progress along the route, lane position and the right reaction to traffic lights. Place the car in known positions, such as off-centre, at a green light or in an intersection, and check each value.
  *Check: all reward tests pass.*
- [ ] **Phase 4: Extend the input.** Add the route and the state of the traffic light. Set a memory limit first, and design the input to fit it.
  *Check: memory use stays under the limit during a long test run.*
- [ ] **Phase 5: Train in small steps.** Start in one town with 30 other vehicles. Then add more vehicles and more towns.
  *Check: the driving test improves at each level before the next one starts.*
- [ ] **Phase 6: Test the limits.** Unseen town, noise in the images, slightly shifted cameras, and the time the network needs for each decision.
  *Check: a final report compares the new agent with the rule-based driver.*

Still to be decided:

- Which town to keep for testing.
- The budget for cloud training.

## Repository structure

| Path | Contents |
|---|---|
| `ppo_train.py` | Starts the training |
| `ppo_inference_ray.py` | Loads a checkpoint and drives with it |
| `ppo_inference.py` | Separate inference script with its own model. It does not load checkpoints of `ppo_train.py` |
| `ppo_implementation/` | Observations, actions, reward, route, network, training loop and settings |
| `rllib_integration/` | Connection between CARLA and RLlib, sensors and weather |
| `tests/` | Tests that run without the simulator |
| `docs/images/` | The diagram of this page |
| `requirements.txt` | Python packages. PyTorch is in `ppo_implementation/ppo_requirements.txt` |
| `local_env.example.ps1` | Example of the script that sets the folders for running on Windows |
| `aws/` | Scripts for AWS machines and the installation of CARLA, for CARLA 0.9.11 and Ray 1.1.0 |
| `thesis/` | The BSc thesis |

The settings files are in `ppo_implementation/`:

| File | Use |
|---|---|
| `ppo_config_local_v3.yaml` | The v2 reward with one decision every 0.2 seconds. It builds on v2 |
| `ppo_config_local_v4.yaml` | The v3 reward. It builds on v3 |
| `ppo_config_local_v5.yaml` | The v3 reward with the same small cost for every bad ending, and a red light ends the episode. It builds on v4 |
| `ppo_config_local_v6.yaml` | Additional layers that combine the driving data with the image features. It builds on v5 |
| `ppo_config_local_v7.yaml` | Optional: crossing a stop line at red ends the episode with the cost of a collision. It uses the v2 reward, has a fixed seed and builds on v3 |
| `ppo_config_local_v8.yaml` | The recommended settings: the v2 reward, with the direction, the traffic light and the speed multiplied by 10, and a learning rate of 0.0003. It has a fixed seed and builds on v3 |
| `ppo_config_local_v9.yaml` | Optional: one last layer for each direction in the network that chooses the action. It builds on v8 |
| `ppo_config_local_v10.yaml` | Optional, first stage of training in steps: keep the lane, without other vehicles, with green traffic lights and a route that goes straight on where possible. It builds on v8 and starts from a trained network |
| `ppo_config_local_v11.yaml` | Optional, second stage: follow the route, with a random direction at each intersection and a bonus for each one that is passed in the right direction. It builds on v10 and starts from the network of the first stage |
| `ppo_config_local_v12.yaml` | Optional: the first stage with only the lane of the route as inside, 3 seconds to come back to it, and difficult starts of up to 1.5 m to the side. It builds on v10 |
| `ppo_config_local_v13.yaml` | Optional: the second stage with the same lane rule. It builds on v12 |
| `ppo_config_local_v14.yaml` | Optional: the first stage with the lane rule of v12 and at least 80% of the starts in a lane with another one to its left |
| `ppo_config_local_v15.yaml` | Optional: the first stage with the lane rule of v12 and the same driving time after starts in lanes with and without another one to their left |
| `ppo_config_local_v16.yaml` | Optional: driving from new weights. Every lane with the direction of the car is right, standing still costs the most and a crash less. It builds on v15 |
| `ppo_config_local_v17.yaml` | Optional: driving from new weights, with the same reward in every lane with the direction of the car and between them. It builds on v16 |
| `ppo_config_local_v18.yaml` | Optional: driving from new weights, with the same reward in every lane with the direction of the car and on every way through a junction. The route is only an input. It builds on v17 |
| `ppo_config_local_v19.yaml` | Optional: driving from new weights, with half of the starts shortly before junctions where the road only goes to the left or to the right. It builds on v18 |
| `ppo_config_local_v20.yaml` | Optional: driving from new weights in Town05 and Town03, which change every 800 seconds of driving. It builds on v19 |
| `ppo_config_local_v21.yaml` | Optional: the second stage, keep the lane, from a trained network. Only one lane pays, with every way through the junctions. It builds on v20 |
| `ppo_config_local_v22.yaml` | Optional: the second stage, keep the same lane through the junctions, from a trained network. Turns are not needed. It builds on v21 |
| `ppo_config_local_v23.yaml` | Optional: the second stage, follow one lane between two junctions, from a trained network. It builds on v21 |
| `ppo_config_local_v24.yaml` | Optional: the second stage with a mirror rule (`mirror_loss` in the settings of the network): in a mirrored picture, the car should steer the same to the other side. It builds on v23 |
| `ppo_config_local_v25.yaml` | Optional: the second stage with 30% of the starts on roads with three lanes in the direction of the car. It builds on v23 |
| `ppo_config_local_v26.yaml` | Optional: the third stage, a lane change between two junctions when a signal asks for it (`lane_change_share`: how many of the drives with enough room get one). It builds on v25 |
| `ppo_config_local_v27.yaml` | Optional: the third stage with five last layers (`signal_layers` in the settings of the network): follow or straight, left, right, change left and change right. It builds on v26 |
| `ppo_config_local_v28.yaml` | Optional: the third stage with easier starts (`signal_starts`). It builds on v27 |
| `ppo_config_local_v29.yaml` | Optional: the third stage where only the two layers for a lane change learn to drive. It builds on v28 |
| `ppo_config_local_v30.yaml` | Optional: the third stage where each last layer has a hidden part of 128 numbers. It builds on v29 |
| `ppo_config_local_v31.yaml` | Optional: the second stage with starts near the line, where only the layer that follows the lane learns to drive. It builds on v25 |
| `ppo_config_local_v32.yaml` | Optional: the third stage where the signal goes off at the line of the new lane. It builds on v30 |
| `ppo_config_local_v33.yaml` | Optional: the third stage where only the new lane pays after its line. It builds on v32 |
| `ppo_config_local_v34.yaml` | Optional: the third stage where the car should lean to the new lane. It builds on v32 |
| `ppo_config_local_v35.yaml` | Optional: the second stage where half of the drives start near the line and all layers learn. It builds on v25 |
| `ppo_config_local_v36.yaml` | Optional: the second stage where the car should lean back to the centre of its lane. It builds on v35 |
| `ppo_config_local_v37.yaml` | Optional: the third stage with more random actions for the lane changes at the start. It builds on v34 |
| `ppo_config_local_v38.yaml` | Optional: the layer that follows the lane learns to drive on after a lane change. All other layers that drive are locked. It builds on v36 |
| `ppo_config_local_v39.yaml` | Optional: the layer that follows the lane learns to steer calmly near the centre of its lane. It builds on v38 |
| `ppo_config_local_v40.yaml`, `v41` | Optional: the layer that follows the lane learns to steer smoothly, with a part of the loss for the steps of its steering from one decision to the next. They build on v38, and v41 has a smaller weight |
| `ppo_config_local_v42.yaml` | Optional: the fourth stage, left turns at junctions. A navigator (`ppo_navigator.py`) chooses the lane from the turn after this one, and gives the reward a line. It also draws curves to lanes that the map does not lead to. Only the layer for left turns learns to drive, and it starts as a copy of the one for a lane change to the left. It builds on v38 |
| `ppo_config_local_v43.yaml` | Optional: the same, where the layer for the turn starts to drive at the junction and not 5 m before it. It builds on v42 |
| `ppo_config_local_v44.yaml` | Optional: left turns where the new layer starts at the junction from the first round on, every drive starts 10 to 15 m before it, and each round has 1,600 decisions. It builds on v42 |
| `ppo_config_local_v45.yaml`, `v46` | Optional: left turns (v45) and then right turns (v46), where the network also gets the line of the navigator as numbers. They build on v43 |
| `ppo_config_local_v47.yaml` | Optional: left, right and straight on together. A second network with its own image layers learns to drive inside the junctions. It also learns to guess where its line is, and this guess never drives. It builds on v43 |
| `ppo_config_local_v48.yaml`, `v49` | Optional: left turns where the layer for the turn also sees the newest image itself (`turn_eyes`). It builds on v44. v49 builds on v48 and has only turns to the nearest lane |
| `ppo_config_local_v50.yaml`, `v51` | Optional: the same with a part of its own for the nearest and for the farthest lane. v51 uses 128 decisions for each step of the optimiser. They build on v48 |
| `ppo_config_local_v52.yaml` | Optional: right turns, while the layer for left turns is locked. It builds on v51 |
| `ppo_config_local_v53.yaml` to `v56` | Optional: right turns, driven as left turns in a mirror. v54 starts with 5 times the steering, v55 has half of the starts in the turn, and v56 starts with 2 times the steering and a constant push. They build on v52 |
| `ppo_config_local_v57.yaml`, `v58` | Optional: left turns (v57) and right turns (v58) only from the image layers. v58 starts with a constant push into the turn. They build on v51 |
| `ppo_config_local_v59.yaml` | Optional: the whole network learns lane following, lane changes and junctions together, with 3,200 decisions in each round. It starts from a network of v42 and builds on its settings |
| `ppo_config_local_v60.yaml` | Optional: the same with the sweeping steering wheel, more lane changes and more left turns to the nearest lane. It starts from a network of v59 and builds on it |
| `ppo_config_local_v61.yaml` | Optional: the same, where the drives at junctions start up to 1 m beside the line and turned up to 10 degrees, so that the car learns to steer back to it. The steering has its top speed, but no running average. It starts from a network of v59 and builds on v60 |
| `ppo_config_local_v2.yaml` | The v2 reward, the route and the added inputs, with one decision every 0.05 seconds. It builds on `ppo_config_local.yaml` |
| `ppo_config_local.yaml` | Values for one computer with a small GPU: one simulator, one town (Town05), 30 other vehicles and a learning rate of 0.00005 |
| `ppo_config.yaml` | The settings of the thesis, with five towns and 100 vehicles. This larger setup has not been tested yet with the current versions, and Town07 needs the additional maps of CARLA |

## Setup and use

**Main versions:** Python 3.12, CARLA 0.9.16, Ray/RLlib 2.61.0, PyTorch 2.14.1 with CUDA 12.6. Training needs an NVIDIA GPU.

Tested on Windows 10 with 16 GB of RAM and a GTX 1060 with 6 GB. Windows uses free space on its system drive as extra memory, so keep at least 20 GB free there.

1. Download CARLA 0.9.16 for Windows from the [CARLA releases](https://github.com/carla-simulator/carla/releases/tag/0.9.16) and extract it.
2. Make CARLA open Town05 first. Its default town is much larger, and loading it needs about twice as much memory. In `CarlaUE4/Config/DefaultEngine.ini`, change these two lines:
   ```ini
   GameDefaultMap=/Game/Carla/Maps/Town05_Opt.Town05_Opt
   ServerDefaultMap=/Game/Carla/Maps/Town05_Opt.Town05_Opt
   ```
3. Create a Python 3.12 environment and install the packages:
   ```powershell
   pip install -r ppo_implementation/ppo_requirements.txt
   pip install -r requirements.txt
   ```
4. Copy `local_env.example.ps1` to `local_env.ps1`, write your own folders in it, and run it in every new PowerShell window:
   ```powershell
   . .\local_env.ps1
   ```
5. Train. This short example stops after two rounds:
   ```powershell
   python ppo_train.py ppo_implementation/ppo_config_local_v8.yaml -d ray_results -n smoke_test --stop-iters 2 --tboff
   ```
   Ctrl+C stops a training at any time. There is a save after every round, and the same command with `--restore` continues from the newest one. `--stop-iters` counts all rounds, also the earlier ones, so use a higher number to continue, for example 4.
   `--start-from <path-to-checkpoint>` starts a new training with the networks of an earlier one, for example for `ppo_config_local_v10.yaml`. `extra_log_std` in the settings makes the actions more random again at its start, and `extra_turn_log_std` only the steering in left and in right turns, for example `[0.6, 0.95]`.
6. Drive for 60 seconds with a checkpoint of the training:
   ```powershell
   python ppo_inference_ray.py ppo_implementation/ppo_config_local_v8.yaml <path-to-checkpoint> --seconds 60
   ```
7. Run the tests:
   ```powershell
   python -m unittest
   ```
   `python -m tests.test_reward_cases` prints the v3 reward of the 29 driving cases. Their wanted order is a table in that file.

### AWS

The scripts in `aws/` and `ppo_implementation/ppo_autoscaler.yaml` install CARLA 0.9.11 and Ray 1.1.0, so they do not work with the current code.

To train on several AWS machines, first fill in the private values (machine image and security group) in `ppo_implementation/ppo_autoscaler.yaml`. Do not commit them.
