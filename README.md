# Urban driving with reinforcement learning in CARLA

**This repository is the rebirth of my BSc thesis project. It rebuilds the project on current versions of CARLA, Ray and PyTorch.**

The project trains one neural network to drive a car in the [CARLA](https://carla.org/) simulator, from camera images to the controls of the car. The goal is an agent that follows a route through a town, including intersections and turns, with driving tests that measure it.

I wrote the first version for [my thesis](thesis/End-To-End%20On-Policy%20Reinforcement%20Learning%20on%20a%20Self-Driving%20Car%20in%20Urban%20Settings.pdf) at the National and Kapodistrian University of Athens in October 2023. It trained a PPO agent with several CARLA simulators in parallel on AWS, using Ray RLlib and PyTorch.
