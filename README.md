# Aircraft Pursuit-Evasion using Reinforcement Learning

A reinforcement learning-based aircraft pursuit-evasion simulation developed using JSBSim. The setup combines a PPO-controlled aircraft with a pursuing missile guided by Proportional Navigation (PN).

## Overview

The objective is to train an aircraft to evade an incoming missile in a simulated flight environment. The aircraft learns an evasive control policy through interaction with the environment, while the missile follows a classical Proportional Navigation guidance law.

## Approach

- **Simulation:** JSBSim flight dynamics simulator.
- **Aircraft controller:** Proximal Policy Optimization (PPO).
- **Missile guidance:** Proportional Navigation (PN).
- **Training:** Over 2 million environment interaction steps.
- **Parallel environments:** 8.
- **Evaluation:** 4 different pursuit-evasion geometries.

## Technologies

- Python
- JSBSim
- NumPy
- Reinforcement Learning (PPO)
- Proportional Navigation

## Scope

The work involved integrating classical missile guidance with reinforcement learning-based aircraft control, training evasive policies for continuous flight control, and evaluating their behaviour across different engagement geometries.
