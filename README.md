# Aircraft Pursuit-Evasion using Reinforcement Learning

A reinforcement learning-based aircraft pursuit-evasion simulation using JSBSim. The setup combines a PPO-controlled aircraft with a pursuing missile guided by Proportional Navigation (PN), providing a framework to study learned evasive behaviour against a classical guidance strategy.

## Overview

The objective is to train an aircraft to evade an incoming missile in a simulated flight environment. The aircraft learns an evasive control policy through repeated interaction with the environment, while the missile follows a Proportional Navigation guidance law.

The aircraft's policy is trained using **Proximal Policy Optimization (PPO)**, an on-policy policy-gradient algorithm suited to continuous control tasks.

## Methodology

- **Simulation environment:** JSBSim flight dynamics simulator.
- **Evading aircraft:** Controlled by a PPO-trained reinforcement learning policy.
- **Pursuing missile:** Uses Proportional Navigation (PN) guidance.
- **Training:** Over 2 million environment interaction steps.
- **Parallel environments:** 8.
- **Evaluation:** 4 different pursuit-evasion geometries.

## Implementation

1. **Flight dynamics simulation:** Used JSBSim to model aircraft dynamics and simulate missile-aircraft engagement scenarios.
2. **Missile guidance:** Implemented Proportional Navigation to govern the missile's pursuit behaviour.
3. **Evasive policy learning:** Applied PPO to train the aircraft to perform evasive manoeuvres through interaction with the simulated environment.
4. **Parallel training:** Used 8 parallel environments to collect experience during training.
5. **Evaluation:** Tested the learned aircraft policy across four different engagement geometries.

## Technologies

- Python
- JSBSim
- Proximal Policy Optimization (PPO)
- Proportional Navigation (PN)
- Reinforcement Learning
- NumPy

## Scope

The work involved integrating classical missile guidance with reinforcement learning-based aircraft control, applying PPO to a continuous flight-control problem, and evaluating learned evasive behaviour across different engagement configurations.
