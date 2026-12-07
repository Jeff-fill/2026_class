# -*- coding: utf-8 -*-
"""
Q-Learning (reinforcement learning) with NumPy
Grid world from Grid_Map.csv (S = start, G = goal, H = hole, W = wall), 4 actions (up, right, down, left)

@author: Agung Perdananto
"""
# import Library
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Import Data (the map of the environment, there is no X and y in reinforcement learning)
grid = pd.read_csv('Grid_Map.csv', header=None).values
n_rows, n_cols = grid.shape
n_actions = 4
action_names = ['up', 'right', 'down', 'left']
moves = [(-1, 0), (0, 1), (1, 0), (0, -1)]
rewards = {'.': -1, 'S': -1, 'H': -20, 'G': 20}
start = tuple(np.argwhere(grid == 'S')[0])

# Environment: move the agent, return the next cell, the reward and whether the episode is finished
def step(cell, action):
    row, col = cell[0] + moves[action][0], cell[1] + moves[action][1]
    if not (0 <= row < n_rows and 0 <= col < n_cols) or grid[row, col] == 'W':
        row, col = cell   # outside the map or into a wall: stay in the same cell
    return (row, col), rewards[grid[row, col]], grid[row, col] in 'HG'

# Hyperparameters
alpha, gamma = 0.1, 0.9
epsilon, epsilon_decay, epsilon_min = 1.0, 0.99, 0.05
n_episodes, max_steps = 500, 100

# Training (Q-Learning)
Q = np.zeros((n_rows, n_cols, n_actions))
rng = np.random.RandomState(0)
episode_rewards = []

for episode in range(n_episodes):
    cell, total_reward = start, 0
    for _ in range(max_steps):
        # epsilon-greedy: explore with probability epsilon, otherwise take the best action
        if rng.rand() < epsilon:
            action = rng.randint(n_actions)
        else:
            action = rng.choice(np.flatnonzero(Q[cell] == Q[cell].max()))

        next_cell, reward, done = step(cell, action)

        # Q(s, a) <- Q(s, a) + alpha * (reward + gamma * max Q(s', a') - Q(s, a))
        target = reward if done else reward + gamma * Q[next_cell].max()
        Q[cell][action] += alpha * (target - Q[cell][action])

        cell, total_reward = next_cell, total_reward + reward
        if done:
            break
    episode_rewards.append(total_reward)
    epsilon = max(epsilon_min, epsilon * epsilon_decay)

# Learning curve
window = 20
plt.plot(episode_rewards, c='lightgray', label='total reward')
plt.plot(np.arange(window - 1, n_episodes), np.convolve(episode_rewards, np.ones(window) / window, mode='valid'),
         c='g', label=f'moving average ({window})')
plt.title('Learning Curve')
plt.xlabel('episode')
plt.ylabel('total reward')
plt.legend()
plt.show()

# Testing: follow the best action (greedy policy) from the start cell
cell, path, total_reward = start, [start], 0
for _ in range(max_steps):
    cell, reward, done = step(cell, np.argmax(Q[cell]))
    path.append(cell)
    total_reward += reward
    if done:
        break
print('Path: ', path)
print('Steps: ', len(path) - 1, ' Total reward: ', total_reward)

# Visualizing the value (max Q) of every cell, the policy (arrows) and the path
values = Q.max(axis=2)
walkable = np.isin(grid, ['.', 'S'])
plt.imshow(np.where(walkable, values, np.nan), cmap='RdYlGn')
plt.colorbar(label='max Q')
for (row, col), cell in np.ndenumerate(grid):
    if cell in 'WHG':
        plt.text(col, row, cell, ha='center', va='center', fontweight='bold')
    else:
        d_row, d_col = moves[np.argmax(Q[row, col])]
        plt.arrow(col, row, 0.3 * d_col, 0.3 * d_row, head_width=0.15, color='k')
plt.plot([c for r, c in path], [r for r, c in path], 'b--', lw=2)
plt.title('Value and Policy')
plt.show()
