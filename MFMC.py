import time
import pickle
import numpy as np
from vis_gym import *

gui_flag = False # Set to True to enable the game state visualization
setup(GUI=gui_flag)
env = game # Gym environment already initialized within vis_gym.py

env.render() # Uncomment to print game state info

def hash(obs):
	x,y = obs['player_position']
	h = obs['player_health']
	g = obs['guard_in_cell']
	if not g:
		g = 0
	else:
		g = int(g[-1])

	return x*(5*3*5) + y*(3*5) + h*5 + g

'''

Complete the function below to do the following:

	1. Run a specified number of episodes of the game (argument num_episodes). An episode refers to starting in some initial
	   configuration and taking actions until a terminal state is reached.
	2. Instead of saving all gameplay history, maintain and update Q-values for each state-action pair that your agent encounters in a dictionary.
	3. Use the Q-values to select actions in an epsilon-greedy manner. Refer to assignment instructions for a refresher on this.
	4. Update the Q-values using the Q-learning update rule. Refer to assignment instructions for a refresher on this.

	Some important notes:
		
		- The state space is defined by the player's position (x,y), the player's health (h), and the guard in the cell (g).
		
		- To simplify the representation of the state space, each state may be hashed into a unique integer value using the hash function provided above.
		  For instance, the observation {'player_position': (1, 2), 'player_health': 2, 'guard_in_cell='G4'} 
		  will be hashed to 1*5*3*5 + 2*3*5 + 2*5 + 4 = 119. There are 375 unique states.

		- Your Q-table should be a dictionary with the following format:

				- Each key is a number representing the state (hashed using the provided hash() function), and each value should be an np.array
				  of length equal to the number of actions (initialized to all zeros).

				- This will allow you to look up Q(s,a) as Q_table[state][action], as well as directly use efficient numpy operators
				  when considering all actions from a given state, such as np.argmax(Q_table[state]) within your Bellman equation updates.

				- The autograder also assumes this format, so please ensure you format your code accordingly.
  
		  Please do not change this representation of the Q-table.
		
		- The four actions are: 0 (UP), 1 (DOWN), 2 (LEFT), 3 (RIGHT), 4 (FIGHT), 5 (HIDE)

		- Don't forget to reset the environment to the initial configuration after each episode by calling:
		  obs, reward, done, info = env.reset()

		- The value of eta is unique for every (s,a) pair, and should be updated as 1/(1 + number of updates to Q_opt(s,a)).

		- The value of epsilon is initialized to 1. You are free to choose the decay rate.
		  No default value is specified for the decay rate, experiment with different values to find what works.

		- To refresh the game screen if using the GUI, use the refresh(obs, reward, done, info) function, with the 'if gui_flag:' condition.
		  Example usage below. This function should be called after every action.
		  if gui_flag:
		      refresh(obs, reward, done, info)  # Update the game screen [GUI only]

	Finally, return the dictionary containing the Q-values (called Q_table).

'''

def Q_learning(num_episodes=10000, gamma=0.9, epsilon=1, decay_rate=0.999):
	"""
	Run Q-learning algorithm for a specified number of episodes.

    Parameters:
    - num_episodes (int): Number of episodes to run.
    - gamma (float): Discount factor.
    - epsilon (float): Exploration rate.
    - decay_rate (float): Rate at which epsilon decays. Epsilon is decayed as epsilon = epsilon * decay_rate after each episode.

    Returns:
    - Q_table (dict): Dictionary containing the Q-values for each state-action pair.
    """
	# Q-table and number of updates initialization
	Q_table = {s: np.zeros(env.action_space.n) for s in range(5*(5*3*5) + 5*(3*5) + 3*5 + 5)}
	num_updates = {s: np.zeros(env.action_space.n) for s in range(5*(5*3*5) + 5*(3*5) + 3*5 + 5)} # for eta calculation
	start = time.time()

	for i in range(num_episodes):
		obs, reward, done, info = env.reset()
		done = False
		state = hash(obs)
		lap_start = time.time()

		# added max step for easy exit when infinite looping
		while not done:
			if np.random.uniform(0,1) < epsilon:
				# random action
				# action = env.action_space.sample()
				action = np.random.randint(0, 4)
			else:
				# maximizing action
				action = np.argmax(Q_table[state])

			# next state, given chosen action
			next_obs, reward, done, info = env.step(action)
			next_state = hash(next_obs)
			guard = next_obs['guard_in_cell']

			# to avoid infinite loop, implemented action space limiting
			if guard is not None:
				if np.random.uniform(0, 1) < epsilon:
					# random action
					# action = env.action_space.sample()
					action = np.random.randint(4,6)
				else:
					# maximizing action
					action = np.argmax(Q_table[state])

				if action < 4:
					# Q-learning failed to UP, DOWN, LEFT, RIGHT, leading to infinite loop.
					# action = np.random.randint(4, 6)
					action = 5

				next_obs, reward, done, info = env.step(action)
				next_state = hash(next_obs)

			# eta calculation
			num_updates[state][action] += 1
			eta = 1 / (1 + num_updates[state][action])

			# Q update
			Q_table[state][action] = (1 - eta) * Q_table[state][action] + eta * (reward + gamma * np.max(Q_table[next_state]))

			state = next_state

		# introduced epsilon lower bound when decaying
		if epsilon > 0.0485: # 0.0485
			epsilon *= decay_rate

		# performance metrics
		if i%1000 == 0:
			end = time.time()
			duration = end - start
			lap_duration = end - lap_start
			print(i, f'{duration//60}:{duration%60}', lap_duration)

	return Q_table

decay_rate = 0.9991

Q_table = Q_learning(num_episodes=1000000, gamma=0.9, epsilon=1, decay_rate=decay_rate) # Run Q-learning

# Save the Q-table dict to a file
with open('Q_table.pickle', 'wb') as handle:
    pickle.dump(Q_table, handle, protocol=pickle.HIGHEST_PROTOCOL)


'''
Uncomment the code below to play an episode using the saved Q-table. Useful for debugging/visualization.

Comment before final submission or autograder may fail.
'''

# Q_table = np.load('Q_table.pickle', allow_pickle=True)
# scores = []
#
# for i in range(100000):
# 	obs, reward, done, info = env.reset()
# 	total_reward = 0
# 	while not done:
# 		state = hash(obs)
# 		# action = max(Q_table[state], key=Q_table[state].get)
# 		action = np.argmax(Q_table[state])
# 		obs, reward, done, info = env.step(action)
# 		total_reward += reward
# 		# print(info)
# 		if gui_flag:
# 			refresh(obs, reward, done, info)  # Update the game screen [GUI only]
# 	scores.append(total_reward)
#
# 	if i%10000 == 0:
# 		print(i, sum(scores)/len(scores))
#
# # print("Total reward:", total_reward)
# print("Avg Score: ", sum(scores)/len(scores))
#
# from collections import defaultdict
# import math
# counter = defaultdict(int)
# for s in scores:
# 	counter[math.ceil(s/1000)*1000] += 1
# print(counter)
#
# import matplotlib.pyplot as plt
# y = counter.values()
# labels = counter.keys()
# plt.pie(y,labels=labels)
# plt.show()
#
# # Close the
# env.close() # Close the environment


