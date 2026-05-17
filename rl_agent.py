import torch
import torch.nn as nn
import torch.optim as optim
import random
import numpy as np

class ContainmentRLAgent(nn.Module):
    """
    A lightweight Deep Q-Network (DQN) agent that learns to optimize 
    network containment by balancing security (quarantine) vs availability (latency/connectivity).
    """
    def __init__(self, state_dim=5, action_dim=2, lr=0.01):
        super(ContainmentRLAgent, self).__init__()
        # State: [u_threat, v_threat, is_critical_path, gnn_q_prob, current_latency]
        # Action: 0 (Keep Link), 1 (Cut Link)
        self.q_net = nn.Sequential(
            nn.Linear(state_dim, 16),
            nn.ReLU(),
            nn.Linear(16, action_dim)
        )
        self.optimizer = optim.Adam(self.q_net.parameters(), lr=lr)
        self.criterion = nn.MSELoss()
        
        self.gamma = 0.95
        self.epsilon = 0.2  # Exploration rate (20% random exploration initially)
        self.memory = []    # Replay buffer (state, action, reward, next_state)

    def forward(self, x):
        return self.q_net(x)

    def select_action(self, state_tensor, explore=True):
        """
        Epsilon-greedy action selection.
        """
        if explore and random.random() < self.epsilon:
            # Random exploration
            return random.choice([0, 1])
        
        with torch.no_grad():
            q_values = self.q_net(state_tensor)
            return torch.argmax(q_values).item()

    def store_transition(self, state, action, reward):
        """
        Stores step experience. We use a simplified 1-step online RL without next_state
        for immediate contextual bandit-style learning.
        """
        self.memory.append((state, action, reward))
        if len(self.memory) > 1000:
            self.memory.pop(0)

    def optimize_model(self, batch_size=16):
        """
        Experience replay optimization.
        """
        if len(self.memory) < batch_size:
            return 0.0

        batch = random.sample(self.memory, batch_size)
        states, actions, rewards = zip(*batch)
        
        states = torch.stack(states)
        actions = torch.tensor(actions, dtype=torch.int64).unsqueeze(1)
        rewards = torch.tensor(rewards, dtype=torch.float32).unsqueeze(1)
        
        # Current Q values
        q_values = self.q_net(states).gather(1, actions)
        
        # Target Q values (Immediate reward formulation for contextual bandit)
        target_q_values = rewards
        
        loss = self.criterion(q_values, target_q_values)
        
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        # Decay epsilon slightly
        self.epsilon = max(0.05, self.epsilon * 0.99)
        
        return loss.item()
