import os
import random
from dataclasses import dataclass
import time
from typing import Optional
import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import tyro
from torch.distributions.normal import Normal
from torch.distributions.dirichlet import Dirichlet
from torch.utils.tensorboard import SummaryWriter
# sys path hacks
import sys
current_dir = os.path.dirname(os.path.realpath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)
sys.path.append(current_dir)
from simulation.market_gym import Market 

@dataclass
class Args:
    # other options dirichlet, normal
    exp_name: str = 'log_normal'
    # exp_name: str = 'dirichlet'
    # exp_name: str = 'log_normal_learn_std'
    # exp_name: str = 'dirichlet'
    tag: Optional[str] = None
    """additional tag for the experiment, should be string type"""
    seed: int = 0
    """seed of the experiment"""
    eval_seed: int = 100
    """seed for evaluation"""
    bilateral: bool = False
    """if toggled, use bilateral market-making agent (BilateralAgentLogisticNormal)"""
    attention: bool = False
    """if toggled, use LOB self-attention encoder (BilateralAgentAttention) — implies bilateral"""
    attention_v4: bool = False
    """if toggled, use LOBSideAwareEncoder (BilateralAgentAttentionV4) — implies bilateral. Mutually exclusive with --attention."""
    torch_deterministic: bool = True
    """if toggled, `torch.backends.cudnn.deterministic=False"""
    cuda: bool = True
    """if toggled, cuda will be enabled by default"""
    save_model: bool = True
    """whether to save model """
    evaluate: bool = True
    """whether to evaluate the model"""
    n_eval_episodes: int = int(1e4)
    """the number of episodes to evaluate the model"""
    run_directory: str = 'runs'
    """directory for saving models"""
    run_name:  Optional[str] = None
    """to be filled at runtime, should be string type"""

    # Algorithm specific arguments
    drop_feature: Optional[str] = 'drift'
    '''feature to be dropped from observation, can be "volume", "order_info", "drift", "None" or None'''
    env_type: str = "strategic"
    """the id of the environment: noise, flow, strategic"""
    num_lots: int = 20
    """the number of lots"""
    maker_rebate: float = 0.0002
    """maker rebate rate on notional value for passive limit fills (~2 bps, 0.0 to disable)"""
    taker_fee: float = 0.0003
    """taker fee rate on notional value for aggressive market orders (~3 bps, 0.0 to disable)"""
    terminal_time: int = 150
    """the terminal time for the execution agent"""
    time_delta: int = 15
    """the time delta for the execution agent (150/15 = 10 steps per episode)"""
    total_timesteps: int = 200 * 128 * 100
    """total timesteps of the experiments (iterations * num_envs * num_steps)"""
    learning_rate: float = 5e-4
    """the learning rate of the optimizer"""
    num_envs: int = 128
    """the number of parallel game environments"""
    num_steps: int = 100
    """the number of steps to run in each environment per policy rollout"""
    anneal_lr: bool = False
    """Toggle learning rate annealing for policy and value networks"""
    gamma: float = 1.0
    """the discount factor gamma"""
    # do additional test here with gae_lambda = 0.95
    gae_lambda: float = 1.0
    """the lambda for the general advantage estimation"""
    num_minibatches: int = 4
    """the number of mini-batches"""
    update_epochs: int = 4
    """the K epochs to update the policy"""
    norm_adv: bool = True
    """Toggles advantages normalization"""
    clip_coef: float = 0.2
    """the surrogate clipping coefficient"""
    clip_vloss: bool = False
    """Toggles whether or not to use a clipped loss for the value function, as per the paper."""
    ent_coef: float = 0.01
    """coefficient of the entropy"""
    vf_coef: float = 0.5
    """coefficient of the value function"""
    max_grad_norm: float = 0.5
    """the maximum norm for the gradient clipping"""
    target_kl: float = None
    """the target KL divergence threshold"""

    # to be filled in runtime
    batch_size: int = 0
    """the batch size (computed in runtime)"""
    minibatch_size: int = 0
    """the mini-batch size (computed in runtime)"""
    num_iterations: int = 0
    """the number of iterations (computed in runtime)"""

def make_env(config):
    def thunk():
        return Market(config)
    return thunk

class PinnedMemoryBuffer:
    """Helper class for efficient CPU↔GPU transfers using pinned memory"""
    def __init__(self, num_envs, obs_shape, device, enable_async=True):
        self.device = device
        self.enable_async = enable_async
        self.stream = torch.cuda.Stream(device) if enable_async and device.type == 'cuda' else None

        # Pre-allocate pinned CPU buffers
        self.obs_buffer = torch.zeros(
            num_envs, *obs_shape,
            dtype=torch.float32,
            pin_memory=(device.type == 'cuda')
        )
        self.reward_buffer = torch.zeros(
            num_envs,
            dtype=torch.float32,
            pin_memory=(device.type == 'cuda')
        )
        self.done_buffer = torch.zeros(
            num_envs,
            dtype=torch.float32,
            pin_memory=(device.type == 'cuda')
        )

    def transfer_to_device(self, obs_np, reward_np, done_np):
        """Transfer data from CPU (NumPy) to GPU with optional async"""
        # Copy numpy arrays to pinned memory
        self.obs_buffer.copy_(torch.from_numpy(obs_np), non_blocking=True)
        self.reward_buffer.copy_(torch.from_numpy(reward_np), non_blocking=True)
        self.done_buffer.copy_(torch.from_numpy(done_np), non_blocking=True)

        # Transfer to GPU
        if self.stream is not None:
            with torch.cuda.stream(self.stream):
                obs_gpu = self.obs_buffer.to(self.device, non_blocking=True)
                reward_gpu = self.reward_buffer.to(self.device, non_blocking=True)
                done_gpu = self.done_buffer.to(self.device, non_blocking=True)
        else:
            obs_gpu = self.obs_buffer.to(self.device, non_blocking=True)
            reward_gpu = self.reward_buffer.to(self.device, non_blocking=True)
            done_gpu = self.done_buffer.to(self.device, non_blocking=True)

        return obs_gpu, reward_gpu, done_gpu

    def synchronize(self):
        """Ensure all async transfers complete"""
        if self.stream is not None:
            self.stream.synchronize()

def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    if hasattr(layer, 'weight') and layer.weight is not None:
        if layer.weight.dim() >= 2:
            torch.nn.init.orthogonal_(layer.weight, std)
    if hasattr(layer, 'bias') and layer.bias is not None:
        torch.nn.init.constant_(layer.bias, bias_const)
    return layer

class Agent(nn.Module):
    def __init__(self, envs):
        n_hidden_units = 128 
        super().__init__()
        # critic network with 2 hidden layers
        self.critic = nn.Sequential(
            layer_init(nn.Linear(np.array(envs.single_observation_space.shape).prod(), n_hidden_units)),
            nn.Tanh(),
            layer_init(nn.Linear(n_hidden_units, n_hidden_units)),
            nn.Tanh(),
            layer_init(nn.Linear(n_hidden_units, 1), std=1.0),
        )
        # action network with 2 hidden layers
        self.actor_mean = nn.Sequential(
            layer_init(nn.Linear(np.array(envs.single_observation_space.shape).prod(), n_hidden_units)),
            nn.Tanh(),
            layer_init(nn.Linear(n_hidden_units, n_hidden_units)),
            nn.Tanh(),
            # this is different than the logistic normal agent, no -1 here 
            layer_init(nn.Linear(n_hidden_units, np.prod(envs.single_action_space.shape)), std=1e-5),
        )
        # still use the same bias logic in the last layer [-1,-1, ... , -1, 1]
        x = -1.0*torch.ones(np.prod(envs.single_action_space.shape))
        x[-1] = 1.0
        self.actor_mean[-1].bias.data.copy_(x)
        # variance is scaled manually during training
        self.variance = 1.0 
        
    def get_value(self, x):
        return self.critic(x)

    def get_action_and_value(self, x, action=None):
        action_mean = self.actor_mean(x)        
        action_std = torch.ones_like(action_mean)*self.variance
        probs = Normal(action_mean, action_std)
        if action is None:
            action = probs.sample()
        return action, probs.log_prob(action).sum(1), probs.entropy().sum(1), self.critic(x)

class AgentLogisticNormal(nn.Module):
    def __init__(self, envs, variance_scaling=True):
        n_hidden_units = 128 
        super().__init__()
        # critic network with 2 hidden layers
        self.critic = nn.Sequential(
            layer_init(nn.Linear(np.array(envs.single_observation_space.shape).prod(), n_hidden_units)),
            nn.Tanh(),
            layer_init(nn.Linear(n_hidden_units, n_hidden_units)),
            nn.Tanh(),
            layer_init(nn.Linear(n_hidden_units, 1), std=1.0),
        )
        # action network with 2 hidden layers
        self.actor_mean = nn.Sequential(
            layer_init(nn.Linear(np.array(envs.single_observation_space.shape).prod(), n_hidden_units)),
            nn.Tanh(),
            layer_init(nn.Linear(n_hidden_units, n_hidden_units)),
            nn.Tanh(),
            layer_init(nn.Linear(n_hidden_units, np.prod(envs.single_action_space.shape)-1), std=1e-5),
        )
        # custom bias in the last layer [-1,-1, ... , -1, 1]
        x = -1.0*torch.ones(np.prod(envs.single_action_space.shape)-1)
        x[-1] = 1.0
        self.actor_mean[-1].bias.data.copy_(x)

        # variance is scaled manually during training
        self.variance_scaling = variance_scaling
        if variance_scaling: 
            self.variance = 1.0 
        else:
            self.variance = None 
            self.log_std = nn.Parameter(torch.zeros(np.prod(envs.single_action_space.shape)-1), requires_grad=True)
 
        self.apply(layer_init)

    def set_variance(self, variance: float):
        """Set scalar exploration variance for variance-scaled logistic-normal policy."""
        if not self.variance_scaling:
            raise RuntimeError("set_variance is only available when variance_scaling=True")
        v = float(variance)
        if not np.isfinite(v):
            raise ValueError(f"variance must be finite, got {variance}")
        # Keep scale strictly positive for Normal distribution stability.
        self.variance = max(v, 1e-4)

    def get_variance(self) -> float:
        """Return current scalar variance used for exploration (if enabled)."""
        if not self.variance_scaling:
            raise RuntimeError("get_variance is only available when variance_scaling=True")
        return float(self.variance)

    def check_parameters(self):
        """Returns True if any parameters in the model are NaN."""
        for name, param in self.named_parameters():
            if torch.isnan(param).any():
                return True, name
        return False, None

    def get_trunk_out(self, x):
        return self.critic(x)

    def get_value(self, x):
        return self.critic(x)

    def get_action_and_value(self, x, action=None, deterministic=False):
        action_mean = self.actor_mean(x)        
        if self.variance_scaling:
            action_std = torch.ones_like(action_mean)*self.variance
        else:   
            action_std = self.log_std.expand_as(action_mean)
            action_std = torch.exp(action_std)
        probs = Normal(action_mean, action_std)
        with torch.no_grad():
            if action is None:
                # sample base action, then apply logistic transformation, a = h(v)
                base_action = probs.sample()
                z = 1 + torch.sum(torch.exp(base_action), dim=1, keepdim=True)
                action = torch.exp(base_action)/z
                action = torch.cat((action, 1/z), dim=1)
            else:
                # use inverse logistic transform to get the base action v = h^{-1}(a)
                last_component = action[:,-1].reshape(-1,1)
                base_action = torch.log(action[:,:-1]/last_component)
        return action, probs.log_prob(base_action).sum(1), probs.entropy().sum(1), self.critic(x)

    def deterministic_action(self, x):
        # 
        # use mean base action, then apply logistic transformation, a = h(v)
        action_mean = self.actor_mean(x)        
        with torch.no_grad():
            # final_var = 0.32**2
            # base_action = action_mean + 0.5*final_var
            ## ADDING FINAL VARIANCE. SEE BELOW 
            base_action = action_mean
            z = 1 + torch.sum(torch.exp(base_action), dim=1, keepdim=True)
            action = torch.exp(base_action)/z
            action = torch.cat((action, 1/z), dim=1)
        return action
        

class DirichletAgent(nn.Module):
    def __init__(self, envs):         
        n_hidden_units = 128
        super().__init__()
        self.critic = nn.Sequential(
            layer_init(nn.Linear(np.array(envs.single_observation_space.shape).prod(), n_hidden_units)),
            nn.Tanh(),
            layer_init(nn.Linear(n_hidden_units, n_hidden_units)),
            nn.Tanh(),
            layer_init(nn.Linear(n_hidden_units, 1), std=1.0),
        )    
        self.actor_mean = nn.Sequential(
            layer_init(nn.Linear(np.array(envs.single_observation_space.shape).prod(), n_hidden_units)),
            nn.Tanh(),
            layer_init(nn.Linear(n_hidden_units, n_hidden_units)),
            nn.Tanh(),
            # the last term scales the weights ! 
            layer_init(nn.Linear(n_hidden_units, np.prod(envs.single_action_space.shape)), std=1e-5),
        )

        # custom bias such that output after activation is [1,1,...,1,10]
        x = torch.log(torch.exp(torch.ones(np.prod(envs.single_action_space.shape)))-1)
        x[-1] = torch.log(torch.exp(torch.tensor(10.0))-1) 
        self.actor_mean[-1].bias.data.copy_(x)
        # print('Dirichlet agent initialized with bias ', self.actor_mean[-1].bias.data)
        # print(f'bias after softplus activation: {torch.nn.functional.softplus(self.actor_mean[-1].bias.data)}')
        # self.actor_var_scale = nn.Parameter(torch.tensor(-1.0), requires_grad=True)
        # self.actor_var_scale = 1e-1
    
    def get_action_and_value(self, state, action=None): 
        mean = torch.nn.functional.softplus(self.actor_mean(state))  
        # print('Mean after softplus activation:', mean[0].detach().cpu().numpy())
        # scale = torch.nn.functional.softplus(self.actor_var_scale) + 1e-5
        # scale = 1e-5
        if torch.isnan(state).any():
            print("State contains NaN", state)
        if torch.isnan(mean).any():
            print("Mean contains Nan, state is ", mean)
        # if torch.isnan(scale).any():
        #     print("Scale contains NaNs:", scale)
        # scale =x 1e-5
        # concentrations = mean*scale 
        # concentrations = mean
        # concentrations = mean*sclae
        # probs = Dirichlet(mean)
        probs = Dirichlet(mean)
        if action is None:
            action = probs.sample()
        return action, probs.log_prob(action), probs.variance, self.critic(state)

    def get_value(self, state):
        return self.critic(state)
    
    def deterministic_action(self, state):
        # get concentration parameters from the network
        mean = torch.nn.functional.softplus(self.actor_mean(state))
        return mean / torch.sum(mean, dim=1, keepdim=True)


class LOBTemporalCrossAttentionEncoder(nn.Module):
    """LOB encoder with temporal cross-attention and asymmetric bid/ask cross-attention.

    Design:
        1. Embed current LOB levels as tokens → self-attention across levels
        2. Cross-attend current tokens over 3-step history → temporal context
        3. Bid query and Ask query each independently cross-attend the enriched
           tokens → asymmetric bid/ask embeddings (inventory-skew aware)
        4. Output: concat([bid_emb, ask_emb]) of shape (batch, 2*d_model)

    Why this helps:
        - Temporal cross-attention: "how has level 1 changed over last 3 steps?"
        - Asymmetric cross-attention: bid policy focuses on different LOB levels
          than ask policy (e.g., best-ask depth matters more for bid sizing)
        - Shared embed weights across time keep parameter count low

    Reference: TLOB (Berti et al. 2025), Cross-Attention LOB variants
    """

    def __init__(self, n_levels=5, features_per_level=2, d_model=64, n_heads=2,
                 ffn_dim=128, dropout=0.1, history_len=3):
        super().__init__()
        self.n_levels = n_levels
        self.d_model = d_model
        self.history_len = history_len
        self.output_dim = 2 * d_model  # bid_emb + ask_emb

        # Shared embedding: used for both current and history tokens
        self.embed = layer_init(nn.Linear(features_per_level, d_model))

        # Sinusoidal level positional encoding (shared across time)
        pe_level = torch.zeros(n_levels, d_model)
        pos = torch.arange(0, n_levels, dtype=torch.float).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe_level[:, 0::2] = torch.sin(pos * div)
        pe_level[:, 1::2] = torch.cos(pos * div)
        self.register_buffer('pe_level', pe_level.unsqueeze(0))  # (1, K, d)

        # Learned time positional encoding for history steps (history_len slots)
        self.pe_time = nn.Embedding(history_len, d_model)

        # 1. Self-attention across current LOB levels
        self.level_self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm_self = nn.LayerNorm(d_model)
        self.ffn_self = nn.Sequential(
            layer_init(nn.Linear(d_model, ffn_dim)),
            nn.GELU(),
            layer_init(nn.Linear(ffn_dim, d_model)),
        )
        self.norm_ffn = nn.LayerNorm(d_model)

        # 2. Temporal cross-attention: current levels (Q) attend over history (K, V)
        self.temporal_cross_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm_temporal = nn.LayerNorm(d_model)
        self.ffn_temporal = nn.Sequential(
            layer_init(nn.Linear(d_model, ffn_dim)),
            nn.GELU(),
            layer_init(nn.Linear(ffn_dim, d_model)),
        )
        self.norm_ffn_temporal = nn.LayerNorm(d_model)

        # 3a. Bid cross-attention: learned query attends enriched LOB tokens
        self.bid_query = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.bid_cross_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)

        # 3b. Ask cross-attention: separate learned query
        self.ask_query = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.ask_cross_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)

    def forward(self, lob_now, lob_history, history_mask=None):
        """
        Args:
            lob_now:     (batch, K, 2)           — current LOB snapshot
            lob_history: (batch, history_len, K, 2) — past T snapshots, oldest first
            history_mask: (batch, T*K) bool or None — True = ignore this history token
        Returns:
            embedding: (batch, 2*d_model)  — [bid_emb | ask_emb]
        """
        batch = lob_now.shape[0]

        # --- Embed current tokens ---
        x = self.embed(lob_now) + self.pe_level          # (batch, K, d)

        # --- 1. Self-attention across levels (Pre-LN) ---
        x_norm = self.norm_self(x)
        sa_out, _ = self.level_self_attn(x_norm, x_norm, x_norm)
        x = x + sa_out
        x = x + self.ffn_self(self.norm_ffn(x))          # (batch, K, d)

        # --- 2. Temporal cross-attention ---
        # Embed history: (batch, T, K, 2) → (batch, T*K, d)
        T = self.history_len
        hist_flat = lob_history.view(batch * T, self.n_levels, -1)   # (B*T, K, 2)
        hist_emb = self.embed(hist_flat)                               # (B*T, K, d)
        hist_emb = hist_emb + self.pe_level                            # level PE
        # Add time PE: step t gets embedding pe_time[t], broadcast over K levels
        time_idx = torch.arange(T, device=lob_now.device)             # (T,)
        time_pe = self.pe_time(time_idx)                               # (T, d)
        time_pe = time_pe.unsqueeze(1).expand(-1, self.n_levels, -1)  # (T, K, d)
        time_pe = time_pe.unsqueeze(0).expand(batch, -1, -1, -1)      # (B, T, K, d)
        hist_emb = hist_emb.view(batch, T, self.n_levels, self.d_model) + time_pe
        hist_tokens = hist_emb.view(batch, T * self.n_levels, self.d_model)  # (B, T*K, d)

        # Cross-attend: current levels query over history (Pre-LN)
        # When ALL history is masked (step 0), skip cross-attention entirely
        # so the residual connection is a clean identity (no NaN gradients).
        x_norm = self.norm_temporal(x)
        if history_mask is not None and history_mask.all(dim=1).any():
            # Mixed batch: some samples have all history masked, others don't
            all_masked = history_mask.all(dim=1)  # (batch,)
            ca_out = torch.zeros_like(x_norm)
            if not all_masked.all():
                # Only run cross-attention on samples with valid history
                valid_idx = (~all_masked).nonzero(as_tuple=True)[0]
                ca_valid, _ = self.temporal_cross_attn(
                    x_norm[valid_idx], hist_tokens[valid_idx], hist_tokens[valid_idx],
                    key_padding_mask=history_mask[valid_idx]
                )
                ca_out[valid_idx] = ca_valid
        else:
            ca_out, _ = self.temporal_cross_attn(
                x_norm, hist_tokens, hist_tokens, key_padding_mask=history_mask
            )
        x = x + ca_out
        x = x + self.ffn_temporal(self.norm_ffn_temporal(x))          # (batch, K, d)

        # --- 3. Asymmetric bid/ask cross-attention ---
        bid_q = self.bid_query.expand(batch, -1, -1)                  # (batch, 1, d)
        ask_q = self.ask_query.expand(batch, -1, -1)                  # (batch, 1, d)

        bid_emb, _ = self.bid_cross_attn(bid_q, x, x)                # (batch, 1, d)
        ask_emb, _ = self.ask_cross_attn(ask_q, x, x)                # (batch, 1, d)

        return torch.cat([bid_emb.squeeze(1), ask_emb.squeeze(1)], dim=-1)  # (batch, 2*d)

    @torch.no_grad()
    def get_attention_maps(self, lob_now, lob_history, history_mask=None):
        """Extract attention weights for visualization.

        Returns:
            dict with:
                'level_self_attn':   (batch, n_heads, K, K)
                'temporal_cross_attn': (batch, n_heads, K, T*K)
                'bid_cross_attn':    (batch, 1, K)
                'ask_cross_attn':    (batch, 1, K)
        """
        self.eval()
        batch = lob_now.shape[0]
        T = self.history_len

        x = self.embed(lob_now) + self.pe_level
        x_norm = self.norm_self(x)
        sa_out, sa_w = self.level_self_attn(x_norm, x_norm, x_norm,
                                             need_weights=True, average_attn_weights=False)
        x = x + sa_out
        x = x + self.ffn_self(self.norm_ffn(x))

        hist_flat = lob_history.view(batch * T, self.n_levels, -1)
        hist_emb = self.embed(hist_flat) + self.pe_level
        time_idx = torch.arange(T, device=lob_now.device)
        time_pe = self.pe_time(time_idx).unsqueeze(1).expand(-1, self.n_levels, -1)
        time_pe = time_pe.unsqueeze(0).expand(batch, -1, -1, -1)
        hist_emb = hist_emb.view(batch, T, self.n_levels, self.d_model) + time_pe
        hist_tokens = hist_emb.view(batch, T * self.n_levels, self.d_model)

        x_norm = self.norm_temporal(x)
        ca_out, ca_w = self.temporal_cross_attn(x_norm, hist_tokens, hist_tokens,
                                                 need_weights=True, average_attn_weights=False,
                                                 key_padding_mask=history_mask)
        ca_out = torch.nan_to_num(ca_out, nan=0.0)
        x = x + ca_out
        x = x + self.ffn_temporal(self.norm_ffn_temporal(x))

        bid_q = self.bid_query.expand(batch, -1, -1)
        ask_q = self.ask_query.expand(batch, -1, -1)
        _, bid_w = self.bid_cross_attn(bid_q, x, x, need_weights=True)
        _, ask_w = self.ask_cross_attn(ask_q, x, x, need_weights=True)

        return {
            'level_self_attn':     sa_w,    # (batch, n_heads, K, K)
            'temporal_cross_attn': ca_w,    # (batch, n_heads, K, T*K)
            'bid_cross_attn':      bid_w,   # (batch, 1, K)
            'ask_cross_attn':      ask_w,   # (batch, 1, K)
        }


class LOBSideAwareEncoder(nn.Module):
    """LOB encoder with side-aware tokenization to fix attention collapse.

    Key differences from LOBTemporalCrossAttentionEncoder (v3):
    - 10 tokens (5 bid + 5 ask) instead of 5 mixed [bid_vol, ask_vol] tokens
    - Learned side embedding distinguishes bid (0) vs ask (1) side
    - d_model=32, n_heads=1 (TLOB: 1 head sufficient for small sequences)
    - Mean pooling output instead of collapsed bid/ask cross-attention queries
    - features_per_level=1 (scalar volume per token)

    References: TLOB (Berti 2025), DeepLOB (Zhang 2019), LiT (Xiao 2025)
    """

    def __init__(self, n_levels=5, d_model=32, n_heads=1,
                 ffn_dim=64, dropout=0.0, history_len=3):
        super().__init__()
        self.n_levels = n_levels
        self.n_tokens = 2 * n_levels       # bid tokens + ask tokens
        self.d_model = d_model
        self.history_len = history_len
        self.output_dim = d_model          # single pooled embedding

        # Embed each scalar volume → d_model
        self.embed = layer_init(nn.Linear(1, d_model))

        # Sinusoidal level PE over 2*K positions (0..2K-1)
        # Note: d_model must be even for this construction
        pe = torch.zeros(self.n_tokens, d_model)
        pos = torch.arange(0, self.n_tokens, dtype=torch.float).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer('pe_level', pe.unsqueeze(0))  # (1, 2K, d)

        # Learned side embedding: 0=bid, 1=ask
        self.side_embed = nn.Embedding(2, d_model)
        # side_ids: [0,0,0,0,0,1,1,1,1,1] for K=5
        side_ids = torch.cat([torch.zeros(n_levels, dtype=torch.long),
                               torch.ones(n_levels, dtype=torch.long)], dim=0)
        self.register_buffer('side_ids', side_ids)  # (2K,)

        # Learned time PE for history steps
        self.pe_time = nn.Embedding(history_len, d_model)

        # 1. Self-attention across 2K current tokens
        self.level_self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm_self = nn.LayerNorm(d_model)
        self.ffn_self = nn.Sequential(
            layer_init(nn.Linear(d_model, ffn_dim)),
            nn.GELU(),
            layer_init(nn.Linear(ffn_dim, d_model)),
        )
        self.norm_ffn_self = nn.LayerNorm(d_model)

        # 2. Temporal cross-attention: current 2K tokens (Q) attend history (K, V)
        self.temporal_cross_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm_temporal = nn.LayerNorm(d_model)
        self.ffn_temporal = nn.Sequential(
            layer_init(nn.Linear(d_model, ffn_dim)),
            nn.GELU(),
            layer_init(nn.Linear(ffn_dim, d_model)),
        )
        self.norm_ffn_temporal = nn.LayerNorm(d_model)

    def _embed_lob(self, lob_snap: torch.Tensor) -> torch.Tensor:
        """Embed a LOB snapshot into side-aware tokens.

        Args:
            lob_snap: (batch, K, 2)  — [..., 0]=bid_vol, [..., 1]=ask_vol
        Returns:
            tokens: (batch, 2K, d_model)
        """
        bid_vols = lob_snap[:, :, 0:1]   # (batch, K, 1)
        ask_vols = lob_snap[:, :, 1:2]   # (batch, K, 1)
        vols = torch.cat([bid_vols, ask_vols], dim=1)  # (batch, 2K, 1)
        tokens = self.embed(vols)                       # (batch, 2K, d)
        tokens = tokens + self.pe_level                 # level PE
        side_pe = self.side_embed(self.side_ids)        # (2K, d)
        tokens = tokens + side_pe.unsqueeze(0)          # side PE
        return tokens

    def forward(self, lob_now, lob_history, history_mask=None):
        """
        Args:
            lob_now:      (batch, K, 2)
            lob_history:  (batch, T, K, 2)  — oldest first
            history_mask: (batch, T*2K) bool or None — True = ignore
        Returns:
            embedding: (batch, d_model)
        """
        batch = lob_now.shape[0]
        T = self.history_len
        n_tok = self.n_tokens  # 2K

        # --- Embed current tokens ---
        x = self._embed_lob(lob_now)   # (batch, 2K, d)

        # --- 1. Self-attention across 2K current tokens (Pre-LN) ---
        x_n = self.norm_self(x)
        sa_out, _ = self.level_self_attn(x_n, x_n, x_n)
        x = x + sa_out
        x = x + self.ffn_self(self.norm_ffn_self(x))

        # --- 2. Temporal cross-attention ---
        # Build history tokens: (batch, T, K, 2) → (batch, T*2K, d)
        hist_flat = lob_history.view(batch * T, self.n_levels, 2)
        hist_tok = self._embed_lob(hist_flat)                            # (B*T, 2K, d)
        time_idx = torch.arange(T, device=lob_now.device)
        time_pe = self.pe_time(time_idx)                                 # (T, d)
        time_pe = time_pe.unsqueeze(1).expand(-1, n_tok, -1)            # (T, 2K, d)
        time_pe = time_pe.unsqueeze(0).expand(batch, -1, -1, -1)        # (B, T, 2K, d)
        hist_tok = hist_tok.view(batch, T, n_tok, self.d_model) + time_pe
        hist_tokens = hist_tok.view(batch, T * n_tok, self.d_model)     # (B, T*2K, d)

        x_n = self.norm_temporal(x)
        if history_mask is not None and history_mask.all(dim=1).any():
            all_masked = history_mask.all(dim=1)
            ca_out = torch.zeros_like(x_n)
            if not all_masked.all():
                valid_idx = (~all_masked).nonzero(as_tuple=True)[0]
                ca_valid, _ = self.temporal_cross_attn(
                    x_n[valid_idx], hist_tokens[valid_idx], hist_tokens[valid_idx],
                    key_padding_mask=history_mask[valid_idx],
                )
                ca_out[valid_idx] = ca_valid
        else:
            ca_out, _ = self.temporal_cross_attn(
                x_n, hist_tokens, hist_tokens, key_padding_mask=history_mask,
            )
        x = x + ca_out
        x = x + self.ffn_temporal(self.norm_ffn_temporal(x))

        # --- 3. Mean pooling over 2K tokens → (batch, d_model) ---
        return x.mean(dim=1)

    @torch.no_grad()
    def get_attention_maps(self, lob_now, lob_history, history_mask=None):
        """Return attention weights for visualization (shape-compatible with analyzer)."""
        self.eval()
        batch = lob_now.shape[0]
        T = self.history_len
        n_tok = self.n_tokens

        x = self._embed_lob(lob_now)
        x_n = self.norm_self(x)
        sa_out, sa_w = self.level_self_attn(x_n, x_n, x_n,
                                             need_weights=True, average_attn_weights=False)
        x = x + sa_out
        x = x + self.ffn_self(self.norm_ffn_self(x))

        hist_flat = lob_history.view(batch * T, self.n_levels, 2)
        hist_tok = self._embed_lob(hist_flat)
        time_idx = torch.arange(T, device=lob_now.device)
        time_pe = self.pe_time(time_idx).unsqueeze(1).expand(-1, n_tok, -1)
        time_pe = time_pe.unsqueeze(0).expand(batch, -1, -1, -1)
        hist_tok = hist_tok.view(batch, T, n_tok, self.d_model) + time_pe
        hist_tokens = hist_tok.view(batch, T * n_tok, self.d_model)

        x_n = self.norm_temporal(x)
        ca_out, ca_w = self.temporal_cross_attn(x_n, hist_tokens, hist_tokens,
                                                  need_weights=True, average_attn_weights=False,
                                                  key_padding_mask=history_mask)
        ca_out = torch.nan_to_num(ca_out, nan=0.0)
        x = x + ca_out
        x = x + self.ffn_temporal(self.norm_ffn_temporal(x))

        return {
            'level_self_attn':     sa_w,   # (batch, n_heads, 2K, 2K)
            'temporal_cross_attn': ca_w,   # (batch, n_heads, 2K, T*2K)
            'bid_cross_attn':      sa_w[:, :, :self.n_levels, :self.n_levels].mean(-1),  # proxy
            'ask_cross_attn':      sa_w[:, :, self.n_levels:, self.n_levels:].mean(-1),  # proxy
        }


class BilateralAgentAttention(nn.Module):
    """
    BILATERAL MARKET-MAKING AGENT WITH TEMPORAL CROSS-ATTENTION LOB ENCODER

    Extends BilateralAgentLogisticNormal with a LOBTemporalCrossAttentionEncoder:

        LOB levels [bid_vol, ask_vol] × K  (current step)
            → embed + level PE
            → Self-Attention across levels
            → Temporal Cross-Attention over 3-step history
            → Bid Cross-Attention (learned query) → bid_emb (d_model)
            → Ask Cross-Attention (learned query) → ask_emb (d_model)
            → concat [bid_emb | ask_emb]  (2*d_model)
        [scalar features | lob_emb] → Trunk (128-128) → Bid/Ask/Value heads

    Key improvements:
        - Temporal cross-attention: captures how LOB evolves over last 3 steps
        - Asymmetric bid/ask cross-attention: each policy head attends LOB
          independently, allowing inventory-skew-aware level weighting
        - Learned time PE for history slots (vs fixed sinusoidal)
    """

    def __init__(self, envs=None, n_levels=5, drop_feature='drift', use_ofi=False,
                 d_model=64, n_heads=2, ffn_dim=128, dropout=0.1, history_len=3,
                 variance_scaling=True, obs_dim=None, action_dim=None):
        n_hidden_units = 128
        super().__init__()

        if obs_dim is None:
            obs_dim = int(np.array(envs.single_observation_space.shape).prod())
        if action_dim is None:
            action_dim = int(np.prod(envs.single_action_space.shape)) - 1

        self.n_levels = n_levels
        self.drop_feature = drop_feature
        self.use_ofi = use_ofi
        self.history_len = history_len

        # Compute LOB volume slice indices in the flat observation vector.
        # Layout: [base | imbalance(1) | bid_vols(K) | ask_vols(K) | ofi? | ...]
        base_dim = 3 if drop_feature == 'drift' else 5
        self.bid_start = base_dim + 1
        self.bid_end = self.bid_start + n_levels
        self.ask_start = self.bid_end
        self.ask_end = self.ask_start + n_levels

        # LOB Temporal Cross-Attention Encoder
        self.lob_encoder = LOBTemporalCrossAttentionEncoder(
            n_levels=n_levels, features_per_level=2,
            d_model=d_model, n_heads=n_heads,
            ffn_dim=ffn_dim, dropout=dropout, history_len=history_len,
        )

        # Trunk input: replace raw bid+ask vols (2*K) with LOB embedding (2*d_model)
        trunk_input_dim = obs_dim - 2 * n_levels + self.lob_encoder.output_dim

        # SHARED TRUNK
        self.trunk = nn.Sequential(
            layer_init(nn.Linear(trunk_input_dim, n_hidden_units)),
            nn.LayerNorm(n_hidden_units),
            nn.Tanh(),
            layer_init(nn.Linear(n_hidden_units, n_hidden_units)),
            nn.LayerNorm(n_hidden_units),
            nn.Tanh(),
        )

        # CRITIC HEAD
        self.critic = nn.Sequential(
            layer_init(nn.Linear(n_hidden_units, 1), std=1.0),
        )

        # BID POLICY HEAD
        self.actor_mean_bid = nn.Sequential(
            layer_init(nn.Linear(n_hidden_units, action_dim), std=1e-5),
        )
        x_bid = -1.0 * torch.ones(action_dim)
        x_bid[-1] = 1.0
        self.actor_mean_bid[-1].bias.data.copy_(x_bid)

        # ASK POLICY HEAD
        self.actor_mean_ask = nn.Sequential(
            layer_init(nn.Linear(n_hidden_units, action_dim), std=1e-5),
        )
        x_ask = -1.0 * torch.ones(action_dim)
        x_ask[-1] = 1.0
        self.actor_mean_ask[-1].bias.data.copy_(x_ask)

        # VARIANCE
        self.variance_scaling = variance_scaling
        if variance_scaling:
            self.variance = 1.0
        else:
            self.log_std = nn.Parameter(torch.zeros(action_dim), requires_grad=True)

        self.apply(layer_init)

        # History buffer: managed externally via reset_history / update_history
        # Shape: (num_envs, history_len, K, 2) — stored on the same device as obs
        self._history_buf: Optional[torch.Tensor] = None
        # Per-env count of valid history steps (0..history_len)
        self._history_valid_count: Optional[torch.Tensor] = None

    # ------------------------------------------------------------------
    # History buffer management
    # ------------------------------------------------------------------

    def reset_history(self, num_envs: int, device: torch.device):
        """Zero out the rolling history buffer. Call at episode start."""
        self._history_buf = torch.zeros(
            num_envs, self.history_len, self.n_levels, 2, device=device
        )
        self._history_valid_count = torch.zeros(num_envs, dtype=torch.long, device=device)

    def update_history(self, lob_now: torch.Tensor):
        """Push current LOB snapshot into the rolling buffer (FIFO).

        Args:
            lob_now: (batch, K, 2) — current step LOB tokens
        """
        if self._history_buf is None:
            self.reset_history(lob_now.shape[0], lob_now.device)
        # Shift left: oldest step dropped, newest appended at end
        self._history_buf = torch.roll(self._history_buf, shifts=-1, dims=1)
        self._history_buf[:, -1] = lob_now.detach()
        # Increment valid count (cap at history_len)
        self._history_valid_count = torch.clamp(self._history_valid_count + 1, max=self.history_len)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _build_history_mask(self, device: torch.device):
        """Build key_padding_mask for temporal cross-attention.

        Returns (batch, T*K) bool tensor. True = ignore this history token.
        History buffer stores [oldest, ..., newest]. After `valid_count` updates,
        the last `valid_count` time slots are valid; earlier slots are zero-filled.
        """
        T = self.history_len
        K = self.n_levels
        # thresholds[t] = T - t: slot t is valid iff valid_count >= threshold
        thresholds = torch.arange(T, 0, -1, device=device)           # (T,) e.g. [3,2,1]
        # (batch, T): True where slot is INVALID (should be ignored)
        time_mask = self._history_valid_count.unsqueeze(1) < thresholds.unsqueeze(0)
        # Expand each time slot to K tokens: (batch, T) → (batch, T*K)
        return time_mask.unsqueeze(2).expand(-1, -1, K).reshape(-1, T * K)

    def _extract_lob(self, x: torch.Tensor):
        """Extract LOB tokens from flat obs. Returns (batch, K, 2)."""
        x = torch.nan_to_num(x, nan=0.0, posinf=100.0, neginf=-100.0)
        bid_vols = x[:, self.bid_start:self.bid_end]
        ask_vols = x[:, self.ask_start:self.ask_end]
        return torch.stack([bid_vols, ask_vols], dim=-1)  # (batch, K, 2)

    def _encode_obs(self, x: torch.Tensor):
        """Encode obs using temporal cross-attention LOB encoder."""
        x = torch.nan_to_num(x, nan=0.0, posinf=100.0, neginf=-100.0)
        lob_now = self._extract_lob(x)                          # (batch, K, 2)

        # Ensure history buffer exists and matches batch size
        if self._history_buf is None or self._history_buf.shape[0] != x.shape[0]:
            self.reset_history(x.shape[0], x.device)

        history_mask = self._build_history_mask(lob_now.device)
        lob_emb = self.lob_encoder(lob_now, self._history_buf, history_mask)  # (batch, 2*d)

        # Update rolling buffer with current step
        self.update_history(lob_now)

        # Reconstruct: [scalar_features | lob_emb | features_after_ask]
        before = x[:, :self.bid_start]
        after = x[:, self.ask_end:]
        return torch.cat([before, lob_emb, after], dim=1)

    @torch.no_grad()
    def get_attention_maps(self, x):
        """Extract attention maps for visualization.

        Args:
            x: raw flat observation tensor (batch, obs_dim)
        Returns:
            dict — see LOBTemporalCrossAttentionEncoder.get_attention_maps()
        """
        x = torch.nan_to_num(x, nan=0.0, posinf=100.0, neginf=-100.0)
        lob_now = self._extract_lob(x)
        if self._history_buf is None or self._history_buf.shape[0] != x.shape[0]:
            self.reset_history(x.shape[0], x.device)
        history_mask = self._build_history_mask(lob_now.device)
        return self.lob_encoder.get_attention_maps(lob_now, self._history_buf, history_mask)

    def set_variance(self, variance: float):
        if not self.variance_scaling:
            raise RuntimeError("set_variance is only available when variance_scaling=True")
        v = float(variance)
        if not np.isfinite(v):
            raise ValueError(f"variance must be finite, got {variance}")
        self.variance = max(v, 1e-4)

    def get_variance(self) -> float:
        if not self.variance_scaling:
            raise RuntimeError("get_variance is only available when variance_scaling=True")
        return float(self.variance)

    def check_parameters(self):
        for name, param in self.named_parameters():
            if torch.isnan(param).any():
                return True, name
        return False, None

    # ------------------------------------------------------------------
    # Forward methods (identical logic to BilateralAgentLogisticNormal)
    # ------------------------------------------------------------------

    def get_value(self, x):
        h = self._encode_obs(x)
        trunk_out = self.trunk(h)
        return self.critic(trunk_out)

    def get_action_and_value(self, x, action=None, deterministic=False):
        h = self._encode_obs(x)
        trunk_out = self.trunk(h)

        bid_mean = self.actor_mean_bid(trunk_out)
        ask_mean = self.actor_mean_ask(trunk_out)

        if self.variance_scaling:
            bid_std = torch.ones_like(bid_mean) * self.variance
            ask_std = torch.ones_like(ask_mean) * self.variance
        else:
            bid_std = torch.exp(self.log_std).expand_as(bid_mean)
            ask_std = torch.exp(self.log_std).expand_as(ask_mean)

        bid_std = torch.clamp(bid_std, min=1e-4)
        ask_std = torch.clamp(ask_std, min=1e-4)
        bid_mean = torch.nan_to_num(bid_mean, nan=0.0)
        ask_mean = torch.nan_to_num(ask_mean, nan=0.0)

        bid_dist = Normal(bid_mean, bid_std)
        ask_dist = Normal(ask_mean, ask_std)

        with torch.no_grad():
            if action is None:
                bid_base = bid_dist.sample()
                ask_base = ask_dist.sample()

                z_bid = 1 + torch.sum(torch.exp(bid_base), dim=1, keepdim=True)
                bid_action = torch.exp(bid_base) / z_bid
                bid_action = torch.cat((bid_action, 1 / z_bid), dim=1)

                z_ask = 1 + torch.sum(torch.exp(ask_base), dim=1, keepdim=True)
                ask_action = torch.exp(ask_base) / z_ask
                ask_action = torch.cat((ask_action, 1 / z_ask), dim=1)
            else:
                bid_action, ask_action = action
                bid_last = bid_action[:, -1].reshape(-1, 1)
                bid_base = torch.log(bid_action[:, :-1] / bid_last)
                ask_last = ask_action[:, -1].reshape(-1, 1)
                ask_base = torch.log(ask_action[:, :-1] / ask_last)

        bid_log_prob = bid_dist.log_prob(bid_base).sum(1)
        ask_log_prob = ask_dist.log_prob(ask_base).sum(1)
        log_prob_joint = bid_log_prob + ask_log_prob

        bid_entropy = bid_dist.entropy().sum(1)
        ask_entropy = ask_dist.entropy().sum(1)
        entropy_joint = bid_entropy + ask_entropy

        actions = (bid_action, ask_action)
        return actions, log_prob_joint, entropy_joint, self.critic(trunk_out)

    def deterministic_action(self, x):
        h = self._encode_obs(x)
        trunk_out = self.trunk(h)
        bid_mean = self.actor_mean_bid(trunk_out)
        ask_mean = self.actor_mean_ask(trunk_out)

        with torch.no_grad():
            z_bid = 1 + torch.sum(torch.exp(bid_mean), dim=1, keepdim=True)
            bid_action = torch.exp(bid_mean) / z_bid
            bid_action = torch.cat((bid_action, 1 / z_bid), dim=1)

            z_ask = 1 + torch.sum(torch.exp(ask_mean), dim=1, keepdim=True)
            ask_action = torch.exp(ask_mean) / z_ask
            ask_action = torch.cat((ask_action, 1 / z_ask), dim=1)

        return (bid_action, ask_action)


class BilateralAgentAttentionV4(nn.Module):
    """
    BILATERAL MARKET-MAKING AGENT WITH SIDE-AWARE LOB ENCODER (v4)

    Fixes attention collapse in v3 by:
    - 10 side-aware tokens (5 bid + 5 ask scalar volumes) instead of 5 mixed
    - Learned side embedding (bid=0, ask=1) provides explicit inductive bias
    - d_model=32, n_heads=1 (TLOB: 1 head sufficient, avoids head fragmentation)
    - Mean pooling replaces collapsed bid/ask cross-attention queries

    Architecture:
        LOB [bid_vol×5, ask_vol×5] → side-split → embed → self-attn → temporal-xattn
            → mean pool → LOB emb (32)
        [scalar_feats | LOB_emb(32) | order_info | inventory] → Trunk(128-128)
            → Bid/Ask heads + Value head
    """

    def __init__(self, envs=None, n_levels=5, drop_feature='drift', use_ofi=False,
                 d_model=32, n_heads=1, ffn_dim=64, dropout=0.0, history_len=3,
                 variance_scaling=True, obs_dim=None, action_dim=None):
        n_hidden_units = 128
        super().__init__()

        if obs_dim is None:
            obs_dim = int(np.array(envs.single_observation_space.shape).prod())
        if action_dim is None:
            action_dim = int(np.prod(envs.single_action_space.shape)) - 1

        self.n_levels = n_levels
        self.drop_feature = drop_feature
        self.use_ofi = use_ofi
        self.history_len = history_len

        # Same slice indices as BilateralAgentAttention
        base_dim = 3 if drop_feature == 'drift' else 5
        self.bid_start = base_dim + 1
        self.bid_end = self.bid_start + n_levels
        self.ask_start = self.bid_end
        self.ask_end = self.ask_start + n_levels

        # Side-aware encoder
        self.lob_encoder = LOBSideAwareEncoder(
            n_levels=n_levels, d_model=d_model, n_heads=n_heads,
            ffn_dim=ffn_dim, dropout=dropout, history_len=history_len,
        )

        # Trunk input: replace raw 2*K vols with LOB embedding (d_model=32)
        trunk_input_dim = obs_dim - 2 * n_levels + self.lob_encoder.output_dim

        self.trunk = nn.Sequential(
            layer_init(nn.Linear(trunk_input_dim, n_hidden_units)),
            nn.LayerNorm(n_hidden_units),
            nn.Tanh(),
            layer_init(nn.Linear(n_hidden_units, n_hidden_units)),
            nn.LayerNorm(n_hidden_units),
            nn.Tanh(),
        )
        self.critic = nn.Sequential(layer_init(nn.Linear(n_hidden_units, 1), std=1.0))

        self.actor_mean_bid = nn.Sequential(
            layer_init(nn.Linear(n_hidden_units, action_dim), std=1e-5),
        )
        x_bid = -1.0 * torch.ones(action_dim)
        x_bid[-1] = 1.0
        self.actor_mean_bid[-1].bias.data.copy_(x_bid)

        self.actor_mean_ask = nn.Sequential(
            layer_init(nn.Linear(n_hidden_units, action_dim), std=1e-5),
        )
        x_ask = -1.0 * torch.ones(action_dim)
        x_ask[-1] = 1.0
        self.actor_mean_ask[-1].bias.data.copy_(x_ask)

        self.variance_scaling = variance_scaling
        if variance_scaling:
            self.variance = 1.0
        else:
            self.log_std = nn.Parameter(torch.zeros(action_dim), requires_grad=True)

        self.apply(layer_init)

        self._history_buf: Optional[torch.Tensor] = None
        self._history_valid_count: Optional[torch.Tensor] = None

    # ------ History management (same logic as v3) ------

    def reset_history(self, num_envs: int, device: torch.device):
        self._history_buf = torch.zeros(
            num_envs, self.history_len, self.n_levels, 2, device=device
        )
        self._history_valid_count = torch.zeros(num_envs, dtype=torch.long, device=device)

    def update_history(self, lob_now: torch.Tensor):
        if self._history_buf is None:
            self.reset_history(lob_now.shape[0], lob_now.device)
        self._history_buf = torch.roll(self._history_buf, shifts=-1, dims=1)
        self._history_buf[:, -1] = lob_now.detach()
        self._history_valid_count = torch.clamp(self._history_valid_count + 1, max=self.history_len)

    def _build_history_mask(self, device: torch.device):
        """Build key_padding_mask. Returns (batch, T*2K) — note 2K tokens per step."""
        T = self.history_len
        n_tok = self.lob_encoder.n_tokens  # 2K
        thresholds = torch.arange(T, 0, -1, device=device)
        time_mask = self._history_valid_count.unsqueeze(1) < thresholds.unsqueeze(0)
        return time_mask.unsqueeze(2).expand(-1, -1, n_tok).reshape(-1, T * n_tok)

    def _extract_lob(self, x: torch.Tensor):
        x = torch.nan_to_num(x, nan=0.0, posinf=100.0, neginf=-100.0)
        bid_vols = x[:, self.bid_start:self.bid_end]
        ask_vols = x[:, self.ask_start:self.ask_end]
        return torch.stack([bid_vols, ask_vols], dim=-1)  # (batch, K, 2)

    def _encode_obs(self, x: torch.Tensor):
        x = torch.nan_to_num(x, nan=0.0, posinf=100.0, neginf=-100.0)
        lob_now = self._extract_lob(x)
        if self._history_buf is None or self._history_buf.shape[0] != x.shape[0]:
            self.reset_history(x.shape[0], x.device)
        history_mask = self._build_history_mask(lob_now.device)
        lob_emb = self.lob_encoder(lob_now, self._history_buf, history_mask)  # (batch, d_model)
        self.update_history(lob_now)
        before = x[:, :self.bid_start]
        after = x[:, self.ask_end:]
        return torch.cat([before, lob_emb, after], dim=1)

    @torch.no_grad()
    def get_attention_maps(self, x):
        x = torch.nan_to_num(x, nan=0.0, posinf=100.0, neginf=-100.0)
        lob_now = self._extract_lob(x)
        if self._history_buf is None or self._history_buf.shape[0] != x.shape[0]:
            self.reset_history(x.shape[0], x.device)
        history_mask = self._build_history_mask(lob_now.device)
        return self.lob_encoder.get_attention_maps(lob_now, self._history_buf, history_mask)

    def set_variance(self, variance: float):
        if not self.variance_scaling:
            raise RuntimeError("set_variance requires variance_scaling=True")
        self.variance = max(float(variance), 1e-4)

    def get_variance(self) -> float:
        if not self.variance_scaling:
            raise RuntimeError("get_variance requires variance_scaling=True")
        return float(self.variance)

    def check_parameters(self):
        for name, param in self.named_parameters():
            if torch.isnan(param).any():
                return True, name
        return False, None

    def get_value(self, x):
        h = self._encode_obs(x)
        return self.critic(self.trunk(h))

    def get_action_and_value(self, x, action=None, deterministic=False):
        h = self._encode_obs(x)
        trunk_out = self.trunk(h)
        bid_mean = self.actor_mean_bid(trunk_out)
        ask_mean = self.actor_mean_ask(trunk_out)

        if self.variance_scaling:
            bid_std = torch.ones_like(bid_mean) * self.variance
            ask_std = torch.ones_like(ask_mean) * self.variance
        else:
            bid_std = torch.exp(self.log_std).expand_as(bid_mean)
            ask_std = torch.exp(self.log_std).expand_as(ask_mean)

        bid_std = torch.clamp(bid_std, min=1e-4)
        ask_std = torch.clamp(ask_std, min=1e-4)
        bid_mean = torch.nan_to_num(bid_mean, nan=0.0)
        ask_mean = torch.nan_to_num(ask_mean, nan=0.0)

        bid_dist = Normal(bid_mean, bid_std)
        ask_dist = Normal(ask_mean, ask_std)

        with torch.no_grad():
            if action is None:
                bid_base = bid_dist.sample()
                ask_base = ask_dist.sample()
                z_bid = 1 + torch.sum(torch.exp(bid_base), dim=1, keepdim=True)
                bid_action = torch.exp(bid_base) / z_bid
                bid_action = torch.cat((bid_action, 1 / z_bid), dim=1)
                z_ask = 1 + torch.sum(torch.exp(ask_base), dim=1, keepdim=True)
                ask_action = torch.exp(ask_base) / z_ask
                ask_action = torch.cat((ask_action, 1 / z_ask), dim=1)
            else:
                bid_action, ask_action = action
                bid_last = bid_action[:, -1].reshape(-1, 1)
                bid_base = torch.log(bid_action[:, :-1] / bid_last)
                ask_last = ask_action[:, -1].reshape(-1, 1)
                ask_base = torch.log(ask_action[:, :-1] / ask_last)

        bid_log_prob = bid_dist.log_prob(bid_base).sum(1)
        ask_log_prob = ask_dist.log_prob(ask_base).sum(1)
        log_prob_joint = bid_log_prob + ask_log_prob
        entropy_joint = bid_dist.entropy().sum(1) + ask_dist.entropy().sum(1)
        return (bid_action, ask_action), log_prob_joint, entropy_joint, self.critic(trunk_out)

    def deterministic_action(self, x):
        h = self._encode_obs(x)
        trunk_out = self.trunk(h)
        bid_mean = self.actor_mean_bid(trunk_out)
        ask_mean = self.actor_mean_ask(trunk_out)
        with torch.no_grad():
            z_bid = 1 + torch.sum(torch.exp(bid_mean), dim=1, keepdim=True)
            bid_action = torch.exp(bid_mean) / z_bid
            bid_action = torch.cat((bid_action, 1 / z_bid), dim=1)
            z_ask = 1 + torch.sum(torch.exp(ask_mean), dim=1, keepdim=True)
            ask_action = torch.exp(ask_mean) / z_ask
            ask_action = torch.cat((ask_action, 1 / z_ask), dim=1)
        return (bid_action, ask_action)


class BilateralAgentLogisticNormal(nn.Module):
    """
    BILATERAL MARKET-MAKING AGENT (Phase 2.3)

    Dual-head policy network for simultaneous bid/ask order placement.
    - Shared trunk (critic) for state encoding
    - Two independent policy heads: actor_mean_bid and actor_mean_ask
    - Factored simplex policy: π(bid, ask | s) = π_bid(bid | s) * π_ask(ask | s)
    - Each action independently normalized to simplex

    Architecture:
        Input (observation) → Shared Trunk (128-128) → [Bid Head] → bid_action (K+1)
                                                    → [Ask Head] → ask_action (K+1)

    Action sampling:
        1. Sample bid_base ~ N(μ_bid, σ_I) independently
        2. Sample ask_base ~ N(μ_ask, σ_I) independently
        3. Apply logistic transform to each: a = softmax([exp(x), 1])
        4. Return (bid_action, ask_action) as tuple

    Loss factorization:
        log π = log π_bid + log π_ask
        entropy = entropy_bid + entropy_ask
    """

    def __init__(self, envs, variance_scaling=True):
        n_hidden_units = 128
        super().__init__()

        obs_shape = np.array(envs.single_observation_space.shape).prod()
        action_dim = np.prod(envs.single_action_space.shape) - 1  # -1 because last component is computed from others

        # SHARED TRUNK: Common feature extraction with LayerNorm for stability
        self.trunk = nn.Sequential(
            layer_init(nn.Linear(obs_shape, n_hidden_units)),
            nn.LayerNorm(n_hidden_units),
            nn.Tanh(),
            layer_init(nn.Linear(n_hidden_units, n_hidden_units)),
            nn.LayerNorm(n_hidden_units),
            nn.Tanh(),
        )

        # CRITIC HEAD: Value function (unchanged from unilateral)
        self.critic = nn.Sequential(
            layer_init(nn.Linear(n_hidden_units, 1), std=1.0),
        )

        # BID POLICY HEAD: μ_bid for bid-side orders
        self.actor_mean_bid = nn.Sequential(
            layer_init(nn.Linear(n_hidden_units, action_dim), std=1e-5),
        )
        # Custom bias: [-1, -1, ..., -1, 1] → initial action skews toward inactive orders
        x_bid = -1.0 * torch.ones(action_dim)
        x_bid[-1] = 1.0
        self.actor_mean_bid[-1].bias.data.copy_(x_bid)

        # ASK POLICY HEAD: μ_ask for ask-side orders
        self.actor_mean_ask = nn.Sequential(
            layer_init(nn.Linear(n_hidden_units, action_dim), std=1e-5),
        )
        # Custom bias: same initialization
        x_ask = -1.0 * torch.ones(action_dim)
        x_ask[-1] = 1.0
        self.actor_mean_ask[-1].bias.data.copy_(x_ask)

        # VARIANCE: Shared across both heads
        self.variance_scaling = variance_scaling
        if variance_scaling:
            self.variance = 1.0
        else:
            self.log_std = nn.Parameter(torch.zeros(action_dim), requires_grad=True)
        
        self.apply(layer_init)

    def set_variance(self, variance: float):
        """Set shared scalar exploration variance for bid/ask logistic-normal policies."""
        if not self.variance_scaling:
            raise RuntimeError("set_variance is only available when variance_scaling=True")
        v = float(variance)
        if not np.isfinite(v):
            raise ValueError(f"variance must be finite, got {variance}")
        # Keep scale strictly positive for Normal distribution stability.
        self.variance = max(v, 1e-4)

    def get_variance(self) -> float:
        """Return current shared scalar variance used for exploration."""
        if not self.variance_scaling:
            raise RuntimeError("get_variance is only available when variance_scaling=True")
        return float(self.variance)

    def check_parameters(self):
        """Returns True if any parameters in the model are NaN."""
        for name, param in self.named_parameters():
            if torch.isnan(param).any():
                return True, name
        return False, None

    def get_value(self, x):
        x = torch.nan_to_num(x, nan=0.0, posinf=100.0, neginf=-100.0)
        trunk_out = self.trunk(x)
        return self.critic(trunk_out)

    def get_action_and_value(self, x, action=None, deterministic=False):
        """
        Sample bilateral actions with factored policy.

        Args:
            x: observation tensor (batch_size, obs_dim)
            action: Tuple of (bid_action, ask_action) for computing log probs [optional]
            deterministic: If True, use means without sampling
        """
        # Phase G Sanitization: Ensure input is never NaN/Inf
        x = torch.nan_to_num(x, nan=0.0, posinf=100.0, neginf=-100.0)
        
        trunk_out = self.trunk(x)
        """
            actions: Tuple (bid_action, ask_action), each shape (batch_size, K+1)
            log_prob: Sum of bid and ask log probs, shape (batch_size,)
            entropy: Sum of bid and ask entropies, shape (batch_size,)
            value: State value, shape (batch_size, 1)
        """
        trunk_out = self.trunk(x)

        # Get policy means for both bid and ask
        bid_mean = self.actor_mean_bid(trunk_out)
        ask_mean = self.actor_mean_ask(trunk_out)

        # Construct standard deviations
        if self.variance_scaling:
            bid_std = torch.ones_like(bid_mean) * self.variance
            ask_std = torch.ones_like(ask_mean) * self.variance
        else:
            bid_std = torch.exp(self.log_std).expand_as(bid_mean)
            ask_std = torch.exp(self.log_std).expand_as(ask_mean)

        # Create distributions for bid and ask (independent)
        # Stability: Ensure scale is strictly positive and non-zero
        bid_std = torch.clamp(bid_std, min=1e-4)
        ask_std = torch.clamp(ask_std, min=1e-4)
        
        # Phase G Sanitization: Ensure means are never NaN/Inf before distribution creation
        bid_mean = torch.nan_to_num(bid_mean, nan=0.0)
        ask_mean = torch.nan_to_num(ask_mean, nan=0.0)
        
        bid_dist = Normal(bid_mean, bid_std)
        ask_dist = Normal(ask_mean, ask_std)

        # Sample or extract base actions
        with torch.no_grad():
            if action is None:
                # Sample phase: generate new actions
                bid_base = bid_dist.sample()
                ask_base = ask_dist.sample()

                # Apply logistic transform to each independently
                # bid_action: from K-dim base_action to K+1-dim simplex
                z_bid = 1 + torch.sum(torch.exp(bid_base), dim=1, keepdim=True)
                bid_action = torch.exp(bid_base) / z_bid
                bid_action = torch.cat((bid_action, 1 / z_bid), dim=1)

                # ask_action: from K-dim base_action to K+1-dim simplex
                z_ask = 1 + torch.sum(torch.exp(ask_base), dim=1, keepdim=True)
                ask_action = torch.exp(ask_base) / z_ask
                ask_action = torch.cat((ask_action, 1 / z_ask), dim=1)

            else:
                # Inference phase: invert simplex actions to get base actions
                bid_action, ask_action = action

                # Inverse logistic transform for bid
                bid_last = bid_action[:, -1].reshape(-1, 1)
                bid_base = torch.log(bid_action[:, :-1] / bid_last)

                # Inverse logistic transform for ask
                ask_last = ask_action[:, -1].reshape(-1, 1)
                ask_base = torch.log(ask_action[:, :-1] / ask_last)

        # Compute log probabilities (factored)
        bid_log_prob = bid_dist.log_prob(bid_base).sum(1)
        ask_log_prob = ask_dist.log_prob(ask_base).sum(1)
        log_prob_joint = bid_log_prob + ask_log_prob  # Factorization: π = π_bid * π_ask

        # Compute entropies (factored)
        bid_entropy = bid_dist.entropy().sum(1)
        ask_entropy = ask_dist.entropy().sum(1)
        entropy_joint = bid_entropy + ask_entropy

        # Pack actions as tuple for bilateral mode
        actions = (bid_action, ask_action)

        return actions, log_prob_joint, entropy_joint, self.critic(trunk_out)

    def deterministic_action(self, x):
        """
        Deterministic action selection using means (no noise).

        Returns:
            Tuple of (bid_action, ask_action) using mean policy
        """
        trunk_out = self.trunk(x)
        bid_mean = self.actor_mean_bid(trunk_out)
        ask_mean = self.actor_mean_ask(trunk_out)

        with torch.no_grad():
            # Logistic transform on bid
            z_bid = 1 + torch.sum(torch.exp(bid_mean), dim=1, keepdim=True)
            bid_action = torch.exp(bid_mean) / z_bid
            bid_action = torch.cat((bid_action, 1 / z_bid), dim=1)

            # Logistic transform on ask
            z_ask = 1 + torch.sum(torch.exp(ask_mean), dim=1, keepdim=True)
            ask_action = torch.exp(ask_mean) / z_ask
            ask_action = torch.cat((ask_action, 1 / z_ask), dim=1)

        return (bid_action, ask_action)


if __name__ == "__main__":
    """
    RTLE Actor-Critic Training with GPU Optimization

    PHASE 1 OPTIMIZATIONS (Implemented):
    - Pinned memory buffers for CPU↔GPU transfers (PinnedMemoryBuffer class)
    - Non-blocking async transfers with optional GPU streams
    - Reduces data transfer latency by ~50% (15-25% overall speedup expected)
    - Applies to both training and evaluation loops

    PHASE 2 OPTIMIZATIONS (Can be added):
    - CPU parallelization for observation generation with ProcessPoolExecutor
    - Parallel agent updates across environments
    - See actor_critic_phase2_utils.py for implementation details
    """
    args = tyro.cli(Args)
    if args.attention and args.attention_v4:
        raise ValueError("--attention and --attention_v4 are mutually exclusive. Use one or the other.")
    print('starting the training process')
    print(f'environment set up: volume={args.num_lots}, market_env={args.env_type}')
    
    args.batch_size = int(args.num_envs * args.num_steps)
    args.minibatch_size = int(args.batch_size // args.num_minibatches)
    args.num_iterations = args.total_timesteps // args.batch_size
    print('\n-----')
    print(f'batch_size={args.batch_size}, minibatch_size={args.minibatch_size}, num_iterations={args.num_iterations}, learning_rate={args.learning_rate}, num_iterations={args.num_iterations}, num_envs={args.num_envs}, num_steps_per_env={args.num_steps}, n_evalutation_episodes={args.n_eval_episodes}')
    print('-----')
    print('\n')
    print(f'time_delta={args.time_delta}, terminal_time={args.terminal_time}, lots={args.num_lots}')
    print('-----')

    # information should include: env_type, num_lots, seed, num_iterations, batch_size, algo_name
    # algo_name should describe the name of the algorithm, like log normal, dirichlet, normal softmax 
    # note that we are always using the actor critic algorithm, so we do not need to mention this 
    # naming convention: 
    assert args.drop_feature in ['volume', 'order_info', 'drift', 'None', None], f'unknown drop_feature {args.drop_feature}'
    
    if args.drop_feature == 'None':
        args.drop_feature = None

    feature_info = f'_{args.drop_feature}' if args.drop_feature is not None else ''
    if args.tag:
        print(f'additional tag for the experiment: {args.tag}')
        run_name = f"{args.env_type}_{args.num_lots}_seed_{args.seed}_eval_seed_{args.eval_seed}_eval_episodes_{args.n_eval_episodes}_num_iterations_{args.num_iterations}_bsize_{args.batch_size}_{args.exp_name}_{args.tag}{feature_info}"
        if args.tag == 'GAE':
            args.gae_lambda = 0.95
            print(f'using GAE with lambda = {args.gae_lambda}')
    else:
        print('no additional tag for the experiment')
        run_name = f"{args.env_type}_{args.num_lots}_seed_{args.seed}_eval_seed_{args.eval_seed}_eval_episodes_{args.n_eval_episodes}_num_iterations_{args.num_iterations}_bsize_{args.batch_size}_{args.exp_name}{feature_info}"    
    print(f'the run name is: {run_name}')
    args.run_name = run_name

    summary_path = f"{parent_dir}/tensorboard_logs/{run_name}"
    print(f'writing summary to {summary_path}:')
    writer = SummaryWriter(summary_path)
    writer.add_text(
        "hyperparameters",
        "|param|value|\n|-|-|\n%s" % ("\n".join([f"|{key}|{value}|" for key, value in vars(args).items()])),
    )

    # seeding
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = args.torch_deterministic
    torch.backends.cudnn.benchmark = not args.torch_deterministic

    # device = torch.device("cuda:1" if torch.cuda.is_available() and args.cuda else "cpu")
    # Use physical core count for PyTorch threads — logical cores help with env stepping
    try:
        import psutil
        physical_cores = psutil.cpu_count(logical=False) or 1
        logical_cores = psutil.cpu_count(logical=True) or physical_cores
    except ImportError:
        physical_cores = (os.cpu_count() or 2) // 2
        logical_cores = os.cpu_count() or physical_cores
    intra = max(1, logical_cores - 2)   # use logical cores, reserve 2 for OS
    interop = max(1, physical_cores // 2)
    torch.set_num_threads(intra)
    torch.set_num_interop_threads(interop)
    print(f"[CPU] physical={physical_cores}, logical={logical_cores} cores, torch threads: intra={intra}, interop={interop}")
    print(f"[OPT] cudnn.benchmark={torch.backends.cudnn.benchmark}")

    num_gpus = torch.cuda.device_count()
    print(f"Number of GPUs available: {num_gpus}")
    if num_gpus > 0 and args.cuda:
        last_gpu = num_gpus - 1
        device = torch.device(f"cuda:{last_gpu}")
        print(f"Using GPU: {torch.cuda.get_device_name(last_gpu)} (cuda:{last_gpu})")
    else:
        device = torch.device("cpu")
        print("Using CPU only.")

    # TODO: additional option in config to remove features
    # This will then have an effect on how observations are generated  
    # include as option in config and add to name 
    # remove_featuer: "drift", "orders_info", "book_volumes"
    # then add this to the saving name 

    # environment setup
    print(f'dropping feature: {args.drop_feature}') if args.drop_feature is not None else print('not dropping any feature')
    base_cfg = {'market_env': args.env_type, 'execution_agent': 'rl_agent', 'volume': args.num_lots,
                'terminal_time': args.terminal_time, 'time_delta': args.time_delta,
                'drop_feature': args.drop_feature, 'maker_rebate': args.maker_rebate, 'taker_fee': args.taker_fee}
    configs = [{**base_cfg, 'seed': args.seed + s} for s in range(args.num_envs)]
    if args.exp_name == 'normal':
        configs = [{**base_cfg, 'seed': args.seed + s, 'transform_action': True} for s in range(args.num_envs)]
    env_fns = [make_env(config) for config in configs]
    # Windows: AsyncVectorEnv uses 'spawn' which reloads torch+CUDA in every worker,
    # exhausting the paging file with large num_envs. Use SyncVectorEnv on Windows
    # and rely on torch.set_num_threads for CPU parallelism instead.
    if os.name == 'nt':
        envs = gym.vector.SyncVectorEnv(env_fns=env_fns)
        print(f"[WIN] Using SyncVectorEnv ({args.num_envs} envs) — torch intra-op threads handle CPU parallelism")
    else:
        try:
            envs = gym.vector.AsyncVectorEnv(env_fns=env_fns)
            print(f"[PARALLEL] Using AsyncVectorEnv with {args.num_envs} worker processes")
        except Exception as e:
            print(f"[WARN] AsyncVectorEnv failed ({e}), falling back to SyncVectorEnv")
            envs = gym.vector.SyncVectorEnv(env_fns=env_fns)
    assert isinstance(envs.single_action_space, gym.spaces.Box), "only continuous action space is supported"
    observation, info = envs.reset(seed=args.seed)
    print(f'observation space: {envs.single_observation_space}, action space: {envs.single_action_space}')

    # PHASE 1: Setup pinned memory buffer for efficient data transfer
    pinned_buffer = PinnedMemoryBuffer(
        num_envs=args.num_envs,
        obs_shape=envs.single_observation_space.shape,
        device=device,
        enable_async=True
    )

    # agent set up. we have three cases log_normal, dirichlet, and normal
    # Also add bilateral variant for market-making
    # --attention implies --bilateral
    if args.attention:
        args.bilateral = True
    print(f'Bilateral mode: {args.bilateral or args.attention or args.attention_v4}, Attention: {args.attention}, AttentionV4: {args.attention_v4}')

    if args.attention_v4:
        print('Using BilateralAgentAttentionV4 (LOB side-aware encoder)')
        agent = BilateralAgentAttentionV4(
            envs, n_levels=5, drop_feature=args.drop_feature, use_ofi=False,
        ).to(device)
        agent.reset_history(args.num_envs, device)
        args.exp_name = 'bilateral_attention_v4'
        args.bilateral = True   # ensure bilateral action handling downstream
    elif args.attention:
        print('Using BilateralAgentAttention (LOB temporal cross-attention encoder)')
        agent = BilateralAgentAttention(
            envs, n_levels=5, drop_feature=args.drop_feature, use_ofi=False,
        ).to(device)
        agent.reset_history(args.num_envs, device)
        args.exp_name = 'bilateral_attention'
    elif args.bilateral:
        print('Using BilateralAgentLogisticNormal for bilateral market-making')
        agent = BilateralAgentLogisticNormal(envs).to(device)
        args.exp_name = 'bilateral_log_normal'
    elif args.exp_name == 'log_normal':
        agent = AgentLogisticNormal(envs).to(device)
    elif args.exp_name == 'log_normal_learn_std':
        agent = AgentLogisticNormal(envs, variance_scaling=False).to(device)
    elif args.exp_name == 'dirichlet':
        agent = DirichletAgent(envs).to(device)
    elif args.exp_name == 'normal':
        agent = Agent(envs).to(device)
    else:
        raise ValueError(f"unknown agent type: {args.exp_name}")
    print(f'the agent type is: {args.exp_name}')
    # torch.compile: fuse ops and reduce kernel launches (PyTorch 2.x)
    if hasattr(torch, 'compile') and device.type == 'cuda' and not args.attention and not args.attention_v4:
        try:
            agent = torch.compile(agent, mode='reduce-overhead')
            print('[OPT] torch.compile enabled (reduce-overhead)')
        except Exception as e:
            print(f'[OPT] torch.compile skipped: {e}')
    optimizer = optim.Adam(agent.parameters(), lr=args.learning_rate, eps=1e-5)

    # ALGO Logic: Storage setup
    obs = torch.zeros((args.num_steps, args.num_envs) + envs.single_observation_space.shape).to(device)

    # Handle bilateral vs unilateral action storage
    if args.bilateral:
        # For bilateral: store bid and ask actions separately
        bid_actions = torch.zeros((args.num_steps, args.num_envs) + envs.single_action_space.shape).to(device)
        ask_actions = torch.zeros((args.num_steps, args.num_envs) + envs.single_action_space.shape).to(device)
    else:
        actions = torch.zeros((args.num_steps, args.num_envs) + envs.single_action_space.shape).to(device)

    logprobs = torch.zeros((args.num_steps, args.num_envs)).to(device)
    rewards = torch.zeros((args.num_steps, args.num_envs)).to(device)
    dones = torch.zeros((args.num_steps, args.num_envs)).to(device)
    values = torch.zeros((args.num_steps, args.num_envs)).to(device)

    # start the simulation
    global_step = 0
    start_time = time.time()
    next_obs, _ = envs.reset(seed=args.seed)
    next_obs_gpu = torch.from_numpy(next_obs).float().to(device)
    next_done = torch.zeros(args.num_envs).to(device)

    if args.num_iterations < 2: 
        raise ValueError('num_iterations should be greater than 1')

    for iteration in range(0, args.num_iterations):
        print(f'iteration={iteration}')
        # Annealing the rate if instructed to do so.
        returns = []
        times = []
        drifts = []
        if args.anneal_lr:
            frac = 1.0 - (iteration - 1.0) / args.num_iterations
            lrnow = frac * args.learning_rate
            optimizer.param_groups[0]["lr"] = lrnow
            print(f' the lerning rate is {lrnow}')        
        # manual standard deviation scalig. updated this to 0.1
        if args.exp_name in ('log_normal', 'normal', 'bilateral_log_normal', 'bilateral_attention', 'bilateral_attention_v4'):
            agent.variance = (0.32-1)*(iteration)/(args.num_iterations-1) + 1
        # dirichlet agent does not use variance scaling 
        # agent.variance = 1 - iteration/(args.num_iterations+1) + 5e-1
        # keep same variance throughout the training
        # agent.variance = 1.0
        # if args.exp_name == 'normal' or args.exp_name == 'log_normal':            
            # print(f'the current variance is {agent.variance}')
        
        # this is the data collection loop
        for step in range(0, args.num_steps):
            global_step += args.num_envs
            obs[step] = next_obs_gpu
            dones[step] = next_done

            # ALGO LOGIC: action logic
            with torch.no_grad():
                action, logprob, _, value = agent.get_action_and_value(next_obs_gpu)
                values[step] = value.flatten()

            if args.bilateral:
                # action is tuple (bid_action, ask_action)
                bid_action, ask_action = action
                bid_actions[step] = bid_action
                ask_actions[step] = ask_action
                # Flatten to (num_envs, 14) for SyncVectorEnv compatibility
                # generate_order handles len(action)==14 by splitting into bid/ask
                env_action = torch.cat([bid_action, ask_action], dim=1).cpu().numpy()
            else:
                actions[step] = action
                env_action = action.cpu().numpy()

            logprobs[step] = logprob

            # TRY NOT TO MODIFY: execute the game and log data.
            # PHASE 1 OPTIMIZATION: Use pinned memory for efficient transfers
            next_obs_np, reward_np, terminations, truncations, infos = envs.step(env_action)
            next_done_np = np.logical_or(terminations, truncations)

            # Non-blocking async transfer with pinned memory
            next_obs_gpu, reward_gpu, next_done_gpu = pinned_buffer.transfer_to_device(
                next_obs_np,
                reward_np,
                next_done_np.astype(np.float32)
            )
            # Ensure transfers complete before using tensors
            pinned_buffer.synchronize()

            rewards[step] = reward_gpu.view(-1)
            next_done = next_done_gpu

            # Reset LOB history for envs that just terminated
            if (args.attention or args.attention_v4) and next_done_gpu.any():
                done_mask = next_done_gpu.bool()  # (num_envs,)
                if agent._history_buf is not None:
                    agent._history_buf[done_mask] = 0.0
                    agent._history_valid_count[done_mask] = 0

            # SyncVectorEnv: terminated env info is in infos directly with _key masks
            # AsyncVectorEnv: uses final_info list
            if "final_info" in infos:
                for info in infos["final_info"]:
                    if info is not None:
                        returns.append(info['reward'])
                        times.append(info['time'])
                        drifts.append(info['drift'])
            elif "_reward" in infos:
                # SyncVectorEnv format: _reward is a bool mask for which envs terminated
                mask = infos["_reward"]
                for i, done in enumerate(mask):
                    if done and terminations[i]:
                        returns.append(infos['reward'][i])
                        times.append(infos['time'][i])
                        drifts.append(infos['drift'][i])
        
        writer.add_scalar("charts/return", np.mean(returns), global_step)
        writer.add_scalar("charts/time", np.mean(times), global_step)
        writer.add_scalar("charts/drift", np.mean(drifts), global_step)        
            
        # bootstrap value if not done
        with torch.no_grad():
            next_value = agent.get_value(next_obs_gpu).reshape(1, -1)
            advantages = torch.zeros_like(rewards).to(device)
            lastgaelam = 0
            for t in reversed(range(args.num_steps)):
                if t == args.num_steps - 1:
                    nextnonterminal = 1.0 - next_done
                    nextvalues = next_value
                else:
                    nextnonterminal = 1.0 - dones[t + 1]
                    nextvalues = values[t + 1]
                # could remove gamma and lambda if this is 1 anyways 
                delta = rewards[t] + args.gamma * nextvalues * nextnonterminal - values[t]
                advantages[t] = lastgaelam = delta + args.gamma * args.gae_lambda * nextnonterminal * lastgaelam
            returns = advantages + values

        # flatten the batch
        b_obs = obs.reshape((-1,) + envs.single_observation_space.shape)
        b_logprobs = logprobs.reshape(-1)

        if args.bilateral:
            b_bid_actions = bid_actions.reshape((-1,) + envs.single_action_space.shape)
            b_ask_actions = ask_actions.reshape((-1,) + envs.single_action_space.shape)
        else:
            b_actions = actions.reshape((-1,) + envs.single_action_space.shape)

        b_advantages = advantages.reshape(-1)
        b_returns = returns.reshape(-1)
        b_values = values.reshape(-1)

        # Optimizing the policy and value network
        b_inds = np.arange(args.batch_size)
        clipfracs = []
        for epoch in range(args.update_epochs):
            # shuffle indices could be removed since we are doing only one epoch
            np.random.shuffle(b_inds)
            for start in range(0, args.batch_size, args.minibatch_size):
                end = start + args.minibatch_size
                mb_inds = b_inds[start:end]

                # log probs are computed with old actions
                if args.bilateral:
                    mb_actions = (b_bid_actions[mb_inds], b_ask_actions[mb_inds])
                else:
                    mb_actions = b_actions[mb_inds]

                _, newlogprob, entropy, newvalue = agent.get_action_and_value(b_obs[mb_inds], mb_actions)
                logratio = newlogprob - b_logprobs[mb_inds]
                ratio = logratio.exp()

                with torch.no_grad():
                    # calculate approx_kl http://joschu.net/blog/kl-approx.html
                    old_approx_kl = (-logratio).mean()
                    approx_kl = ((ratio - 1) - logratio).mean()
                    clipfracs += [((ratio - 1.0).abs() > args.clip_coef).float().mean().item()]

                mb_advantages = b_advantages[mb_inds]
                if args.norm_adv:
                    mb_advantages = (mb_advantages - mb_advantages.mean()) / (mb_advantages.std() + 1e-8)

                # PPO clipped surrogate loss (Schulman et al., 2017)
                pg_loss1 = -mb_advantages * ratio
                pg_loss2 = -mb_advantages * torch.clamp(ratio, 1 - args.clip_coef, 1 + args.clip_coef)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                # Value loss
                newvalue = newvalue.view(-1)
                if args.clip_vloss:
                    v_loss_unclipped = (newvalue - b_returns[mb_inds]) ** 2
                    v_clipped = b_values[mb_inds] + torch.clamp(
                        newvalue - b_values[mb_inds],
                        -args.clip_coef,
                        args.clip_coef,
                    )
                    v_loss_clipped = (v_clipped - b_returns[mb_inds]) ** 2
                    v_loss_max = torch.max(v_loss_unclipped, v_loss_clipped)
                    v_loss = 0.5 * v_loss_max.mean()
                else:
                    v_loss = 0.5 * ((newvalue - b_returns[mb_inds]) ** 2).mean()

                # Compute entropy bonus (encourage exploration)
                entropy_loss = entropy.mean()
                # Total loss: policy loss + value loss - entropy bonus (negative to maximize entropy)
                loss = pg_loss + v_loss * args.vf_coef - entropy_loss * args.ent_coef

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
                optimizer.step()

            if args.target_kl is not None and approx_kl > args.target_kl:
                break


        y_pred, y_true = b_values.cpu().numpy(), b_returns.cpu().numpy()
        var_y = np.var(y_true)
        explained_var = np.nan if var_y == 0 else 1 - np.var(y_true - y_pred) / var_y

        writer.add_scalar("charts/learning_rate", optimizer.param_groups[0]["lr"], global_step)
        writer.add_scalar("losses/value_loss", v_loss.item(), global_step)
        writer.add_scalar("losses/policy_loss", pg_loss.item(), global_step)
        writer.add_scalar("losses/total_loss", loss, global_step)
        writer.add_scalar("losses/entropy", entropy_loss.item(), global_step)
        writer.add_scalar("losses/explained_variance", explained_var, global_step)
        writer.add_scalar("losses/old_approx_kl", old_approx_kl.item(), global_step)
        writer.add_scalar("losses/approx_kl", approx_kl.item(), global_step)
        writer.add_scalar("losses/clipfrac", np.mean(clipfracs), global_step)

        # Log variance only for agents that have variance scaling
        if hasattr(agent, 'variance') and args.exp_name in ('log_normal', 'normal', 'bilateral_log_normal', 'bilateral_attention', 'bilateral_attention_v4'):
            writer.add_scalar("values/variance", agent.variance, global_step)
        print("SPS:", int(global_step / (time.time() - start_time)))
        writer.add_scalar("charts/SPS", int(global_step / (time.time() - start_time)), global_step)

    if args.save_model:
        model_path = f"{parent_dir}/models/{run_name}.pt"        
        torch.save(agent.state_dict(), model_path)
        print(f"model saved to {model_path}")
    
    if args.evaluate:
        # deterministic_actions
        print('\n starting evaluation')
        print('using deterministic actions for evaluation')

        # Use SINGLE non-vectorized environment to avoid AsyncVectorEnv final_info issues
        config = {'market_env': args.env_type, 'execution_agent': 'rl_agent', 'volume': args.num_lots,
                  'seed': args.eval_seed, 'terminal_time': args.terminal_time, 'time_delta': args.time_delta,
                  'drop_feature': args.drop_feature, 'maker_rebate': args.maker_rebate, 'taker_fee': args.taker_fee}
        print('evaluation config:')
        print(config)

        # Create single Market environment directly (not vectorized)
        from simulation.market_gym import Market
        env_eval = Market(config)
        print('evaluation environment is created')

        obs, _ = env_eval.reset()
        obs_gpu = torch.from_numpy(obs).float().to(device).unsqueeze(0)  # Add batch dim for agent
        episodic_returns = []
        start_time = time.time()
        max_eval_steps = args.n_eval_episodes * 1000  # Safety timeout
        eval_step = 0

        print(f'Running {args.n_eval_episodes} evaluation episodes (deterministic actions)...')
        while len(episodic_returns) < args.n_eval_episodes and eval_step < max_eval_steps:
            with torch.no_grad():
                # always use deterministic action for evaluation
                actions = agent.deterministic_action(obs_gpu)  # Input: (1, obs_dim), Output: (1, action_dim) or tuple

                if args.bilateral:
                    # actions is tuple (bid_action, ask_action)
                    bid_action, ask_action = actions
                    env_actions = (bid_action.squeeze(0).cpu().numpy(), ask_action.squeeze(0).cpu().numpy())
                else:
                    env_actions = actions.squeeze(0).cpu().numpy()

                next_obs_np, _, terminated, truncated, info = env_eval.step(env_actions)

            obs_gpu = torch.from_numpy(next_obs_np).float().to(device).unsqueeze(0)  # Add batch dim back
            eval_step += 1

            # DEBUG: Print step info
            if eval_step % 100 == 0:
                print(f"  Step {eval_step}: Episodes={len(episodic_returns)}, "
                      f"Terminated={terminated}, "
                      f"Remaining volume={info.get('volume', 'N/A')}")

            # For non-vectorized env, check terminated directly
            if terminated:
                reward = info['reward']
                print(f"  Episode {len(episodic_returns)+1} completed! Reward={reward:.4f}, Volume={info.get('volume', 'N/A')}")
                episodic_returns.append(reward)
                obs, _ = env_eval.reset()
                obs_gpu = torch.from_numpy(obs).float().to(device).unsqueeze(0)  # Add batch dim for next episode

        env_eval.close()
        print(f'evaluation time: {time.time()-start_time:.1f}s')
        print(f'reward length: {len(episodic_returns)}/{args.n_eval_episodes}')

        # Warn if we hit the step limit before collecting all episodes
        if len(episodic_returns) < args.n_eval_episodes:
            print(f"WARNING: Evaluation hit max_eval_steps limit ({eval_step}/{max_eval_steps}) before collecting all episodes!")
            print(f"Only collected {len(episodic_returns)}/{args.n_eval_episodes} episodes.")

        rewards = np.array(episodic_returns) if len(episodic_returns) > 0 else np.array([])
        if len(rewards) == 0:
            print("ERROR: No episodes completed during evaluation!")
        else:
            assert args.run_name is not None, "run_name should be set"
            # use tags such as long_horizon, GAE, or whatever
            file_name = f'{parent_dir}/rewards/{args.run_name}.npz'
            print(f'save rewards to {file_name}')
            np.savez(file_name, rewards=rewards)
        # if args.tag is not None:
        #     file_name = f'{parent_dir}/rewards/{args.run_name}_{args.tag}.npz'
        # else:

    envs.close()
    writer.close()



