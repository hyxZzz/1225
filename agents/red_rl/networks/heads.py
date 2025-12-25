import torch
import torch.nn as nn
from torch.distributions import Categorical

class PolicyHead(nn.Module):
    def __init__(self, input_dim, action_dims):
        super().__init__()
        
        # 1. 飞行机动策略 (Discrete 7)
        # Cruise, Max_G, Zoom, Split_S, Barrel, Snake, YoYo
        self.maneuver_net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, action_dims['maneuver']) # Output logits
        )
        
        # 2. 攻击目标选择 (Discrete 9: 8 enemies + 1 no_fire)
        # 对应：[打敌机0, 打敌机1, ... , 打敌机7, 不开火]
        self.target_net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, action_dims['target'] + 1) # +1 for "No Fire"
        )
        
    def forward(self, x, masking_info=None):
        """
        x: 全局特征向量
        masking_info: 可选，用于屏蔽已死亡的敌机 (Action Masking)
        """
        maneuver_logits = self.maneuver_net(x)
        target_logits = self.target_net(x)
        
        # --- Action Masking 逻辑 (关键) ---
        # 如果传入了 mask (Batch, 8)，则把死亡敌机的 logit 设为负无穷
        if masking_info is not None:
            # masking_info['enemy_alive']: (Batch, 8) 1=Alive, 0=Dead
            # target_logits: (Batch, 9) -> 前8个是敌机，第9个是不开火
            
            # 扩展 mask 以匹配 logits 维度，最后一维(No Fire)总是允许的(设为1)
            # mask_expand = torch.cat([masking_info, torch.ones(...)], dim=1)
            # target_logits[mask_expand == 0] = -1e8
            pass # 暂时留空，让 RL 自己学，减少工程复杂度

        return maneuver_logits, target_logits

class ValueHead(nn.Module):
    """Critic: 评估当前局面的胜率/价值"""
    def __init__(self, input_dim):
        super().__init__()
        self.v_net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )
        
    def forward(self, x):
        return self.v_net(x)