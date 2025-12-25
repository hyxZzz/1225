import numpy as np
from utils.geometry import get_distance, get_vector, normalize

class RewardFunction:
    def __init__(self, team_id):
        self.team_id = team_id
        
    def compute_reward(self, agent, sim, action_dict):
        """
        计算单步奖励
        """
        reward = 0.0
        
        # 1. 存活奖励 (每存活一步给一点点，防止消极避战，通常给0或微负，这里给微正鼓励生存)
        if agent.is_active:
            reward += 0.01
        else:
            return -5.0 # 死亡惩罚 (Terminal)
            
        # 2. 进攻奖励
        # 如果有导弹正在飞向敌机，且距离在缩短 -> 奖励
        for m in sim.missiles:
            if m.launcher_uid == agent.uid and m.is_active:
                if m.target and m.target.is_active:
                    dist = get_distance(m.pos, m.target.pos)
                    # 距离越近奖励越大 (Shaped Reward)
                    reward += 0.001 * (30000 - dist) / 10000.0
                    
                    # 命中事件在 Env 中处理，这里只处理过程奖励
        
        # 3. 角度优势奖励 (根据位置)
        # 找到最近的敌机
        nearest_enemy = None
        min_dist = float('inf')
        for enemy in sim.aircrafts:
            if enemy.team != agent.team and enemy.is_active:
                d = get_distance(agent.pos, enemy.pos)
                if d < min_dist:
                    min_dist = d
                    nearest_enemy = enemy
        
        if nearest_enemy:
            # 计算攻击角 (AoA): 我机头指向 与 我-敌连线 的夹角
            vec_to_enemy = normalize(nearest_enemy.pos - agent.pos)
            my_heading = normalize(agent.vel)
            dot = np.dot(vec_to_enemy, my_heading)
            
            # 如果机头指向敌机 (dot > 0.9)，给奖励
            if dot > 0.9:
                reward += 0.05
                
        return reward