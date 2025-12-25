import numpy as np
from sim_core.entities.base import Entity
from utils.geometry import get_distance, get_vector, normalize

class Missile(Entity):
    def __init__(self, uid, team, launcher, target):
        super().__init__(uid, team)
        self.launcher_uid = launcher.uid
        self.target = target # 目标实体对象
        
        # 初始状态继承自载机
        self.pos = launcher.pos.copy()
        # 导弹初始速度 = 载机速度 + 弹射速度(指向机头)
        launch_dir = normalize(launcher.vel)
        self.vel = launcher.vel + launch_dir * 50.0 
        
        # 导弹性能参数
        self.max_speed = 1500.0 # ~Mach 4.5
        self.thrust = 20000.0    # 动力段推力
        self.burn_time = 15.0   # 动力时间 10s
        self.time_alive = 0.0
        self.turn_rate_max = np.deg2rad(40.0) # 最大过载能力对应转弯率
        self.fov = np.deg2rad(45.0) # 导引头视场
        
        # 制导参数
        self.N_pn = 4.0 # 比例导引系数
        
        self.state = "Boost" # Boost, Coast, Terminal, Dead

    def replan(self, enemies):
        """
        重规划逻辑：当锁定目标死亡时触发
        """
        print(f"Missile {self.uid}: Target {self.target.uid} is DEAD. Scanning...")
        
        best_target = None
        min_cost = float('inf')
        
        my_dir = normalize(self.vel)
        
        for enemy in enemies:
            if not enemy.is_active:
                continue
                
            dist = get_distance(self.pos, enemy.pos)
            
            # 1. 距离筛选 (超过30km就不追了，能量不够)
            if dist > 30000: 
                continue
                
            # 2. 角度筛选 (必须在FOV内)
            vec_to_enemy = normalize(enemy.pos - self.pos)
            angle = np.arccos(np.clip(np.dot(my_dir, vec_to_enemy), -1, 1))
            if angle > self.fov:
                continue
                
            # 3. 优选策略：选择视线角速率最小的 (最容易撞上的)
            # 简化 Cost：距离 + 角度惩罚
            cost = dist + angle * 5000 
            
            if cost < min_cost:
                min_cost = cost
                best_target = enemy
                
        if best_target:
            print(f"Missile {self.uid}: Re-locked on Enemy {best_target.uid}!")
            self.target = best_target
            return True
        else:
            print(f"Missile {self.uid}: No valid targets found. Self-destructing.")
            self.is_active = False
            return False

    def update(self, dt, enemies):
        if not self.is_active:
            return False, None # hit, target_uid
            
        self.time_alive += dt
        
        # --- 1. 目标有效性检查 ---
        if self.target.is_active is False:
            # 目标死亡，尝试重规划
            success = self.replan(enemies)
            if not success:
                return False, None

        # --- 2. 比例导引 (Proportional Navigation) ---
        # 视线矢量 R
        r_vec = self.target.pos - self.pos
        dist = np.linalg.norm(r_vec)
        r_dir = r_vec / (dist + 1e-6)
        
        # 接近速度 Vc
        v_rel = self.target.vel - self.vel
        vc = -np.dot(v_rel, r_dir) # 接近速率 (scalar)
        
        # 视线角速率 Omega (关键)
        # Omega = (R x V_rel) / |R|^2
        omega_vec = np.cross(r_vec, v_rel) / (dist**2 + 1e-6)
        
        # 理想加速度指令 a_cmd = N * Vc * Omega
        # 修正：加速度方向应该垂直于导弹速度矢量
        # 经典PN公式 a = N * V_closing * Omega
        
        acc_magnitude = self.N_pn * vc * np.linalg.norm(omega_vec)
        
        # 计算加速度方向 (垂直于当前速度，指向目标预测点)
        # 简化版：直接向 omega x v_missile 方向拉
        acc_dir = normalize(np.cross(self.vel, omega_vec))
        
        # 如果 omega 为 0 (对头或纯尾追)，可能导致 acc_dir 为 0
        if np.linalg.norm(acc_dir) < 0.1:
            acc_dir = np.zeros(3)

        # 限制最大过载 (40G)
        max_acc = 40.0 * 9.81
        acc_cmd = np.clip(acc_magnitude, -max_acc, max_acc) * acc_dir

        # --- 3. 动力学积分 ---
        # 推力
        thrust_vec = np.zeros(3)
        if self.time_alive < self.burn_time:
            thrust_vec = normalize(self.vel) * (self.thrust / 200.0) # 假设质量200kg
            
        # 阻力 (简化)
        drag_vec = -normalize(self.vel) * 0.01 * np.linalg.norm(self.vel)**2 / 200.0
        
        total_acc = acc_cmd + thrust_vec + drag_vec
        
        self.vel += total_acc * dt
        self.pos += self.vel * dt


        
        # --- 4. 命中判定 (Proximity Fuse) [修改] ---
        step_dist = np.linalg.norm(self.vel) * dt
        
        # [修改 1] 增大基础杀伤半径：30 -> 150
        # 对于 1500m/s 的高速物体，150m 的判定圈更合理，能防止漏判
        fuse_radius = max(150.0, step_dist) 
        
        # [修改 2] 添加距离调试日志 (当距离小于 1000米 时)
        if dist < 1000.0:
            print(f"Debug: Missile {self.uid} dist to {self.target.uid}: {dist:.1f}m (Fuse: {fuse_radius:.1f}m)")

        if dist < fuse_radius and self.time_alive > 0.5:
            self.is_active = False
            self.target.hp -= 100
            self.target.is_active = False
            # 打印详细命中信息
            print(f">>> BOOM! Missile {self.uid} hit {self.target.uid} at Dist={dist:.2f}m")
            return True, self.target.uid
            
        if np.linalg.norm(self.vel) < 100:
            self.is_active = False
            
        return False, None