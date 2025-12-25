import numpy as np
from utils.geometry import quat_to_euler, body_to_earth, euler_to_quat, normalize

# 常量定义
G0 = 9.81              # 重力加速度 (m/s^2)
R_EARTH = 6371000.0    # 地球半径 (m)
RHO_SL = 1.225         # 海平面空气密度 (kg/m^3)
SOUND_SPEED = 340.0    # 海平面音速 (m/s)

class FlightDynamics:
    def __init__(self, initial_pos, initial_vel, initial_quat):
        """
        :param initial_pos: np.array [x, y, z] (z up)
        :param initial_vel: np.array [vx, vy, vz] (Earth frame)
        :param initial_quat: np.array [w, x, y, z]
        """
        self.pos = np.array(initial_pos, dtype=np.float64)
        self.vel = np.array(initial_vel, dtype=np.float64)
        self.quat = np.array(initial_quat, dtype=np.float64) # Attitude quaternion
        self.mass = 12000.0  # 假设质量 kg (F-16 class)
        self.fuel = 3000.0   # 燃油 kg
        
        # 气动系数 (Parametric Model)
        self.S_wing = 27.87  # 机翼面积 m^2
        self.CD0 = 0.02      # 零升阻力系数
        self.K = 0.15        # 诱导阻力系数 (CD = CD0 + K * CL^2)
        self.max_thrust_sl = 120000.0 # 海平面最大推力 (N)

    def get_atmos(self, altitude):
        """简化的标准大气模型"""
        if altitude < 0: altitude = 0
        # 密度随高度指数衰减
        rho = RHO_SL * np.exp(-altitude / 9300.0) 
        return rho

    def get_mach(self, v_mag, altitude):
        # 简化的声速随高度变化 (对流层内)
        a = SOUND_SPEED * max(0.8, (1 - 2.25e-5 * altitude)) 
        return v_mag / a

    def step(self, action_cmd, dt=0.01):
        """
        核心积分步进 (Runge-Kutta 2 or Semi-Implicit Euler)
        action_cmd: {
            'throttle': [0, 1],
            'target_g': float,
            'target_roll': float (rad)
        }
        """
        # 1. 提取状态
        speed = np.linalg.norm(self.vel)
        if speed < 1.0: speed = 1.0 # 避免除零
        altitude = self.pos[2]
        rho = self.get_atmos(altitude)
        mach = self.get_mach(speed, altitude)
        
        # 当前欧拉角
        curr_rpy = quat_to_euler(self.quat)
        curr_roll, curr_pitch, curr_yaw = curr_rpy

        # 2. 控制响应 (假设飞控系统能完美响应姿态指令 - 实际上这里应该有PID延迟)
        # 简单的姿态更新模型：向目标滚转角渐进
        target_roll = np.clip(action_cmd['target_roll'], -np.pi, np.pi)
        roll_rate = 3.0 # rad/s (最大滚转速率)
        roll_diff = target_roll - curr_roll
        # 限制单步最大转角
        d_roll = np.clip(roll_diff, -roll_rate * dt, roll_rate * dt)
        new_roll = curr_roll + d_roll
        
        # 3. 计算升力与过载
        # 限制最大过载依据当前动压 (Dynamic Pressure) Q = 0.5 * rho * v^2
        Q = 0.5 * rho * speed**2
        
        # 目标过载 (n)
        target_n = action_cmd['target_g']
        
        # 物理限制：最大升力系数 CL_max
        CL_max = 1.8 
        max_lift = CL_max * Q * self.S_wing
        max_g_aero = max_lift / (self.mass * G0)
        
        # 实际能达到的过载
        n = np.clip(target_n, -3.0, min(9.0, max_g_aero))
        
        # 计算所需升力 L = n * m * g
        lift = n * self.mass * G0
        CL = lift / (Q * self.S_wing + 1e-6)

        # 4. 计算阻力 (Drag)
        # 跨音速波阻增加
        wave_drag_factor = 1.0
        if 0.9 < mach < 1.2:
            wave_drag_factor = 1.0 + 2.0 * (mach - 0.9) # 简单的波阻模拟
        
        CD = (self.CD0 + self.K * (CL**2)) * wave_drag_factor
        drag = CD * Q * self.S_wing

        # 5. 计算推力 (Thrust)
        throttle = np.clip(action_cmd['throttle'], 0.0, 1.0)
        # 推力随高度衰减
        thrust_avail = self.max_thrust_sl * (rho / RHO_SL) * throttle
        
        # 6. 力学方程 (Earth Frame)
        # 速度方向单位向量
        v_norm = self.vel / speed
        
        # 升力方向：垂直于速度，并在滚转平面内
        # 这是一个简化处理：假设升力总是垂直于速度矢量并指向上方(机体坐标系z轴负向)，然后旋转到当前roll角
        # 更严谨的做法是先构建机体坐标系，再转回惯性系
        
        # 构建临时的机体坐标系基向量
        # 假设 Pitch 实际上等于 速度矢量的 俯仰角 (Alpha=0 近似，对于3-DoF够用了)
        vel_pitch = np.arcsin(v_norm[2])
        vel_yaw = np.arctan2(v_norm[1], v_norm[0])
        
        # 从纯速度方向生成的姿态四元数 (无滚转)
        q_vel = euler_to_quat(0, vel_pitch, vel_yaw)
        
        # 加上滚转角
        q_roll = euler_to_quat(new_roll, 0, 0) # 这是一个局部旋转
        # 四元数乘法 q_final = q_vel * q_roll (注意顺序)
        # 为了简化，我们直接在力上操作
        
        # 重力
        fg = np.array([0, 0, -self.mass * G0])
        
        # 气动力 (机体轴)
        # 推力沿机头 (近似沿速度方向)
        f_thrust = thrust_avail * v_norm 
        # 阻力反向于速度
        f_drag = -drag * v_norm
        
        # 升力：
        # 升力在 "速度坐标系" 中指向 Z轴(上)，然后绕 X轴(速度) 滚转 roll 角
        # L_vec_vel_frame = [0, -L*sin(roll), L*cos(roll)] (如果z是上)
        # 这里需要仔细处理坐标系
        
        # 计算升力方向矢量
        # 1. 找到水平右侧向量 (World Up x Velocity)
        world_up = np.array([0, 0, 1])
        right_vec = np.cross(v_norm, world_up)
        if np.linalg.norm(right_vec) < 1e-3: # 垂直飞行时
            right_vec = np.array([1, 0, 0])
        right_vec = normalize(right_vec)
        
        # 2. 找到“升力零位”向量 (Velocity x Right) -> 此时升力指向上
        lift_up_vec = np.cross(right_vec, v_norm)
        
        # 3. 旋转 lift_up_vec 绕 v_norm 转 new_roll 弧度
        # Rodrigues' rotation formula
        lift_dir = lift_up_vec * np.cos(new_roll) + \
                   np.cross(v_norm, lift_up_vec) * np.sin(new_roll) + \
                   v_norm * np.dot(v_norm, lift_up_vec) * (1 - np.cos(new_roll))
                   
        f_lift = lift * lift_dir

        # 总合力
        f_total = f_thrust + f_drag + f_lift + fg
        
        # 加速度
        acc = f_total / self.mass
        
        # 7. 积分更新
        self.pos += self.vel * dt + 0.5 * acc * dt**2
        self.vel += acc * dt
        
        # 更新姿态四元数 (近似为速度方向 + 滚转)
        # 注意：这里我们强制将机头指向对准了速度矢量（忽略Alpha），
        # 并在其基础上叠加滚转。对于中远距空战RL这是可接受的简化。
        final_pitch = np.arcsin(normalize(self.vel)[2])
        final_yaw = np.arctan2(self.vel[1], self.vel[0])
        self.quat = euler_to_quat(new_roll, final_pitch, final_yaw)
        
        return self.pos, self.vel, speed, n