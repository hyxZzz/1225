import sys
import os
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# 路径黑魔法：确保能导入 sim_core
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from sim_core.entities.aircraft import Aircraft
from sim_core.entities.missile import Missile

def test_replan():
    print(">>> 开始导弹重规划测试 (Re-targeting Test) <<<")
    
    # 1. 初始化战场实体
    # 红方载机 (原点)
    red_jet = Aircraft(uid="Red_1", team=0, init_pos=[0, 0, 5000], init_vel=[300, 0, 0])
    
    # 蓝方靶机 A (正前方 10km) -> 首选目标
    blue_target_a = Aircraft(uid="Blue_A", team=1, init_pos=[10000, 0, 5000], init_vel=[200, 0, 0])
    
    # 蓝方靶机 B (侧方 10km, Y=3000) -> 备选目标
    blue_target_b = Aircraft(uid="Blue_B", team=1, init_pos=[10000, 3000, 5000], init_vel=[200, 0, 0])
    
    enemies = [blue_target_a, blue_target_b]
    
    # 2. 发射导弹 (锁定 Target A)
    missile = Missile(uid="Missile_01", team=0, launcher=red_jet, target=blue_target_a)
    print(f"Initial Lock: {missile.target.uid}")

    # 数据记录
    traj_missile = []
    traj_a = []
    traj_b = []
    
    dt = 0.05
    max_steps = 400 # 10秒
    
    target_killed = False
    
    for i in range(max_steps):
        t = i * dt
        
        # --- 记录轨迹 ---
        traj_missile.append(missile.pos.copy())
        traj_a.append(blue_target_a.pos.copy())
        traj_b.append(blue_target_b.pos.copy())
        
        # --- 触发事件：T=2.0秒时，Target A 突然死亡 ---
        if t > 2.0 and not target_killed:
            print(f"\n[EVENT] T={t:.2f}s: Target Blue_A has been KILLED by teammate!")
            blue_target_a.is_active = False # 强制死亡
            target_killed = True
            
        # --- 实体更新 ---
        # 飞机简单直线飞行 (维持 Action 0)
        blue_target_a.step(0, dt)
        blue_target_b.step(0, dt)
        
        # 导弹更新 (传入敌机列表以供重规划)
        hit, hit_uid = missile.update(dt, enemies)
        
        # --- 状态检查 ---
        if target_killed and missile.target.uid == "Blue_B":
            # 只要检测到目标变成了B，测试就算逻辑通过
            pass 
            
        if hit:
            print(f"\n[RESULT] T={t:.2f}s: Missile HIT {hit_uid}!")
            break
            
        if not missile.is_active:
            print(f"\n[RESULT] Missile died (Fuel/Miss) at T={t:.2f}s")
            break

    # --- 验证结果 ---
    if missile.target.uid == "Blue_B" and hit:
        print("\n✅ 测试通过：导弹成功检测到目标死亡，重规划并击落了备选目标！")
    else:
        print(f"\n❌ 测试失败：最终目标是 {missile.target.uid}, 是否命中: {hit}")

    # --- 3D 可视化 ---
    plot_trajectory(traj_missile, traj_a, traj_b)

def plot_trajectory(m_traj, a_traj, b_traj):
    m = np.array(m_traj)
    a = np.array(a_traj)
    b = np.array(b_traj)
    
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    # 画轨迹
    ax.plot(m[:,0], m[:,1], m[:,2], 'r-', label='Missile', linewidth=2)
    ax.plot(a[:,0], a[:,1], a[:,2], 'b--', label='Target A (Dead at 2s)')
    ax.plot(b[:,0], b[:,1], b[:,2], 'g-', label='Target B (Secondary)')
    
    # 画起点和终点
    ax.scatter(m[0,0], m[0,1], m[0,2], c='r', marker='o')
    ax.text(m[0,0], m[0,1], m[0,2], "Launch")
    
    ax.set_title('Missile Re-targeting Simulation')
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_zlabel('Altitude (m)')
    ax.legend()
    
    # 调整视角以便观察转向
    ax.view_init(elev=30, azim=-60)
    
    output_path = 'missile_test_result.png'
    plt.savefig(output_path)
    print(f"轨迹图已保存至: {output_path}")
    # plt.show()

if __name__ == "__main__":
    test_replan()