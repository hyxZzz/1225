import torch
import numpy as np
import yaml
import argparse
from envs.combat_env import CombatEnv_8v8
from agents.red_rl.policy import RedPolicy
from utils.render_tool import RenderTool

def load_config(path):
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)

def run_evaluation(model_path):
    # 1. 加载配置
    train_config = load_config("configs/train_config.yaml")
    
    # 2. 初始化环境
    env = CombatEnv_8v8()
    obs_dict = env.reset()
    
    # 3. 初始化并加载策略
    policy = RedPolicy(train_config['train'])
    
    if model_path:
        print(f"Loading model from {model_path}...")
        state_dict = torch.load(model_path, map_location='cpu')
        policy.load_state_dict(state_dict)
    else:
        print("Warning: No model path provided, using random weights.")
    
    policy.eval() # 切换到评估模式
    
    # 4. 初始化渲染器
    renderer = RenderTool()
    
    # 5. 仿真循环
    done = False
    step = 0
    max_steps = 1500
    
    red_uids = [f"Red_{i}" for i in range(8)]
    
    print(">>> Start Simulation Loop...")
    while not done and step < max_steps:
        # 记录当前帧用于渲染
        renderer.record_frame(env.sim)
        
        # --- 构造 Batch Obs ---
        # 必须对齐到 8 个智能体，与训练时一致
        batch_obs = {
            k: np.zeros((8, *v.shape), dtype=np.float32) 
            for k, v in list(obs_dict.values())[0].items()
        }
        
        for i, uid in enumerate(red_uids):
            if uid in obs_dict:
                for k in batch_obs:
                    batch_obs[k][i] = obs_dict[uid][k]
        
        # --- 策略推理 ---
        # deterministic=True: 评估时使用确定性策略（选概率最大的动作）
        acts, _, _ = policy.act(batch_obs, deterministic=True)
        
        # --- 转换动作 ---
        # 简单的映射逻辑 (参考 Trainer)
        env_actions = {}
        all_enemies = [p for p in env.sim.aircrafts if p.team == 1]
        
        for i, uid in enumerate(red_uids):
            if uid not in obs_dict: continue
            
            man_id = acts[0][i]
            tar_idx = acts[1][i]
            
            fire_target = None
            if tar_idx < len(all_enemies) and all_enemies[tar_idx].is_active:
                fire_target = all_enemies[tar_idx].uid
                
            env_actions[uid] = {'maneuver': man_id, 'fire_target': fire_target}
            
        # --- 环境步进 ---
        obs_dict, _, dones, _ = env.step(env_actions)
        
        if dones.get("__all__", False):
            done = True
            
        step += 1
        if step % 100 == 0:
            print(f"Step {step}: Reds Alive={len(obs_dict)}")
            
    print(">>> Simulation Finished.")
    
    # 6. 播放结果
    renderer.animate()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="", help="Path to .pt model file")
    args = parser.parse_args()
    
    run_evaluation(args.model)