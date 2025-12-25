import os
import time
import argparse
from agents.red_rl.trainer import RedTrainer

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=1000)
    parser.add_argument('--steps', type=int, default=2000, help="Steps per epoch")
    args = parser.parse_args()
    
    # 配置参数
    config = {
        'lr': 3e-4,
        'gamma': 0.99,
        'lam': 0.95,
        'clip_ratio': 0.2,
        'train_iters': 10,       # 每次数据采集后更新10次
        'target_kl': 0.01,
        'entropy_coef': 0.01,    # 熵系数，初期设大一点鼓励乱飞
        'steps_per_epoch': args.steps
    }
    
    # 创建保存目录
    if not os.path.exists('./checkpoints'):
        os.makedirs('./checkpoints')
        
    trainer = RedTrainer(config)
    
    print(">>> Start Training...")
    start_time = time.time()
    
    for epoch in range(args.epochs):
        # 1. 采集数据
        trainer.collect_rollouts()
        
        # 2. 更新网络
        loss_pi, loss_v, entropy = trainer.update()
        
        # 3. 日志打印
        if epoch % 10 == 0:
            elapsed = time.time() - start_time
            print(f"Epoch {epoch} | Time {elapsed:.0f}s | "
                  f"LossPi {loss_pi:.4f} | LossV {loss_v:.4f} | Entropy {entropy:.4f}")
            
        # 4. 定期保存
        if epoch % 50 == 0:
            trainer.save_model(f"./checkpoints/model_epoch_{epoch}.pt")

if __name__ == "__main__":
    main()