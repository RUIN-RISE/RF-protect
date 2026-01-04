import torch
import torch.nn as nn
import os
import matplotlib.pyplot as plt
import numpy as np
import random
from torch.utils.data import DataLoader

from dataloader import RealHumanTrajectoryDataset
from cGAN import Generator, Discriminator
from FID import evaluate_fid

# 设置随机种子
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f">>> Random seed set to: {seed}")

set_seed(42)

# 配置参数
LATENT_DIM = 100
TRACE_LENGTH = 50
COORD_DIM = 2
NUM_CLASSES = 5
HIDDEN_SIZE = 512

EPOCHS = 20000
BATCH_SIZE = 64
LR_G = 0.0004
LR_D = 0.0001
BETA1 = 0.5
BETA2 = 0.999

# 设备与模型实例化
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

generator = Generator().to(device)
discriminator = Discriminator().to(device)

optimizer_G = torch.optim.Adam(generator.parameters(), lr=LR_G, betas=(BETA1, BETA2))
optimizer_D = torch.optim.Adam(discriminator.parameters(), lr=LR_D, betas=(BETA1, BETA2))

adversarial_loss = torch.nn.BCELoss()

# 数据加载
gt_root_dir = "Radar_data/trajs_gt"
dataset = RealHumanTrajectoryDataset(gt_root_dir=gt_root_dir)
dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

# 辅助函数：反归一化与绘图
def denormalize(traj_norm, dataset):
    denom = dataset.global_max - dataset.global_min
    traj_0_1 = (traj_norm + 1) / 2
    traj_real = traj_0_1 * denom + dataset.global_min
    return traj_real

def save_training_plots(g_losses, d_losses, fid_scores, save_path="results/training_metrics.png"):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 10))

    ax1.plot(g_losses, label="Generator Loss", color='tab:red', alpha=0.7)
    ax1.plot(d_losses, label="Discriminator Loss", color='tab:blue', alpha=0.7)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("GAN Training Losses")
    ax1.legend()
    ax1.grid(True, linestyle='--', alpha=0.6)

    epochs_fid = [i * 500 for i in range(len(fid_scores))]
    ax2.plot(epochs_fid, fid_scores, label="FID Score", color='tab:green', marker='o')
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("FID Score")
    ax2.set_title("FID Score Evolution (Lower is better)")
    ax2.legend()
    ax2.grid(True, linestyle='--', alpha=0.6)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close(fig)

def visualize_comparison(generator, dataset, num_samples_per_class=2, save_path="results/trajectory_comparison.png"):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    generator.eval()
    
    real_samples = {i: [] for i in range(NUM_CLASSES)}
    indices = np.random.permutation(len(dataset))
    for idx in indices:
        traj, label = dataset[idx]
        lbl = label.item()
        if len(real_samples[lbl]) < num_samples_per_class:
            real_samples[lbl].append(traj.numpy())
        if all(len(v) >= num_samples_per_class for v in real_samples.values()):
            break

    fig, axes = plt.subplots(num_samples_per_class, NUM_CLASSES, figsize=(20, 4 * num_samples_per_class))

    for class_idx in range(NUM_CLASSES):
        z = torch.randn(num_samples_per_class, LATENT_DIM, device=device)
        labels = torch.full((num_samples_per_class,), class_idx, device=device, dtype=torch.long)
        with torch.no_grad():
            fake_trajs_norm = generator(z, labels).cpu().numpy()

        for row in range(num_samples_per_class):
            ax = axes[row, class_idx] if num_samples_per_class > 1 else axes[class_idx]
            if len(real_samples[class_idx]) > row:
                real_t = denormalize(real_samples[class_idx][row], dataset)
                ax.plot(real_t[:, 0], real_t[:, 1], "b--", label="Real", alpha=0.5)
                ax.scatter(real_t[0, 0], real_t[0, 1], c="blue", marker="x", s=60, label="Real Start" if row==0 else "")
            
            fake_t = denormalize(fake_trajs_norm[row], dataset)
            ax.plot(fake_t[:, 0], fake_t[:, 1], "r-", label="Fake", alpha=0.8)
            ax.scatter(fake_t[0, 0], fake_t[0, 1], c="red", marker="o", edgecolors='k', s=60, label="Fake Start" if row==0 else "", zorder=5)
            ax.set_title(f"Class {class_idx}")
            ax.axis("equal")
            if row == 0 and class_idx == 0: ax.legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close(fig)

# training loop
print("Starting training...")
g_losses, d_losses, fid_scores = [], [], []

for epoch in range(EPOCHS):
    for i, (real_trajs, real_labels) in enumerate(dataloader):
        batch_size = real_trajs.size(0)
        real_trajs, real_labels = real_trajs.to(device), real_labels.to(device)

        # 标签平滑 (Label Smoothing)
        valid = (torch.rand(batch_size, 1, device=device) * 0.1) + 0.9
        fake = torch.rand(batch_size, 1, device=device) * 0.1

        # 训练 Discriminator
        optimizer_D.zero_grad()
        real_pred = discriminator(real_trajs, real_labels)
        d_real_loss = adversarial_loss(real_pred, valid)

        z = torch.randn(batch_size, LATENT_DIM, device=device)
        gen_labels = torch.randint(0, NUM_CLASSES, (batch_size,), device=device)
        gen_trajs = generator(z, gen_labels)

        fake_pred = discriminator(gen_trajs.detach(), gen_labels)
        d_fake_loss = adversarial_loss(fake_pred, fake)

        d_loss = (d_real_loss + d_fake_loss) / 2
        d_loss.backward()
        optimizer_D.step()

        # Generator
        optimizer_G.zero_grad()
        gen_pred_for_g = discriminator(gen_trajs, gen_labels)
        g_loss = adversarial_loss(gen_pred_for_g, valid)
        g_loss.backward()
        optimizer_G.step()

    g_losses.append(g_loss.item())
    d_losses.append(d_loss.item())

    if epoch % 100 == 0:
        status = f"[Epoch {epoch}/{EPOCHS}] [D loss: {d_loss.item():.4f}] [G loss: {g_loss.item():.4f}]"
        if epoch % 500 == 0:
            current_fid = evaluate_fid(generator, dataset, num_samples=1000)
            fid_scores.append(current_fid)
            status += f" [FID: {current_fid:.4f}]"
        print(status)

# 保存结果
print("Training finished. Saving results...")
os.makedirs("models", exist_ok=True)
torch.save(generator.state_dict(), "models/generator_final.pth")
torch.save(discriminator.state_dict(), "models/discriminator_final.pth")

save_training_plots(g_losses, d_losses, fid_scores)
visualize_comparison(generator, dataset)
print("All files saved in 'models/' and 'results/' directories.")