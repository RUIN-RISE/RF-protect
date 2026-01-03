import torch
import torch.nn as nn
import os
import matplotlib.pyplot as plt
import numpy as np
from torch.utils.data import DataLoader

# 从你的 dataloader.py 导入 Dataset
from dataloader import RealHumanTrajectoryDataset

# 从 cGAN.py 导入 Generator 和 Discriminator
from cGAN import Generator, Discriminator
from FID import evaluate_fid

# --- 配置参数 (与 cGAN.py 中的保持一致) ---
LATENT_DIM = 100
TRACE_LENGTH = 50
COORD_DIM = 2
NUM_CLASSES = 5
HIDDEN_SIZE = 512

EPOCHS = 6000  # 增加 Epochs 以获得更好的训练效果，可以根据实际情况调整
BATCH_SIZE = 64
LR_G = 0.0004
LR_D = 0.0001
BETA1 = 0.5  # Adam 优化器的 beta1 参数，GAN中常用 0.5
BETA2 = 0.999

# --- 设备设置 ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# --- 实例化模型 ---
generator = Generator().to(device)
discriminator = Discriminator().to(device)

# --- 优化器 ---
optimizer_G = torch.optim.Adam(generator.parameters(), lr=LR_G, betas=(BETA1, BETA2))
optimizer_D = torch.optim.Adam(
    discriminator.parameters(), lr=LR_D, betas=(BETA1, BETA2)
)

# --- 损失函数 ---
adversarial_loss = torch.nn.BCELoss()  # Binary Cross-Entropy Loss

# --- 数据加载 ---
gt_root_dir = "Radar_data/trajs_gt"  # 确保路径正确
dataset = RealHumanTrajectoryDataset(gt_root_dir=gt_root_dir)
dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

# --- 训练循环 ---
print("Starting training...")
g_losses = []
d_losses = []
fid_scores = []  # 记录 FID 变化

for epoch in range(EPOCHS):
    for i, (real_trajs, real_labels) in enumerate(dataloader):

        # 将数据移到 GPU (如果可用)
        real_trajs = real_trajs.to(device)
        real_labels = real_labels.to(device)

        # 真实/虚假标签
        # valid = torch.ones(real_trajs.size(0), 1, device=device)
        # fake = torch.zeros(real_trajs.size(0), 1, device=device)

        # 真实标签：0.9 到 1.0 之间的随机数
        valid = (torch.rand(real_trajs.size(0), 1, device=device) * 0.1) + 0.9

        # 虚假标签：0.0 到 0.1 之间的随机数
        fake = torch.rand(real_trajs.size(0), 1, device=device) * 0.1

        # ---------------------
        #  训练 Discriminator
        # ---------------------
        optimizer_D.zero_grad()

        # 真实数据
        real_pred = discriminator(real_trajs, real_labels)
        d_real_loss = adversarial_loss(real_pred, valid)

        # 生成假数据
        z = torch.randn(real_trajs.size(0), LATENT_DIM, device=device)
        # 确保假标签分布也覆盖了所有类别，或者从真实标签中采样
        gen_labels = torch.randint(0, NUM_CLASSES, (real_trajs.size(0),), device=device)
        gen_trajs = generator(z, gen_labels)

        # 假数据 (detach() 阻止梯度流向 G)
        fake_pred = discriminator(gen_trajs.detach(), gen_labels)
        d_fake_loss = adversarial_loss(fake_pred, fake)

        # 总的判别器损失
        d_loss = (d_real_loss + d_fake_loss) / 2
        d_loss.backward()
        optimizer_D.step()

        # -----------------
        #  训练 Generator
        # -----------------
        optimizer_G.zero_grad()

        # 生成器希望判别器将假数据判为真
        gen_pred_for_g = discriminator(gen_trajs, gen_labels)
        g_loss = adversarial_loss(gen_pred_for_g, valid)

        g_loss.backward()
        optimizer_G.step()

    # --- 记录损失并打印进度 ---
    g_losses.append(g_loss.item())
    d_losses.append(d_loss.item())

    if epoch % 100 == 0:  # 每隔一定 epoch 打印一次
        if epoch % 500 == 0:
            current_fid = evaluate_fid(generator, dataset, num_samples=1000)
            fid_scores.append(current_fid)
            print(
                f"[Epoch {epoch}/{EPOCHS}] [D loss: {d_loss.item():.4f}] [G loss: {g_loss.item():.4f}] [FID: {current_fid:.4f}]"
            )
        else:
            print(
                f"[Epoch {epoch}/{EPOCHS}] [D loss: {d_loss.item():.4f}] [G loss: {g_loss.item():.4f}]"
            )


print("Training finished.")

# --- 保存模型 (可选) ---
torch.save(generator.state_dict(), "generator.pth")
torch.save(discriminator.state_dict(), "discriminator.pth")

# --- 绘制损失曲线 (可选) ---
plt.figure(figsize=(10, 5))
plt.plot(g_losses, label="Generator Loss")
plt.plot(d_losses, label="Discriminator Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("GAN Training Losses")
plt.legend()
plt.grid(True)
plt.show()


def denormalize(traj_norm, dataset):
    """
    将 [-1, 1] 的数据还原回真实坐标
    公式: x_real = (x_norm + 1) / 2 * (max - min) + min
    """
    denom = dataset.global_max - dataset.global_min
    traj_0_1 = (traj_norm + 1) / 2
    traj_real = traj_0_1 * denom + dataset.global_min
    return traj_real


# --- 2. 轨迹生成与可视化 (类似 Figure 12 左图) ---
def visualize_comparison(generator, dataset, num_samples_per_class=2):
    """
    绘制对比图：每一列是一个类别，展示真实的轨迹和生成的轨迹
    """
    generator.eval()
    device = next(generator.parameters()).device

    # 获取一些真实数据
    # 为了演示方便，我们遍历 dataset 找不同类别的样本（这在大量数据时可能慢，但在测试集上还好）
    real_samples = {i: [] for i in range(5)}

    # 随机从 dataset 抽取一些数据填满 real_samples
    indices = np.random.permutation(len(dataset))
    for idx in indices:
        traj, label = dataset[idx]
        lbl = label.item()
        if len(real_samples[lbl]) < num_samples_per_class:
            real_samples[lbl].append(traj.numpy())

        # 如果所有类别都找够了就停止
        if all(len(v) >= num_samples_per_class for v in real_samples.values()):
            break

    # 设置绘图
    fig, axes = plt.subplots(
        num_samples_per_class, 5, figsize=(20, 4 * num_samples_per_class)
    )
    # 5列对应 Class 0 到 Class 4

    for class_idx in range(5):
        # --- 1. 生成假数据 (Fake) ---
        # 构造输入
        z = torch.randn(
            num_samples_per_class, 100, device=device
        )  # 假设 latent_dim=100
        labels = torch.full(
            (num_samples_per_class,), class_idx, device=device, dtype=torch.long
        )

        with torch.no_grad():
            fake_trajs_norm = generator(z, labels).cpu().numpy()

        # --- 2. 绘图 ---
        for row in range(num_samples_per_class):
            if num_samples_per_class > 1:
                ax = axes[row, class_idx]
            else:
                ax = axes[class_idx]

            # 获取对应的真实数据 (如果该类别在 dataset 中存在)
            if len(real_samples[class_idx]) > row:
                real_traj_norm = real_samples[class_idx][row]
                real_traj = denormalize(real_traj_norm, dataset)
                ax.plot(
                    real_traj[:, 0], real_traj[:, 1], "b--", label="Real", alpha=0.6
                )
                ax.scatter(
                    real_traj[0, 0], real_traj[0, 1], c="blue", marker="x"
                )  # 起点

            # 获取生成的假数据
            fake_traj = denormalize(fake_trajs_norm[row], dataset)
            ax.plot(fake_traj[:, 0], fake_traj[:, 1], "r-", label="Fake", alpha=0.8)
            ax.scatter(fake_traj[0, 0], fake_traj[0, 1], c="red", marker="o")  # 起点

            ax.set_title(f"Class {class_idx} (Range {class_idx}-{class_idx+1}m)")
            ax.grid(True)
            ax.axis("equal")  # 保持比例，这对于轨迹很重要

            # 只在第一个图显示图例
            if row == 0 and class_idx == 0:
                ax.legend()

    plt.tight_layout()
    plt.show()


print("Visualizing generated trajectories...")
visualize_comparison(generator, dataset)
