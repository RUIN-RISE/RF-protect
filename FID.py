import numpy as np
from scipy import linalg  # 新增：用于矩阵平方根计算
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torch.nn.functional as F  # 确保导入这个

LATENT_DIM = 100
TRACE_LENGTH = 50
COORD_DIM = 2
NUM_CLASSES = 5
HIDDEN_SIZE = 512
BATCH_SIZE = 64


# ==========================================
#  新增：FID 计算核心函数
# ==========================================
def calculate_frechet_distance(mu1, sigma1, mu2, sigma2, eps=1e-6):
    """
    计算两个高斯分布之间的 Fréchet Distance (即 Wasserstein-2 distance)
    """
    mu1 = np.atleast_1d(mu1)
    mu2 = np.atleast_1d(mu2)

    sigma1 = np.atleast_2d(sigma1)
    sigma2 = np.atleast_2d(sigma2)

    assert (
        mu1.shape == mu2.shape
    ), "Training and test mean vectors have different lengths"
    assert (
        sigma1.shape == sigma2.shape
    ), "Training and test covariances have different dimensions"

    diff = mu1 - mu2

    # 计算协方差矩阵的乘积的平方根: (Sigma1 * Sigma2)^(1/2)
    covmean, _ = linalg.sqrtm(sigma1.dot(sigma2), disp=False)

    # 如果结果包含复数（数值误差导致），取实部
    if not np.isfinite(covmean).all():
        msg = (
            "fid calculation produces singular product; adding %s to diagonal of cov estimates"
            % eps
        )
        print(msg)
        offset = np.eye(sigma1.shape[0]) * eps
        covmean = linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset))

    if np.iscomplexobj(covmean):
        if not np.allclose(np.diagonal(covmean).imag, 0, atol=1e-3):
            m = np.max(np.abs(covmean.imag))
            raise ValueError("Imaginary component {}".format(m))
        covmean = covmean.real

    tr_covmean = np.trace(covmean)

    return diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2) - 2 * tr_covmean


def evaluate_fid(generator, dataset, num_samples=1000):
    """
    计算 FID，包含针对维度不匹配的自动降采样修复
    """
    generator.eval()
    device = next(generator.parameters()).device

    # 获取目标长度 (从全局变量或生成器推断)
    target_length = 50  # 你的生成器输出是 50
    target_dim = target_length * 2  # 100

    # --- 1. 获取真实数据 (Real Data) ---
    real_data_list = []
    # 注意：这里 batch_size 设大一点以加快读取，shuffle=False 保证确定性
    temp_loader = DataLoader(dataset, batch_size=64, shuffle=False)

    for real_trajs, _ in temp_loader:
        # real_trajs shape 可能是 [Batch, 500, 2] 或者 [Batch, 1000]

        # 1. 如果数据是打平的 [Batch, 1000]，先 reshape 回 [Batch, 500, 2]
        if real_trajs.dim() == 2:
            batch_size = real_trajs.size(0)
            real_trajs = real_trajs.view(batch_size, -1, 2)

        # 2. 检查长度并进行降采样
        current_len = real_trajs.size(1)  # 例如 500
        if current_len != target_length:
            # 计算步长，例如 500 / 50 = 10
            step = current_len // target_length
            if step > 0:
                # 取每第 step 个点: [Batch, 500, 2] -> [Batch, 50, 2]
                real_trajs = real_trajs[:, ::step, :]

                # 如果降采样后还不准（比如 500->50 准，但 495->? 不准），强制截断
                if real_trajs.size(1) > target_length:
                    real_trajs = real_trajs[:, :target_length, :]
            else:
                # 如果真实数据比生成的还短（罕见），则无法计算
                print(
                    f"[Warning] Real data length ({current_len}) < Target ({target_length})"
                )
                return 9999.0

        # 3. 展平为特征向量 [Batch, 100]
        flattened = real_trajs.reshape(real_trajs.size(0), -1).numpy()
        real_data_list.append(flattened)

        # 统计样本数，够了就停，但如果数据集太小(如92个)，就用全部
        total_collected = sum(len(x) for x in real_data_list)
        if total_collected >= num_samples:
            break

    # 合并数据
    if len(real_data_list) == 0:
        return 9999.0
    real_data = np.concatenate(real_data_list, axis=0)

    # 如果样本数不够 num_samples (比如只有92个)，就用这92个算
    actual_samples = min(len(real_data), num_samples)
    real_data = real_data[:actual_samples]

    mu_real = np.mean(real_data, axis=0)
    sigma_real = np.cov(real_data, rowvar=False)

    # --- 2. 获取生成数据 (Fake Data) ---
    fake_data_list = []
    # 只需要生成和真实数据同样数量的假数据即可，不必强求 1000
    num_batches = (actual_samples // BATCH_SIZE) + 1

    with torch.no_grad():
        for _ in range(num_batches):
            z = torch.randn(BATCH_SIZE, LATENT_DIM, device=device)
            gen_labels = torch.randint(0, NUM_CLASSES, (BATCH_SIZE,), device=device)

            fake_trajs = generator(z, gen_labels)  # 输出 [Batch, 50, 2]

            flattened = (
                fake_trajs.cpu().reshape(fake_trajs.size(0), -1).numpy()
            )  # [Batch, 100]
            fake_data_list.append(flattened)

    fake_data = np.concatenate(fake_data_list, axis=0)[:actual_samples]
    mu_fake = np.mean(fake_data, axis=0)
    sigma_fake = np.cov(fake_data, rowvar=False)

    # --- 3. 计算 FID ---
    try:
        # 再次确认形状
        if mu_real.shape != mu_fake.shape:
            print(
                f"[Error] Still mismatch after fix: Real {mu_real.shape} vs Fake {mu_fake.shape}"
            )
            return 9999.0

        fid_score = calculate_frechet_distance(mu_real, sigma_real, mu_fake, sigma_fake)
    except Exception as e:
        print(f"[Error] FID math failed: {e}")
        fid_score = 9999.0

    generator.train()
    return fid_score
