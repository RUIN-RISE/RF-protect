import scipy.io
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import os


class RealHumanTrajectoryDataset(Dataset):
    def __init__(self, gt_root_dir):
        self.xy_dir = os.path.join(gt_root_dir, "xy_raw")
        self.file_list = [f for f in os.listdir(self.xy_dir) if f.endswith(".mat")]
        self.data = []
        # 注意：先存 range，最后统一算 label
        self.raw_ranges = []

        print(f"Loading Ground Truth data from {self.xy_dir}...")

        # --- 第一步：加载数据并计算 Range ---
        temp_data_list = []

        for fname in self.file_list:
            file_path = os.path.join(self.xy_dir, fname)
            try:
                mat = scipy.io.loadmat(file_path)
                traj = None
                for key in mat:
                    if not key.startswith("__"):
                        traj = mat[key]
                        break

                if traj is None:
                    continue
                if traj.shape[0] == 2:
                    traj = traj.T

                # 采样/填充到 50 个点
                target_len = 50
                if len(traj) > target_len:
                    indices = np.linspace(0, len(traj) - 1, target_len).astype(int)
                    traj = traj[indices]
                elif len(traj) < target_len:
                    pad_len = target_len - len(traj)
                    traj = np.vstack((traj, np.tile(traj[-1], (pad_len, 1))))

                # 计算该轨迹的范围
                curr_range = np.ptp(traj, axis=0).max()

                temp_data_list.append(traj)
                self.raw_ranges.append(curr_range)

            except Exception as e:
                print(f"Skip {fname}: {e}")

        # --- 第二步：基于分位数动态生成标签 ---
        # 我们希望每个 Class 的数据量大致相等
        # 计算 20%, 40%, 60%, 80% 的分位点
        self.raw_ranges = np.array(self.raw_ranges)
        quantiles = np.percentile(self.raw_ranges, [20, 40, 60, 80])

        print(f"Dynamic Label Boundaries: {quantiles}")
        print(
            f"Min Range: {self.raw_ranges.min():.2f}, Max Range: {self.raw_ranges.max():.2f}"
        )

        self.data = temp_data_list
        self.labels = []

        for r in self.raw_ranges:
            # np.searchsorted 会返回 r 在 quantiles 中的插入位置，正好对应 0,1,2,3,4
            lbl = np.searchsorted(quantiles, r)
            self.labels.append(lbl)

        # --- 第三步：计算全局最值用于归一化 ---
        all_data_np = np.array(self.data)
        self.global_max = all_data_np.max()
        self.global_min = all_data_np.min()

        # 打印一下每个类别的数量，确保平衡
        unique, counts = np.unique(self.labels, return_counts=True)
        print(f"Class distribution: {dict(zip(unique, counts))}")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        traj = self.data[idx]
        label = self.labels[idx]

        # 归一化到 [-1, 1]
        denom = self.global_max - self.global_min
        if denom == 0:
            traj_normalized = traj * 0
        else:
            traj_0_1 = (traj - self.global_min) / denom
            traj_normalized = traj_0_1 * 2 - 1

        traj_tensor = torch.from_numpy(traj_normalized).float()
        label_tensor = torch.tensor(label).long()

        return traj_tensor, label_tensor


# dataset = RealHumanTrajectoryDataset(gt_root_dir="Radar_data/trajs_gt")
# dataloader = DataLoader(dataset, batch_size=64, shuffle=True)

# for real_trajs, real_labels in dataloader:
#     print("Batch shape:", real_trajs.shape)  # 应该是 [64, 50, 2]
#     print("Labels shape:", real_labels.shape)
#     print(real_trajs)
#     break
