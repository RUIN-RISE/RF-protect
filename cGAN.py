import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

# 配置参数 (参考论文)
LATENT_DIM = 100  # 噪声向量 z 的维度
TRACE_LENGTH = 50  # 每个轨迹的点数
COORD_DIM = 2  # (x, y) 坐标
NUM_CLASSES = 5  # 轨迹类型 (Range labels, e.g., walking range)
HIDDEN_SIZE = 512  # LSTM 隐藏层大小


class Generator(nn.Module):
    def __init__(self):
        super(Generator, self).__init__()

        # Label Embedding: 将类别标签映射为向量
        self.label_emb = nn.Embedding(NUM_CLASSES, NUM_CLASSES)

        # Initial FC layer
        # 输入: Noise + Label
        self.fc1 = nn.Sequential(
            nn.Linear(LATENT_DIM + NUM_CLASSES, HIDDEN_SIZE), nn.ReLU()
        )

        # LSTM layer
        # 论文使用两层 LSTM
        self.lstm = nn.LSTM(
            input_size=HIDDEN_SIZE,
            hidden_size=HIDDEN_SIZE,
            num_layers=2,
            batch_first=True,
            dropout=0.5,
        )

        # Output FC layer to map back to coordinates
        self.fc_out = nn.Sequential(
            nn.Linear(HIDDEN_SIZE, COORD_DIM), nn.Tanh()  # 强制输出在 [-1, 1]
        )

    def forward(self, noise, labels):
        # noise: (batch_size, latent_dim)
        # labels: (batch_size,)

        # Concatenate label embedding and noise
        c = self.label_emb(labels)
        x = torch.cat((noise, c), -1)

        x = self.fc1(x)

        # Prepare input for LSTM: Replicate specific features or expand dims
        # 为了生成序列，我们将FC的输出复制 TRACE_LENGTH 次作为LSTM的输入序列
        x = x.unsqueeze(1).repeat(1, TRACE_LENGTH, 1)  # (Batch, Seq_Len, Hidden)

        lstm_out, _ = self.lstm(x)

        # Map to (x, y) coordinates
        out = self.fc_out(lstm_out)  # (Batch, Seq_Len, 2)
        return out


class Discriminator(nn.Module):
    def __init__(self):
        super(Discriminator, self).__init__()

        self.label_emb = nn.Embedding(NUM_CLASSES, NUM_CLASSES)

        # Embedding layer for input trajectory
        # 论文图6显示先过一个Embedding/FC层
        self.input_fc = nn.Sequential(
            nn.Linear(COORD_DIM, HIDDEN_SIZE),  # 这里的Embedding其实是升维
            nn.LeakyReLU(0.2),
        )

        # Bidirectional LSTM
        self.lstm = nn.LSTM(
            input_size=HIDDEN_SIZE,
            hidden_size=HIDDEN_SIZE,
            num_layers=1,
            batch_first=True,
            bidirectional=True,  # Bi-LSTM
        )

        # Final Classification layers
        # Bi-LSTM 输出维度是 hidden_size * 2
        # 输入还需要拼接 Label
        self.fc_final = nn.Sequential(
            nn.Linear(HIDDEN_SIZE * 2 + NUM_CLASSES, 512),
            nn.LeakyReLU(0.2),
            nn.Linear(512, 1),
            nn.Sigmoid(),
        )

    def forward(self, trajectories, labels):
        # trajectories: (Batch, Seq_Len, 2)

        # Process Trajectory
        x = self.input_fc(trajectories)
        lstm_out, _ = self.lstm(x)
        # 取最后一个时间步的输出作为特征 (或者做Global Pooling，这里取最后一步)
        # Bi-LSTM: 前向的最后一步 + 后向的第一步 (PyTorch concat output)
        final_feature = lstm_out[:, -1, :]

        # Process Label
        c = self.label_emb(labels)

        # Concatenate Trajectory Feature + Label
        combined = torch.cat((final_feature, c), -1)

        validity = self.fc_final(combined)
        return validity
