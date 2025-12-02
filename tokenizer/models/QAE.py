import torch.nn as nn
import torch.nn.functional as F
from .layers import MLP, ResidualQuantizationLayer


# QAE是一个基于量化自编码器（Quantized AutoEncoder）的神经网络模型，主要用于对输入数据进行编码、量化和解码。它在系统中的作用是将高
# 维输入数据压缩到一个离散的潜在空间（通过量化），并通过解码器还原输入数据，同时提供量化损失和聚类信息。
class QAE(nn.Module):
    def __init__(self, input_size, hidden_sizes, latent_size, num_levels, codebook_size, dropout):
        super(QAE, self).__init__()
        self.encoder = MLP(input_size, hidden_sizes, latent_size, dropout=dropout)
        self.quantization_layer = ResidualQuantizationLayer(num_levels, codebook_size, latent_size)
        hidden_sizes.reverse()
        self.decoder = MLP(latent_size, hidden_sizes, input_size, dropout=dropout)

        # input_size：输入数据的维度。
        # hidden_sizes：编码器和解码器的隐藏层维度列表。
        # latent_size：潜在空间的维度。
        # num_levels：量化层的级别数（多级残差量化）。
        # codebook_size：每一级别的代码簿大小（codebook size）。
        # dropout：MLP 中的 dropout 概率。

    def forward(self, x):
        # 1. 编码器（Encoder）： 使用多层感知机（MLP）将输入数据映射到潜在空间
        encoded = self.encoder(x)
        # 2. 量化层（Quantization Layer）： 使用残差量化层对编码后的表示进行量化，将连续的潜在表示映射到离散的代码本 
                                        #  量化的目的是将连续的潜在表示映射到离
        _, quantized_x, num_small_clusters, quant_loss = self.quantization_layer(encoded)
        # 3. 解码器（Decoder）： 使用 MLP 将量化后的表示还原到原始输入空间。
        decoded = self.decoder(quantized_x)
        # decoded：解码后的数据。
        # quant_loss：量化损失。
        # num_small_clusters：小簇的数量。
        return decoded, quant_loss, num_small_clusters
    
    # 3.编码功能
    # 功能：对输入数据进行编码并量化，同时返回残差（原始编码与量化结果的差值）。
    # 用途：分析量化误差，或用于后续的残差处理。
    def encode(self, x):
        encoded =  self.encoder(x)
        output, _, _, _ = self.quantization_layer(encoded)
        return output.detach().cpu().numpy()
    
    # 4. 编码（带残差）
    # 功能：对输入数据进行编码并量化，同时返回残差（原始编码与量化结果的差值）。
    # 用途：分析量化误差，或用于后续的残差处理。
    def encode_with_residual(self, x):
        encoded = self.encoder(x)
        output, quantized_x, _, _ = self.quantization_layer(encoded)
        return output.detach().cpu().numpy(), (encoded - quantized_x).detach().cpu().numpy()

    # 5. 生成代码簿
    # 功能：根据编码后的数据生成代码簿，用于量化过程。
    # 用途：初始化或更新量化层的代码簿。
    def generate_codebook(self, x, device):
        encoded = self.encoder(x)
        self.quantization_layer.generate_codebook(encoded, device)



    # QAE 在系统中的作用
    # 1. 数据压缩与离散化
    # QAE 的核心功能是将高维输入数据压缩到一个离散的潜在空间。
    # 通过残差量化（Residual Quantization），模型能够高效地表示数据，同时减少信息损失。
    # 2. 特征提取
    # 编码器提取输入数据的潜在特征，量化层将这些特征映射到离散的代码簇。
    # 这些离散特征可以用于推荐、聚类等任务。
    # 3. 重构与量化损失
    # 解码器尝试从量化后的表示中还原输入数据。
    # 量化损失（quant_loss）用于衡量量化过程中的信息损失，并指导模型优化。
    # 4. 代码簿生成
    # 代码簿（codebook）是量化层的重要组成部分，用于存储离散的代码簇。
    # generate_codebook 方法根据输入数据生成或更新代码簿。