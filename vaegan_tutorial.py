"""
=============================================================================
  VAE-GAN 教学程序 (CNN + Feature Matching + 高维潜空间)
  ──────────────────────────────────────────────────────
  将 VAE 与 GAN 结合, 使用 CNN 架构 + 判别器特征匹配损失,
  生成比纯 VAE 更锐利、更真实的图像.

  数据集: MNIST 手写数字 (28×28 灰度图)
  潜空间: 32 维 (用 t-SNE / PCA 降到 2D 可视化)

  数值稳定性:
    - Decoder 输出 raw logits, 用 BCEWithLogitsLoss (log-sum-exp) 避免 log(0)
    - logvar 钳位到 [-20, 20], 防止 exp() 溢出

  架构 (全部 CNN):
    编码器 (Encoder):     Conv2d → (μ, log σ²)    (32维)
    解码器/生成器 (Decoder): z → ConvTranspose2d → x̂
    判别器 (Discriminator): Conv2d → [0,1] + 中间特征

  损失函数:
    L = λ_recon·L_recon + λ_kl·L_KL + λ_gan·L_GAN + λ_feat·L_feat

  可视化面板 (2×3, 每个 epoch 更新):
    ① 损失曲线       ② 判别器输出分布   ③ 潜空间分布 (t-SNE/PCA)
    ④ 重构对比       ⑤ 随机采样         ⑥ 潜空间采样网格 (PCA 主方向)

  训练结束后进入交互模式: 在 PCA 主方向平面上点击生成图像
=============================================================================
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import platform
import subprocess
import tempfile
import os
from sklearn.decomposition import PCA

# ─── 中文字体配置 ─────────────────────────────────────────────────────────────
if platform.system() == 'Darwin':
    plt.rcParams['font.sans-serif'] = ['STHeiti', 'Songti SC', 'Arial Unicode MS']
elif platform.system() == 'Windows':
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
else:
    plt.rcParams['font.sans-serif'] = ['WenQuanYi Micro Hei', 'Noto Sans CJK SC', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# ─── 超参数 ──────────────────────────────────────────────────────────────────
LATENT_DIM = 32         # 潜空间维度 (32维, 用 t-SNE/PCA 降维可视化)
BATCH_SIZE = 128        # 批次大小
EPOCHS = 30             # 训练轮数
LR_VAE = 1e-3           # VAE (编码器+解码器) 学习率
LR_D = 2e-4             # 判别器学习率
LAMBDA_RECON = 0.5      # 重构损失权重
LAMBDA_KL = 1.0         # KL 散度权重
LAMBDA_GAN = 1.0        # GAN 对抗损失权重
LAMBDA_FEAT = 5.0       # 特征匹配损失权重
TSNE_EVERY = 5          # 每隔 N 个 epoch 运行一次 t-SNE (耗时操作)

def _get_device():
    """自动选择最佳计算设备: CUDA (NVIDIA) > MPS (Apple Silicon) > CPU"""
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

DEVICE = _get_device()


# =============================================================================
# 1. 模型定义 (全部使用 CNN)
# =============================================================================

class Encoder(nn.Module):
    """
    CNN 编码器: (B,1,28,28) → (μ, log σ²)
    ─────────────────────────────────────
    (B,1,28,28) → Conv(32) → 14×14 → Conv(64) → 7×7
                → Flatten(3136) → FC(256) → μ(32), logσ²(32)
    """
    def __init__(self, latent_dim=LATENT_DIM):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, 4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2),
            nn.Conv2d(32, 64, 4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2),
        )
        self.fc = nn.Sequential(
            nn.Linear(64 * 7 * 7, 256),
            nn.LeakyReLU(0.2),
        )
        self.fc_mu = nn.Linear(256, latent_dim)
        self.fc_logvar = nn.Linear(256, latent_dim)

    def forward(self, x):
        h = self.conv(x)
        h = h.view(h.size(0), -1)
        h = self.fc(h)
        return self.fc_mu(h), self.fc_logvar(h)


class Decoder(nn.Module):
    """
    CNN 解码器/生成器: z(B,32) → (B,1,28,28)
    ──────────────────────────────────────────
    z(32) → FC(256) → FC(64×7×7) → Reshape(64,7,7)
          → ConvT(32) → 14×14 → ConvT(1) → 28×28 → Sigmoid
    """
    def __init__(self, latent_dim=LATENT_DIM):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 64 * 7 * 7),
            nn.LeakyReLU(0.2),
        )
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2),
            nn.ConvTranspose2d(32, 1, 4, stride=2, padding=1),
            # 不加 Sigmoid: 输出 raw logits, 配合 BCEWithLogitsLoss 保证数值稳定
        )

    def forward(self, z):
        h = self.fc(z)
        h = h.view(-1, 64, 7, 7)
        return self.deconv(h)


class Discriminator(nn.Module):
    """
    CNN 判别器: (B,1,28,28) → (logit, features)
    ─────────────────────────────────────────────
    forward() 返回 (logit, feat_256):
      - logit: 真假判别
      - feat_256: 256 维中间特征, 用于 Feature Matching Loss
    """
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.utils.spectral_norm(nn.Conv2d(1, 32, 4, stride=2, padding=1)),
            nn.LeakyReLU(0.2),
            nn.Dropout2d(0.25),
            nn.utils.spectral_norm(nn.Conv2d(32, 64, 4, stride=2, padding=1)),
            nn.LeakyReLU(0.2),
            nn.Dropout2d(0.25),
        )
        self.fc_feat = nn.Sequential(
            nn.utils.spectral_norm(nn.Linear(64 * 7 * 7, 256)),
            nn.LeakyReLU(0.2),
        )
        self.fc_out = nn.Linear(256, 1)

    def forward(self, x):
        h = self.conv(x)
        h = h.view(h.size(0), -1)
        feat = self.fc_feat(h)
        logit = self.fc_out(feat)
        return logit, feat


def reparameterize(mu, logvar):
    """重参数化技巧: z = μ + σ · ε,  ε ~ N(0,I)"""
    logvar = torch.clamp(logvar, min=-20, max=20)  # 防止 exp() 溢出
    std = torch.exp(0.5 * logvar)
    eps = torch.randn_like(std)
    return mu + std * eps


# =============================================================================
# 2. 数据加载
# =============================================================================
def load_data():
    transform = transforms.ToTensor()
    datasets.MNIST.mirrors = [
        'https://ossci-datasets.s3.amazonaws.com/mnist/',
        'https://storage.googleapis.com/cvdf-datasets/mnist/',
    ] + datasets.MNIST.mirrors
    train_set = datasets.MNIST('./data', train=True, download=True, transform=transform)
    test_set = datasets.MNIST('./data', train=False, download=True, transform=transform)
    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_set, batch_size=BATCH_SIZE, shuffle=False)
    return train_loader, test_loader


# =============================================================================
# 2.5 潜空间降维工具
# =============================================================================
def compute_latent_pca(encoder, test_loader, device):
    """
    编码测试集 + PCA 降维.
    ─────────────────────
    返回:
        zs       — (N, LATENT_DIM) 全部编码均值
        labels   — (N,) 数字标签
        pca      — 拟合好的 PCA 对象 (含 components_, mean_ 等)
        z_mean   — (LATENT_DIM,) 潜变量均值向量
        z_pca_2d — (N, 2) PCA 投影到 2D 的坐标
    """
    encoder.eval()
    zs_list, labels_list = [], []
    with torch.no_grad():
        for x, y in test_loader:
            x = x.to(device)
            mu, _ = encoder(x)
            zs_list.append(mu.cpu().numpy())
            labels_list.append(y.numpy())
    zs = np.concatenate(zs_list)
    labels = np.concatenate(labels_list)

    # 过滤 NaN/Inf，防止 PCA 协方差矩阵 (X.T @ X) 溢出
    finite_mask = np.isfinite(zs).all(axis=1)
    if not finite_mask.all():
        n_bad = (~finite_mask).sum()
        print(f"    ⚠ 过滤 {n_bad} 个 NaN/Inf 潜向量 (共 {len(zs)})")
        zs = zs[finite_mask]
        labels = labels[finite_mask]

    zs = zs.astype(np.float64)   # float32 → float64, 防止 PCA X.T@X 溢出
    z_mean = zs.mean(axis=0)

    pca = PCA(n_components=2)
    z_pca_2d = pca.fit_transform(zs)
    return zs, labels, pca, z_mean, z_pca_2d


# t-SNE 缓存 (避免每个 epoch 都重算)
_tsne_cache = {'zs_2d': None, 'labels': None, 'epoch': 0}


# =============================================================================
# 3. 可视化函数 (6 面板, 2×3)
# =============================================================================
def setup_figure():
    """创建 6 面板可视化窗口 (2行 × 3列)"""
    fig = plt.figure(figsize=(18, 10))
    fig.suptitle('VAE-GAN 教学可视化 (CNN + Feature Matching, dim=32) — MNIST',
                 fontsize=14, fontweight='bold')
    gs = gridspec.GridSpec(2, 3, hspace=0.35, wspace=0.35,
                           left=0.05, right=0.95, top=0.92, bottom=0.06)
    axes = {
        'loss':     fig.add_subplot(gs[0, 0]),
        'disc':     fig.add_subplot(gs[0, 1]),
        'latent':   fig.add_subplot(gs[0, 2]),
        'recon':    fig.add_subplot(gs[1, 0]),
        'sample':   fig.add_subplot(gs[1, 1]),
        'grid':     fig.add_subplot(gs[1, 2]),
    }
    plt.ion()
    fig.show()
    return fig, axes


def plot_losses(ax, epochs, hist):
    """面板①: 五条损失曲线"""
    ax.clear()
    ax.plot(epochs, hist['recon'],  'b-o', ms=2, label='重构 (BCE)')
    ax.plot(epochs, hist['kl'],     'r-o', ms=2, label='KL 散度')
    ax.plot(epochs, hist['gan_g'],  'g-o', ms=2, label='GAN-G')
    ax.plot(epochs, hist['gan_d'],  'm-o', ms=2, label='GAN-D')
    ax.plot(epochs, hist['feat'],   'c-o', ms=2, label='特征匹配')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss (per sample)')
    ax.set_title('① 损失曲线')
    ax.legend(fontsize=6, loc='upper right')
    ax.grid(True, alpha=0.3)


def plot_reconstruction(ax, originals, reconstructions, n=8):
    """面板④: 原图 vs 重构图"""
    ax.clear()
    orig = originals[:n].cpu().detach()[:, 0]
    recon = reconstructions[:n].cpu().detach()[:, 0]
    img = np.zeros((2 * 28 + 4, n * 28 + (n - 1) * 2))
    for j in range(n):
        img[0:28, j * 30: j * 30 + 28] = orig[j].numpy()
        img[32:60, j * 30: j * 30 + 28] = recon[j].numpy()
    ax.imshow(img, cmap='gray', vmin=0, vmax=1)
    ax.set_title('④ 重构对比 (上: 原图 / 下: 重构)')
    ax.axis('off')


def plot_discriminator(ax, d_real_scores, d_fake_scores):
    """面板②: 判别器对真/假图像的输出分布"""
    ax.clear()
    d_real = np.array(d_real_scores)
    d_fake = np.array(d_fake_scores)
    ax.hist(d_real, bins=30, alpha=0.6, color='green',
            label=f'D(real) avg={d_real.mean():.3f}', density=True, range=(0, 1))
    ax.hist(d_fake, bins=30, alpha=0.6, color='red',
            label=f'D(fake) avg={d_fake.mean():.3f}', density=True, range=(0, 1))
    ax.axvline(x=0.5, color='gray', linestyle='--', alpha=0.5)
    ax.set_xlabel('D(x) 输出')
    ax.set_ylabel('密度')
    ax.set_title('② 判别器输出分布')
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)


def plot_random_samples(ax, decoder, device, n=8):
    """面板⑤: 从 N(0,I) 随机采样生成"""
    ax.clear()
    decoder.eval()
    with torch.no_grad():
        z = torch.randn(n * 2, LATENT_DIM).to(device)
        samples = torch.sigmoid(decoder(z)).cpu()[:, 0]
    img = np.zeros((2 * 28 + 4, n * 28 + (n - 1) * 2))
    for i in range(2):
        for j in range(n):
            idx = i * n + j
            img[i * 32: i * 32 + 28, j * 30: j * 30 + 28] = samples[idx].numpy()
    ax.imshow(img, cmap='gray', vmin=0, vmax=1)
    ax.set_title('⑤ 随机采样 z ~ N(0,I)')
    ax.axis('off')


def _run_tsne_subprocess(zs, n_sub=5000, perplexity=30, max_iter=500):
    """
    在独立子进程中运行 t-SNE, 避免与 MPS Metal 后端冲突.
    ──────────────────────────────────────────────────────
    MPS 环境下直接调用 sklearn t-SNE 会 segfault (Metal + OpenBLAS 冲突).
    解决方案: 把 numpy 数据写入临时文件, 用 subprocess 启动全新 Python 进程
    执行 t-SNE, 结果写回临时文件后读取. 子进程完全独立, 不继承 MPS 状态.
    """
    idx = np.random.choice(len(zs), min(n_sub, len(zs)), replace=False)
    zs_sub = zs[idx]

    with tempfile.TemporaryDirectory() as tmpdir:
        in_path = os.path.join(tmpdir, 'zs_in.npy')
        out_path = os.path.join(tmpdir, 'zs_out.npy')
        np.save(in_path, zs_sub)

        script = f"""
import numpy as np
from sklearn.manifold import TSNE
zs = np.load("{in_path}")
tsne = TSNE(n_components=2, perplexity={perplexity}, random_state=42, max_iter={max_iter})
zs_2d = tsne.fit_transform(zs)
np.save("{out_path}", zs_2d)
"""
        result = subprocess.run(
            ['python', '-c', script],
            capture_output=True, timeout=60
        )
        if result.returncode != 0 or not os.path.exists(out_path):
            return None, idx  # 失败时返回 None, 调用方回退到 PCA
        return np.load(out_path), idx


def plot_latent_space(ax, epoch, z_pca_2d, labels, zs=None):
    """
    面板③: 潜空间 2D 散点图
    ──────────────────────
    高维时: 每 TSNE_EVERY 个 epoch 用 t-SNE (在独立子进程中运行, 兼容 MPS).
    其余 epoch 复用缓存; 首次 / t-SNE 失败时用 PCA 兜底.
    """
    ax.clear()

    if LATENT_DIM <= 2:
        zs_2d = z_pca_2d
        xlabel, ylabel = '$z_1$', '$z_2$'
        method = ''
    elif epoch % TSNE_EVERY == 0 and zs is not None:
        # t-SNE: 在子进程中运行 (兼容 MPS)
        print(f"    ⏳ 正在计算 t-SNE (子进程, ~5000 点) ...")
        zs_2d_result, idx = _run_tsne_subprocess(zs)
        if zs_2d_result is not None:
            zs_2d = zs_2d_result
            labels = labels[idx]
            _tsne_cache['zs_2d'] = zs_2d
            _tsne_cache['labels'] = labels
            _tsne_cache['epoch'] = epoch
            xlabel, ylabel = 't-SNE 1', 't-SNE 2'
            method = ' (t-SNE)'
            print(f"    ✓ t-SNE 完成")
        else:
            # t-SNE 子进程失败, 回退到 PCA
            print(f"    ⚠ t-SNE 失败, 使用 PCA")
            zs_2d = z_pca_2d
            xlabel, ylabel = 'PC1', 'PC2'
            method = ' (PCA)'
    elif _tsne_cache['zs_2d'] is not None:
        zs_2d = _tsne_cache['zs_2d']
        labels = _tsne_cache['labels']
        xlabel, ylabel = 't-SNE 1', 't-SNE 2'
        method = f' (t-SNE@ep{_tsne_cache["epoch"]})'
    else:
        # 首次且非 t-SNE epoch: 用 PCA
        zs_2d = z_pca_2d
        xlabel, ylabel = 'PC1', 'PC2'
        method = ' (PCA)'

    scatter = ax.scatter(zs_2d[:, 0], zs_2d[:, 1], c=labels, cmap='tab10',
                         s=2, alpha=0.5, vmin=0, vmax=9)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(f'③ 潜空间分布{method}')
    if not hasattr(ax, '_colorbar_added'):
        cbar = plt.colorbar(scatter, ax=ax, ticks=range(10))
        cbar.set_label('数字类别')
        ax._colorbar_added = True


def plot_latent_grid(ax, decoder, device, pca, z_mean, n=15, z_range=3):
    """
    面板⑥: 潜空间采样网格
    ──────────────────────
    沿 PCA 前 2 个主成分方向扫描:
      z = z_mean + α · pc1 + β · pc2,  α,β ∈ [-z_range, z_range]

    PCA 方向 = 潜空间中数据变化最大的方向,
    扫描它们展示最有意义的形态变化.
    """
    ax.clear()
    decoder.eval()

    pc1 = pca.components_[0]  # (LATENT_DIM,)
    pc2 = pca.components_[1]  # (LATENT_DIM,)
    alphas = np.linspace(-z_range, z_range, n)
    betas = np.linspace(-z_range, z_range, n)

    canvas = np.zeros((n * 28, n * 28))
    with torch.no_grad():
        for i, beta in enumerate(reversed(betas)):
            for j, alpha in enumerate(alphas):
                z_np = z_mean + alpha * pc1 + beta * pc2
                z = torch.tensor(z_np[np.newaxis, :],
                                 dtype=torch.float32).to(device)
                x_gen = torch.sigmoid(decoder(z)).cpu()[0, 0].numpy()
                canvas[i * 28: (i + 1) * 28, j * 28: (j + 1) * 28] = x_gen

    ax.imshow(canvas, cmap='gray', vmin=0, vmax=1,
              extent=[-z_range, z_range, -z_range, z_range])
    ax.set_xlabel('PC1')
    ax.set_ylabel('PC2')
    ax.set_title('⑥ 潜空间网格 (PCA 主方向)')
    ax.grid(True, alpha=0.15)


# =============================================================================
# 4. 交互模式 (PCA 主方向平面)
# =============================================================================
def interactive_mode(encoder, decoder, test_loader, device):
    """
    训练结束后点击潜空间生成图像.
    高维时: 在 PCA 前 2 主成分构成的平面上点击,
    点击坐标 (α, β) 映射回完整 32 维 z:
      z = z_mean + α · pc1 + β · pc2
    """
    print("\n" + "=" * 60)
    print("  进入交互模式: 在 PCA 主方向平面上点击以生成图像")
    print("  关闭窗口退出")
    print("=" * 60)

    # 计算 PCA
    _, _, pca, z_mean, _ = compute_latent_pca(encoder, test_loader, device)
    pc1 = pca.components_[0]
    pc2 = pca.components_[1]

    fig, (ax_latent, ax_gen) = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle('交互模式: 点击 PCA 平面生成图像', fontsize=14, fontweight='bold')

    decoder.eval()
    n, z_range = 20, 3
    alphas = np.linspace(-z_range, z_range, n)
    betas = np.linspace(-z_range, z_range, n)
    canvas = np.zeros((n * 28, n * 28))
    with torch.no_grad():
        for i, beta in enumerate(reversed(betas)):
            for j, alpha in enumerate(alphas):
                z_np = z_mean + alpha * pc1 + beta * pc2
                z = torch.tensor(z_np[np.newaxis, :],
                                 dtype=torch.float32).to(device)
                x_gen = torch.sigmoid(decoder(z)).cpu()[0, 0].numpy()
                canvas[i * 28:(i + 1) * 28, j * 28:(j + 1) * 28] = x_gen

    ax_latent.imshow(canvas, cmap='gray', vmin=0, vmax=1,
                     extent=[-z_range, z_range, -z_range, z_range])
    ax_latent.set_title('点击此处 (PCA 主方向)')
    ax_latent.set_xlabel('PC1')
    ax_latent.set_ylabel('PC2')

    ax_gen.set_title('生成结果')
    ax_gen.axis('off')
    gen_img = ax_gen.imshow(np.zeros((28, 28)), cmap='gray', vmin=0, vmax=1)
    marker, = ax_latent.plot([], [], 'r+', markersize=20, markeredgewidth=3)

    def on_click(event):
        if event.inaxes != ax_latent:
            return
        a, b = event.xdata, event.ydata
        marker.set_data([a], [b])
        with torch.no_grad():
            z_np = z_mean + a * pc1 + b * pc2
            z = torch.tensor(z_np[np.newaxis, :],
                             dtype=torch.float32).to(device)
            generated = torch.sigmoid(decoder(z)).cpu()[0, 0].numpy()
        gen_img.set_data(generated)
        ax_gen.set_title(f'生成结果  PC1={a:.2f}, PC2={b:.2f}')
        fig.canvas.draw_idle()

    fig.canvas.mpl_connect('button_press_event', on_click)
    plt.ioff()
    plt.show()


# =============================================================================
# 5. 训练主循环
# =============================================================================
def train():
    print(f"设备: {DEVICE}")
    print(f"潜空间维度: {LATENT_DIM}")
    print(f"训练轮数: {EPOCHS}")
    print(f"损失权重: λ_recon={LAMBDA_RECON}, λ_kl={LAMBDA_KL}, "
          f"λ_gan={LAMBDA_GAN}, λ_feat={LAMBDA_FEAT}")
    print()

    # ── 加载数据 ──
    train_loader, test_loader = load_data()
    print(f"训练集: {len(train_loader.dataset)} 张图像")
    print(f"测试集: {len(test_loader.dataset)} 张图像")

    # ── 创建模型 ──
    encoder = Encoder().to(DEVICE)
    decoder = Decoder().to(DEVICE)
    discriminator = Discriminator().to(DEVICE)

    n_enc = sum(p.numel() for p in encoder.parameters())
    n_dec = sum(p.numel() for p in decoder.parameters())
    n_disc = sum(p.numel() for p in discriminator.parameters())
    print(f"\n编码器参数: {n_enc:,}  解码器参数: {n_dec:,}  判别器参数: {n_disc:,}")
    print(f"总参数量: {n_enc + n_dec + n_disc:,}")

    # ── 优化器 ──
    opt_vae = torch.optim.Adam(
        list(encoder.parameters()) + list(decoder.parameters()),
        lr=LR_VAE, betas=(0.5, 0.999)
    )
    opt_d = torch.optim.Adam(
        discriminator.parameters(),
        lr=LR_D, betas=(0.5, 0.999)
    )

    bce_logits = nn.BCEWithLogitsLoss(reduction='mean')

    # ── 初始化可视化 ──
    fig, axes = setup_figure()

    hist = {'recon': [], 'kl': [], 'gan_g': [], 'gan_d': [], 'feat': []}
    epoch_list = []

    fixed_batch = next(iter(test_loader))
    fixed_x = fixed_batch[0][:16].to(DEVICE)

    # ── 训练循环 ──
    for epoch in range(1, EPOCHS + 1):
        encoder.train()
        decoder.train()
        discriminator.train()

        sum_recon, sum_kl, sum_gan_g, sum_gan_d, sum_feat = 0, 0, 0, 0, 0
        d_real_scores_epoch, d_fake_scores_epoch = [], []
        n_samples = 0

        for batch_x, _ in train_loader:
            batch_x = batch_x.to(DEVICE)
            bs = batch_x.size(0)
            real_label = torch.ones(bs, 1, device=DEVICE)
            fake_label = torch.zeros(bs, 1, device=DEVICE)

            # ── 步骤 1: 训练判别器 ──
            mu, logvar = encoder(batch_x)
            z = reparameterize(mu, logvar)
            x_recon = torch.sigmoid(decoder(z))          # 判别器需要 [0,1] 图像
            z_prior = torch.randn(bs, LATENT_DIM, device=DEVICE)
            x_sampled = torch.sigmoid(decoder(z_prior))  # 判别器需要 [0,1] 图像

            d_real_logit, _ = discriminator(batch_x)
            d_fake_recon_logit, _ = discriminator(x_recon.detach())
            d_fake_sample_logit, _ = discriminator(x_sampled.detach())

            loss_d = (bce_logits(d_real_logit, real_label) +
                      0.5 * (bce_logits(d_fake_recon_logit, fake_label) +
                             bce_logits(d_fake_sample_logit, fake_label)))

            opt_d.zero_grad()
            loss_d.backward()
            torch.nn.utils.clip_grad_norm_(discriminator.parameters(), max_norm=5.0)
            opt_d.step()

            with torch.no_grad():
                d_real_scores_epoch.extend(
                    torch.sigmoid(d_real_logit).cpu().numpy().flatten().tolist())
                d_fake_scores_epoch.extend(
                    torch.sigmoid(d_fake_recon_logit).cpu().numpy().flatten().tolist())

            # ── 步骤 2: 训练 VAE ──
            mu, logvar = encoder(batch_x)
            z = reparameterize(mu, logvar)
            x_recon_logits = decoder(z)                       # raw logits (用于 BCE loss)
            x_recon = torch.sigmoid(x_recon_logits)           # [0,1] 图像 (用于判别器)
            z_prior = torch.randn(bs, LATENT_DIM, device=DEVICE)
            x_sampled = torch.sigmoid(decoder(z_prior))       # 判别器需要 [0,1]

            loss_recon = F.binary_cross_entropy_with_logits(x_recon_logits, batch_x, reduction='sum') / bs
            loss_kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / bs

            d_fake_recon_logit, feat_recon = discriminator(x_recon)
            d_fake_sample_logit, _ = discriminator(x_sampled)
            loss_gan_g = 0.5 * (bce_logits(d_fake_recon_logit, real_label) +
                                bce_logits(d_fake_sample_logit, real_label))

            _, feat_real = discriminator(batch_x)
            loss_feat = F.mse_loss(feat_recon, feat_real.detach())

            loss_vae = (LAMBDA_RECON * loss_recon +
                        LAMBDA_KL * loss_kl +
                        LAMBDA_GAN * loss_gan_g +
                        LAMBDA_FEAT * loss_feat)

            opt_vae.zero_grad()
            loss_vae.backward()
            torch.nn.utils.clip_grad_norm_(
                list(encoder.parameters()) + list(decoder.parameters()), max_norm=5.0)
            opt_vae.step()

            sum_recon += loss_recon.item() * bs
            sum_kl += loss_kl.item() * bs
            sum_gan_g += loss_gan_g.item() * bs
            sum_gan_d += loss_d.item() * bs
            sum_feat += loss_feat.item() * bs
            n_samples += bs

        # ── 记录损失 ──
        avg = {k: v / n_samples for k, v in zip(
            ['recon', 'kl', 'gan_g', 'gan_d', 'feat'],
            [sum_recon, sum_kl, sum_gan_g, sum_gan_d, sum_feat]
        )}
        epoch_list.append(epoch)
        for k in hist:
            hist[k].append(avg[k])

        d_real_avg = np.mean(d_real_scores_epoch)
        d_fake_avg = np.mean(d_fake_scores_epoch)

        print(f"Epoch {epoch:3d}/{EPOCHS}  |  "
              f"Recon: {avg['recon']:.2f}  KL: {avg['kl']:.2f}  "
              f"GAN-G: {avg['gan_g']:.3f}  GAN-D: {avg['gan_d']:.3f}  "
              f"Feat: {avg['feat']:.4f}  |  "
              f"D(real)={d_real_avg:.3f}  D(fake)={d_fake_avg:.3f}")

        # ── 更新可视化 ──
        encoder.eval()
        decoder.eval()
        discriminator.eval()

        with torch.no_grad():
            mu_fixed, logvar_fixed = encoder(fixed_x)
            z_fixed = reparameterize(mu_fixed, logvar_fixed)
            fixed_recon = torch.sigmoid(decoder(z_fixed))

        # PCA (每 epoch, 毫秒级)
        zs_all, labels_all, pca, z_mean, z_pca_2d = compute_latent_pca(
            encoder, test_loader, DEVICE
        )

        plot_losses(axes['loss'], epoch_list, hist)
        plot_reconstruction(axes['recon'], fixed_x, fixed_recon)
        plot_discriminator(axes['disc'], d_real_scores_epoch, d_fake_scores_epoch)
        plot_random_samples(axes['sample'], decoder, DEVICE)
        plot_latent_space(axes['latent'], epoch, z_pca_2d, labels_all, zs=zs_all)
        plot_latent_grid(axes['grid'], decoder, DEVICE, pca, z_mean)

        fig.canvas.draw()
        fig.canvas.flush_events()
        plt.pause(0.01)

    print("\n训练完成!")
    plt.ioff()

    interactive_mode(encoder, decoder, test_loader, DEVICE)


if __name__ == '__main__':
    train()
