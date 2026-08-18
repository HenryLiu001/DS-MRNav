"""Train the lightweight static-risk encoder used by DS-MRNav."""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import yaml
from PIL import Image
import math
import sys
import os
from scipy.ndimage import rotate


class env_base:
    def __init__(self, world_name, **kwargs):
        with open(world_name) as f:
            self.world_config = yaml.safe_load(f)

        world_args = self.world_config['world']
        self.xy_reso = world_args.get('xy_resolution', 0.05)
        self.offset_x = world_args.get('offset_x', 0)
        self.offset_y = world_args.get('offset_y', 0)

        self.world_w_m = world_args.get('world_width', 10)
        self.world_h_m = world_args.get('world_height', 10)
        px = int(self.world_w_m / self.xy_reso)
        py = int(self.world_h_m / self.xy_reso)
        self.world_w_px = px
        self.world_h_px = py

        map_path = os.path.join(os.path.dirname(world_name),
                                world_args['world_map'])
        img = Image.open(map_path).convert('L')
        img = img.resize((px, py), Image.NEAREST)

        map_matrix = np.array(img)
        map_matrix = 255 - map_matrix
        map_matrix[map_matrix > 255/2] = 255
        map_matrix[map_matrix < 255/2] = 0
        self.Ob_map_matrix = np.flipud(map_matrix)
        self.Ob_map_matrix[self.Ob_map_matrix == 255] = 1
        self.Ob_map_matrix[self.Ob_map_matrix == 0] = 0
        self.map_matrix = np.fliplr(map_matrix.T)

    def extract_front_obstacle_region(self, robot_pos, robot_orientation,
                                       region_size=60, visualize=False):
        if self.Ob_map_matrix is None:
            return np.zeros((region_size, region_size))

        robot_x, robot_y = robot_pos
        map_x = robot_x / self.xy_reso
        map_y = robot_y / self.xy_reso

        O_robot_orientation = robot_orientation

        # Convert simulator heading to image coordinates.
        if 0 <= robot_orientation <= math.pi / 2:
            robot_orientation = math.pi / 2 - robot_orientation
        elif math.pi / 2 < robot_orientation <= math.pi:
            robot_orientation = -(robot_orientation - math.pi / 2)
        elif -math.pi / 2 <= robot_orientation < 0:
            robot_orientation = -robot_orientation + math.pi / 2
        elif -math.pi <= robot_orientation < -math.pi / 2:
            robot_orientation = -(3 * math.pi / 2 + robot_orientation)
        else:
            # Wrap headings outside [-pi, pi] before conversion.
            robot_orientation = (robot_orientation + math.pi) % (2 * math.pi) - math.pi
            if 0 <= robot_orientation <= math.pi / 2:
                robot_orientation = math.pi / 2 - robot_orientation
            elif math.pi / 2 < robot_orientation <= math.pi:
                robot_orientation = -(robot_orientation - math.pi / 2)
            elif -math.pi / 2 <= robot_orientation < 0:
                robot_orientation = -robot_orientation + math.pi / 2
            elif -math.pi <= robot_orientation < -math.pi / 2:
                robot_orientation = -(3 * math.pi / 2 + robot_orientation)

        map_height, map_width = self.Ob_map_matrix.shape
        map_center_x = map_width / 2
        map_center_y = map_height / 2

        rel_x = map_x - map_center_x
        rel_y = map_y - map_center_y

        cos_theta = math.cos(robot_orientation)
        sin_theta = math.sin(robot_orientation)
        rotated_rel_x = rel_x * cos_theta - rel_y * sin_theta
        rotated_rel_y = rel_x * sin_theta + rel_y * cos_theta
        rotated_map_x = rotated_rel_x + map_center_x
        rotated_map_y = rotated_rel_y + map_center_y

        rotated_map = rotate(self.Ob_map_matrix,
                             angle=-math.degrees(robot_orientation),
                             reshape=False, order=0, mode='constant', cval=0)

        half_size = region_size // 2
        min_x = int(rotated_map_x) - half_size
        max_x = int(rotated_map_x) + half_size
        min_y = int(rotated_map_y)
        max_y = int(rotated_map_y) + region_size

        pad_x_before = max(0, -min_x)
        pad_y_before = max(0, -min_y)
        pad_x_after = max(0, max_x - rotated_map.shape[1])
        pad_y_after = max(0, max_y - rotated_map.shape[0])

        min_x_clipped = max(min_x, 0)
        min_y_clipped = max(min_y, 0)
        max_x_clipped = min(max_x, rotated_map.shape[1])
        max_y_clipped = min(max_y, rotated_map.shape[0])

        front_map = rotated_map[min_y_clipped:max_y_clipped,
                                min_x_clipped:max_x_clipped]
        if pad_x_before or pad_y_before or pad_x_after or pad_y_after:
            front_map = np.pad(front_map,
                               ((pad_y_before, pad_y_after),
                                (pad_x_before, pad_x_after)),
                               'constant', constant_values=0)
        front_map = front_map[:region_size, :region_size]
        return front_map


class FeatureNorm(nn.Module):
    """Normalize feature vectors to reduce overfitting."""
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return F.normalize(x, p=2, dim=1)


class ResidualBlock(nn.Module):
    """Residual block with GroupNorm and SiLU."""
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        gn_groups1 = max(2, in_channels // 2) if in_channels >= 2 else 1
        gn_groups2 = max(2, out_channels // 2) if out_channels >= 2 else 1

        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3,
                               stride=stride, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(gn_groups1, out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3,
                               stride=1, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(gn_groups2, out_channels)

        self.downsample = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1,
                      stride=stride, bias=False),
            nn.GroupNorm(gn_groups2, out_channels)
        ) if stride != 1 or in_channels != out_channels else None

    def forward(self, x):
        identity = x
        out = F.silu(self.gn1(self.conv1(x)))
        out = self.gn2(self.conv2(out))

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = F.silu(out)
        return out


class LightRiskEncoder(nn.Module):
    """Lightweight risk-sector encoder used by the navigation policy."""
    def __init__(self, input_channels=1, output_dim=32):
        super().__init__()

        self.stem = nn.Sequential(
            nn.Conv2d(input_channels, 8, kernel_size=5, stride=2,
                      padding=2, bias=False),
            nn.GroupNorm(4, 8),     # 8 channels → 4 groups
            nn.SiLU(),
        )  # 60×60 → 30×30

        self.res1 = ResidualBlock(8, 16, stride=2)    # 30×30 → 15×15
        self.res2 = ResidualBlock(16, 32, stride=2)   # 15×15 → 8×8

        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d((4, 4)),             # 32×8×8 → 32×4×4
            nn.Flatten(),                              # 512
            FeatureNorm(),
            nn.Linear(32 * 4 * 4, 64),
            nn.SiLU(),
            nn.Linear(64, output_dim),
            nn.Sigmoid(),
        )

    def forward(self, x):
        # Accept [H, W], [B, H, W], or [B, 1, H, W].
        if x.dim() == 2:
            x = x.unsqueeze(0).unsqueeze(0)       # [H,W] → [1,1,H,W]
        elif x.dim() == 3:
            x = x.unsqueeze(1)                    # [B,H,W] → [B,1,H,W]

        x = self.stem(x)
        x = self.res1(x)
        x = self.res2(x)
        x = self.head(x)
        return x

    def count_parameters(self):
        """Return the number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class ObstacleDataset(Dataset):
    def __init__(self, world_files, num_samples=80000, target_zero_ratio=0.06):
        """
        world_files: 世界 yaml 路径列表，每个对应一张地图。
        target_zero_ratio: 目标全零 front_map 占比 (default: 0.06)。
        预采样有效位置缓存以加速数据生成。
        """
        self.envs = [env_base(wf) for wf in world_files]
        self.num_envs = len(self.envs)
        self.num_samples = num_samples
        self.target_zero_ratio = target_zero_ratio
        self.zero_map_count = 0
        self.data = self._generate_data()

    def _pre_sample_positions(self, env):
        """返回一张地图的所有有效世界坐标位置"""
        valid_mask = env.Ob_map_matrix == 0
        valid_ys, valid_xs = np.where(valid_mask)
        positions = [(float(x) * env.xy_reso, float(y) * env.xy_reso)
                     for x, y in zip(valid_xs, valid_ys)]
        positions = [(x, y) for x, y in positions
                     if int(y / env.xy_reso) >= 1]
        return positions

    def _generate_data(self):
        non_zero_data = []
        zero_data = []
        rng = np.random.RandomState()

        print("正在预采样有效位置...")
        pos_pools = [self._pre_sample_positions(env) for env in self.envs]
        for i, pool in enumerate(pos_pools):
            print(f"  地图 {i+1}: {len(pool)} 个有效位置")

        print(f"正在生成 {self.num_samples} 个样本...")
        for _ in range(self.num_samples):
            env_idx = rng.randint(0, self.num_envs)
            env = self.envs[env_idx]
            pool = pos_pools[env_idx]

            x, y = pool[rng.randint(0, len(pool))]

            orientation = rng.uniform(-math.pi, math.pi)
            front_map = env.extract_front_obstacle_region(
                (x, y), orientation)
            label = self._generate_label(front_map)

            is_zero = np.all(front_map == 0)
            if is_zero:
                zero_data.append((front_map, label))
            else:
                non_zero_data.append((front_map, label))

        target_zero_count = int(len(non_zero_data) * self.target_zero_ratio /
                                (1 - self.target_zero_ratio))
        if len(zero_data) > target_zero_count:
            indices = rng.choice(len(zero_data), target_zero_count, replace=False)
            zero_data = [zero_data[i] for i in indices]

        self.zero_map_count = len(zero_data)
        data = non_zero_data + zero_data
        rng.shuffle(data)

        print(f"\n数据集统计: 共{len(data)}样本，使用{self.num_envs}张地图，"
              f"其中全零局部地图{self.zero_map_count}个"
              f"（占比{self.zero_map_count/max(len(data),1):.2%}）")
        return data

    def _is_valid_position(self, env, x, y):
        map_x = int((x - env.offset_x) / env.xy_reso)
        map_y = int((y - env.offset_y) / env.xy_reso)
        return env.Ob_map_matrix[map_y, map_x] == 0

    def _generate_label(self, front_map):
        """生成 32 维危险度向量 (0=危险/近, 1=安全/远)"""
        h, w = front_map.shape
        center_x = w // 2
        center_y = 0
        max_dist = math.sqrt((w/2)**2 + h**2)

        danger = np.ones(32)
        obstacle_points = np.argwhere(front_map > 0)

        for y, x in obstacle_points:
            dx = x - center_x
            dy = y - center_y
            angle = math.atan2(dy, dx)
            if angle > math.pi or angle < 0:
                continue
            dir_idx = int(angle * 32 / math.pi)
            dir_idx = np.clip(dir_idx, 0, 31)
            dist = math.sqrt(dx**2 + dy**2)
            norm_dist = dist / max_dist
            if norm_dist < danger[dir_idx]:
                danger[dir_idx] = norm_dist

        return danger.astype(np.float32)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        front_map, label = self.data[idx]
        return torch.FloatTensor(front_map).unsqueeze(0), torch.tensor(label)


class Trainer:
    def __init__(self, world_files, save_name='best_model_light.pth',
                 load_fname=None, epochs=2000, num_samples=80000,
                 target_zero_ratio=0.06):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.save_name = save_name
        self.epochs = epochs

        self.model = LightRiskEncoder(input_channels=1, output_dim=32).to(self.device)
        print(f"模型参数量: {self.model.count_parameters():,}")

        if load_fname is not None and os.path.exists(load_fname):
            loaded_weights = torch.load(load_fname, map_location=self.device,
                                        weights_only=True)
            self.model.load_state_dict(loaded_weights)
            print(f"成功加载预训练模型: {load_fname}")

        self.dataset = ObstacleDataset(world_files, num_samples=num_samples,
                                       target_zero_ratio=target_zero_ratio)

        train_size = int(0.8 * len(self.dataset))
        self.train_set, self.val_set = torch.utils.data.random_split(
            self.dataset, [train_size, len(self.dataset) - train_size])

        self.batch_size = 64
        self.optimizer = optim.AdamW(self.model.parameters(), lr=3e-4,
                                     weight_decay=1e-5)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.optimizer, T_0=20, T_mult=2, eta_min=1e-6)
        self.criterion = nn.MSELoss()

    def train(self):
        train_loader = DataLoader(self.train_set, batch_size=self.batch_size,
                                  shuffle=True, num_workers=0)
        val_loader = DataLoader(self.val_set, batch_size=self.batch_size,
                                num_workers=0)

        best_acc = 0.0

        for epoch in range(1, self.epochs + 1):
            self.model.train()
            train_metrics = {'loss': 0.0, 'danger_acc': 0.0, 'weighted_mae': 0.0}

            for inputs, labels in train_loader:
                inputs, labels = inputs.to(self.device), labels.to(self.device)

                self.optimizer.zero_grad()
                outputs = self.model(inputs)
                loss = self.criterion(outputs, labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(),
                                               max_norm=1.0)
                self.optimizer.step()

                train_metrics['loss'] += loss.item()
                bm = self._calculate_metrics(outputs, labels)
                train_metrics['danger_acc'] += bm['danger_acc']
                train_metrics['weighted_mae'] += bm['weighted_mae']

            val_metrics = self._validate(val_loader)

            self.scheduler.step()

            if val_metrics['danger_acc'] > best_acc:
                best_acc = val_metrics['danger_acc']
                torch.save(self.model.state_dict(), self.save_name)

            current_lr = self.optimizer.param_groups[0]['lr']

            n_train = len(train_loader)
            t_loss = train_metrics['loss'] / n_train
            t_acc = train_metrics['danger_acc'] / n_train
            t_mae = train_metrics['weighted_mae'] / n_train
            v_loss = val_metrics['loss']
            v_acc = val_metrics['danger_acc']
            v_mae = val_metrics['weighted_mae']

            print(f'\n{"="*50}')
            print(f'Epoch {epoch}/{self.epochs}  |  LR: {current_lr:.6e}')
            print(f'[Train] Loss: {t_loss:.6f} | Danger Acc: {t_acc:.1f}% | '
                  f'Weighted MAE: {t_mae:.4f}')
            print(f'[Val]   Loss: {v_loss:.6f} | Danger Acc: {v_acc:.1f}% | '
                  f'Weighted MAE: {v_mae:.4f}  (Best Acc: {best_acc:.1f}%)')
            print(f'{"="*50}\n')

    def _validate(self, loader):
        self.model.eval()
        metrics = {'loss': 0.0, 'danger_acc': 0.0, 'weighted_mae': 0.0}
        with torch.no_grad():
            for inputs, labels in loader:
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                outputs = self.model(inputs)
                metrics['loss'] += self.criterion(outputs, labels).item()
                bm = self._calculate_metrics(outputs, labels)
                metrics['danger_acc'] += bm['danger_acc']
                metrics['weighted_mae'] += bm['weighted_mae']
        for k in metrics:
            metrics[k] /= len(loader)
        return metrics

    def _calculate_metrics(self, preds, labels):
        return {
            'danger_acc': self._danger_accuracy(preds, labels),
            'weighted_mae': self._weighted_mae(preds, labels),
        }

    def _danger_accuracy(self, preds, labels,
                         danger_thresh=0.5, pred_tolerance=0.15):
        """危险区域预测准确率：label<0.5 且 |pred-label|<tolerance 视为正确"""
        danger_mask = labels < danger_thresh
        if not danger_mask.any():
            return 0.0
        errors = torch.abs(preds[danger_mask] - labels[danger_mask])
        correct = (errors < pred_tolerance).float()
        return correct.mean().item() * 100

    def _weighted_mae(self, preds, labels):
        """加权 MAE：危险方向 (label 接近 0) 权重更高"""
        weights = 1.0 - labels
        weights /= weights.sum(dim=1, keepdim=True) + 1e-7
        abs_errors = torch.abs(preds - labels)
        weighted_errors = (abs_errors * weights).sum(dim=1)
        return weighted_errors.mean().item()


if __name__ == "__main__":
    import argparse
    import glob

    parser = argparse.ArgumentParser(
        description="轻量级 Risk Sector CNN 预训练 (多地图采样)")
    parser.add_argument('--maps-dir', type=str, default='maps',
                        help='地图文件夹路径 (default: maps/)')
    parser.add_argument('--epochs', type=int, default=2000,
                        help='训练 epoch 数 (default: 2000)')
    parser.add_argument('--samples', type=int, default=350000,
                        help='数据集采样尝试数 (default: 350000)')
    parser.add_argument('--save', type=str, default='best_model_light.pth',
                        help='模型保存路径 (default: best_model_light.pth)')
    parser.add_argument('--load', type=str, default=None,
                        help='可选：加载已有权重继续训练')
    parser.add_argument('--world-dim', type=float, nargs=2,
                        default=[10.0, 10.0],
                        help='世界尺寸 宽 高 (单位: 米, default: 10 10)')
    parser.add_argument('--resolution', type=float, default=0.05,
                        help='地图分辨率 (default: 0.05)')
    parser.add_argument('--zero-ratio', type=float, default=0.06,
                        help='全零 front_map 目标占比 (default: 0.06)')
    args = parser.parse_args()

    maps_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            args.maps_dir)
    map_files = sorted(glob.glob(os.path.join(maps_dir, '*.png')))
    if not map_files:
        raise FileNotFoundError(f"在 {maps_dir} 中未找到任何 .png 地图文件")

    print(f"发现 {len(map_files)} 张地图:")
    for mf in map_files:
        print(f"  - {os.path.basename(mf)}")

    world_files = []
    for mf in map_files:
        yaml_path = mf.replace('.png', '.world.yaml')
        if not os.path.exists(yaml_path):
            yaml_content = f"""
world:
    world_height: {args.world_dim[1]}
    world_width: {args.world_dim[0]}
    xy_resolution: {args.resolution}
    world_map: "{os.path.basename(mf)}"
"""
            with open(yaml_path, 'w') as f:
                f.write(yaml_content)
        world_files.append(yaml_path)

    print(f"世界参数: {args.world_dim[0]}m x {args.world_dim[1]}m, "
          f"分辨率: {args.resolution} m/px")
    print(f"Epochs: {args.epochs}  采样尝试: {args.samples}  "
          f"目标空地图占比: {args.zero_ratio:.0%}")
    print(f"模型保存: {args.save}")

    trainer = Trainer(
        world_files=world_files,
        save_name=args.save,
        load_fname=args.load,
        epochs=args.epochs,
        num_samples=args.samples,
        target_zero_ratio=args.zero_ratio,
    )

    print(f"\n{'='*60}")
    print(f"  LightRiskEncoder 架构:")
    print(f"  Stem: Conv(1→8, k=5, s=2) + GN + SiLU")
    print(f"  ResBlock1: (8→16, s=2)  |  ResBlock2: (16→32, s=2)")
    print(f"  Head: AdaptiveAvgPool(4×4) → 512 → 64 → 32 + Sigmoid")
    print(f"  总参数: {trainer.model.count_parameters():,}")
    print(f"{'='*60}\n")

    trainer.train()
