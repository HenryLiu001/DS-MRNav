import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
from gym.spaces import Box
from torch.distributions.normal import Normal
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence
import torch.nn.functional as F

def mlp(sizes, activation, output_activation=nn.Identity):
    layers = []

    for j in range(len(sizes)-1):
        act = activation if j < len(sizes)-2 else output_activation
        layers += [nn.Linear(sizes[j], sizes[j+1]), act()]

    return nn.Sequential(*layers)

def mlp3(sizes, activation=nn.ReLU, output_activation=nn.Identity, drop_p = 0.5):

    layers = []
    for j in range(len(sizes)-1):
        if j < len(sizes)-3:
            act = activation
            layers += [nn.Linear(sizes[j], sizes[j+1]), nn.Dropout(p=drop_p), act()]
        else:
            layers += [nn.Linear(sizes[j], sizes[j+1]), nn.Tanh()] 

    return nn.Sequential(*layers)

class FeatureNorm(nn.Module):
    def __init__(self):
        super(FeatureNorm, self).__init__()
    
    def forward(self, x):
        # Unit-normalized features reduce risk-encoder overfitting.
        return F.normalize(x, p=2, dim=1)

class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(8, out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(8, out_channels)

        self.downsample = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
            nn.GroupNorm(8, out_channels)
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
    def __init__(self, input_channels=1, output_dim=32):
        super().__init__()

        self.stem = nn.Sequential(
            nn.Conv2d(input_channels, 8, kernel_size=5, stride=2,
                      padding=2, bias=False),
            nn.GroupNorm(4, 8),
            nn.SiLU(),
        )

        self.res1 = ResidualBlock(8, 16, stride=2)
        self.res2 = ResidualBlock(16, 32, stride=2)

        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            FeatureNorm(),
            nn.Linear(32 * 4 * 4, 64),
            nn.SiLU(),
            nn.Linear(64, output_dim),
            nn.Sigmoid(),
        )

    def forward(self, x):
        if x.dim() == 2:
            x = x.unsqueeze(0).unsqueeze(0)
        elif x.dim() == 3:
            x = x.unsqueeze(1)

        x = self.stem(x)
        x = self.res1(x)
        x = self.res2(x)
        x = self.head(x)
        return x

class DualStreamActorCritic(nn.Module):

    def __init__(self, observation_space, action_space, config):
        super().__init__()

        self.use_gpu = bool(config.use_gpu)
        if self.use_gpu:
            if not torch.cuda.is_available():
                raise RuntimeError('CUDA was requested, but no CUDA device is available.')
            torch.cuda.synchronize()

        cnn_feature_dim = 32
        state_dim = config.state_dim
        hnv_dim = config.rnn_hidden_dim

        dyn_head_hid_sizes = config.hidden_sizes_ac
        stat_head_hid_sizes = config.hidden_sizes_ac
        fusion_hid_sizes = config.hidden_sizes_ac

        dyn_head_out_dim = 64
        stat_head_out_dim = 64

        rnn = DynamicStateEncoder(
            config.state_dim,
            config.rnn_input_dim,
            config.rnn_hidden_dim,
            use_gpu=config.use_gpu,
            mode=config.rnn_mode,
            cnn_feature_dim=cnn_feature_dim,
        )

        if not isinstance(action_space, Box):
            raise TypeError('DS-MRNav requires a continuous Box action space.')

        self.pi = GaussianActor(
            state_dim=state_dim,
            hnv_dim=hnv_dim,
            cnn_dim=cnn_feature_dim,
            act_dim=action_space.shape[0],
            dyn_head_hid_sizes=dyn_head_hid_sizes,
            stat_head_hid_sizes=stat_head_hid_sizes,
            fusion_hid_sizes=fusion_hid_sizes,
            dyn_head_out_dim=dyn_head_out_dim,
            stat_head_out_dim=stat_head_out_dim,
            activation=config.activation,
            output_activation=config.output_activation,
            rnn_reader=rnn,
            use_gpu=config.use_gpu,
        )
        self.v = Critic(
            state_dim=state_dim,
            hnv_dim=hnv_dim,
            cnn_dim=cnn_feature_dim,
            dyn_head_hid_sizes=config.hidden_sizes_v,
            stat_head_hid_sizes=config.hidden_sizes_v,
            fusion_hid_sizes=config.hidden_sizes_v,
            dyn_head_out_dim=dyn_head_out_dim,
            stat_head_out_dim=stat_head_out_dim,
            activation=config.activation,
            output_activation=config.output_activation_v,
            rnn_reader=rnn,
            use_gpu=config.use_gpu,
        )


    def step(self, obs_dict, std_factor=1, return_debug=False):
        with torch.no_grad():
            if return_debug:
                pi_dis, _, policy_debug = self.pi._distribution_features_debug(obs_dict, std_factor)
            else:
                pi_dis = self.pi._distribution(obs_dict, std_factor)
                policy_debug = None
            a = pi_dis.sample()
            logp_a = self.pi._log_prob_from_distribution(pi_dis, a)
            v, cnn_features, robot_state, hnv, cnn_features_enhanced = self.v(obs_dict)

            if return_debug:
                policy_debug.update({
                    'cnn_feature_abs': torch.mean(torch.abs(cnn_features), dim=-1),
                    'hnv_abs': torch.mean(torch.abs(hnv), dim=-1),
                })

            if self.use_gpu:
                a = a.cpu()
                logp_a = logp_a.cpu()
                v = v.cpu()
                cnn_features = cnn_features.cpu()
                robot_state = robot_state.cpu()
                hnv = hnv.cpu()
                cnn_features_enhanced = cnn_features_enhanced.cpu()
                if return_debug:
                    policy_debug = {k: val.cpu() for k, val in policy_debug.items()}

            result = (
                a.numpy(), v.numpy(), logp_a.numpy(), np.round(cnn_features.numpy(), 2),
                robot_state.numpy(), hnv.numpy(), cnn_features_enhanced.numpy()
            )
            if return_debug:
                debug_np = {k: val.numpy() for k, val in policy_debug.items()}
                return (*result, debug_np)
            return result

    def act(self, obs_dict, std_factor=1):
        return self.step(obs_dict, std_factor)[0]


class DynamicStateEncoder(nn.Module):
    def __init__(self, state_dim, input_dim, hidden_dim, cnn_feature_dim, use_gpu=False, mode='GRU'):
        super().__init__()
        
        self.state_dim = state_dim
        self.mode = mode

        if mode == 'GRU':
            self.rnn_net = nn.GRU(input_dim, hidden_dim, batch_first=True)
        elif mode == 'LSTM':
            self.rnn_net = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        elif mode == 'biGRU':
            self.rnn_net = nn.GRU(input_dim, hidden_dim, batch_first=True, bidirectional=True)
        elif mode == 'self_attn':
            self.input_proj = nn.Linear(input_dim, hidden_dim)
            enc_layer = nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=4,
                dim_feedforward=2 * hidden_dim,
                dropout=0.0,
                batch_first=True,
                activation='relu'
            )
            self.attn_net = nn.TransformerEncoder(enc_layer, num_layers=1)
        else:
            raise ValueError(f"未知的 rnn mode: {mode}")
        
        self.use_gpu=use_gpu

        self.device = torch.device('cuda' if torch.cuda.is_available() and use_gpu else 'cpu')
        self.resmodel = LightRiskEncoder(input_channels=1, output_dim=cnn_feature_dim).to(self.device)

        load_fname = Path(__file__).resolve().parent.parent / 'policy_train' / 'best_model_light.pth'
        if not load_fname.exists():
            raise FileNotFoundError(f"未找到预训练CNN权重: {load_fname}")
        loaded_weights = torch.load(str(load_fname), map_location=self.device, weights_only=True)
        self.resmodel.load_state_dict(loaded_weights)
        self.resmodel.eval()
        for param in self.resmodel.parameters():
            param.requires_grad = False
        print(f"成功加载并冻结预训练模型: {load_fname}")

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

        self.feature_enhancer = nn.Sequential(
            nn.Linear(cnn_feature_dim, 64),
            nn.ReLU(),
            nn.Linear(64, cnn_feature_dim)
        )

        des_dim = state_dim + hidden_dim + cnn_feature_dim
        self.ln = nn.LayerNorm(des_dim) 

        if use_gpu:
            if hasattr(self, 'rnn_net'):
                self.rnn_net = self.rnn_net.cuda()
            if hasattr(self, 'input_proj'):
                self.input_proj = self.input_proj.cuda()
            if hasattr(self, 'attn_net'):
                self.attn_net = self.attn_net.cuda()
            self.feature_enhancer = self.feature_enhancer.cuda()

    def obs_rnn(self, obs_dict):

        obs = torch.as_tensor(obs_dict['state'], dtype=torch.float32)  
        front_map = torch.as_tensor(obs_dict['front_map'], dtype=torch.float32)

        if self.use_gpu:
            obs=obs.cuda() 
            front_map = front_map.cuda()

        moving_state = obs[self.state_dim:]
        robot_state = obs[:self.state_dim]
        mov_len = int(moving_state.size()[0] / self.input_dim)
        rnn_input = torch.reshape(moving_state, (1, mov_len, self.input_dim))

        if self.mode == 'self_attn':
            x = self.input_proj(rnn_input)
            h = self.attn_net(x)
            hnv = h.mean(dim=1).squeeze(0)
        elif self.mode == 'GRU' :
            output, hn = self.rnn_net(rnn_input)
            hnv = hn.squeeze(0).squeeze(0)
        elif self.mode == 'biGRU':
            output, hn = self.rnn_net(rnn_input)
            hnv = hn.sum(dim=0).squeeze(0)
        elif self.mode == 'LSTM':
            output, (hn, cn) = self.rnn_net(rnn_input)
            hnv = hn.squeeze(0).squeeze(0)
        
        cnn_features = self.resmodel(front_map).squeeze(0)
        cnn_risk_features = 1.0 - torch.clamp(cnn_features, 0.0, 1.0)
        cnn_features_enhanced = self.feature_enhancer(cnn_risk_features)

        hnv = F.normalize(hnv, p=2, dim=-1)
        cnn_features_enhanced = F.normalize(cnn_features_enhanced, p=2, dim=-1)

        return robot_state, hnv, cnn_features_enhanced, cnn_features

    def obs_rnn_list(self, obs_dict):
        
        obs_tensor_list = obs_dict['state']
        front_map_list = obs_dict['front_map']

        mov_len = [int((len(obs_tensor) - self.state_dim) // self.input_dim) for obs_tensor in obs_tensor_list]
        obs_pad = pad_sequence(obs_tensor_list, batch_first = True)
        robot_state_batch = obs_pad[:, :self.state_dim] 

        front_map_pad = pad_sequence(front_map_list, batch_first=True)

        if self.use_gpu:
            robot_state_batch=robot_state_batch.cuda()
            front_map_pad = front_map_pad.cuda()


        def obs_tensor_reform(obs_tensor):
            mov_tensor = obs_tensor[self.state_dim:]
            mov_tensor_len = int(len(mov_tensor)/self.input_dim)
            re_mov_tensor = torch.reshape(mov_tensor, (mov_tensor_len, self.input_dim)) 
            return re_mov_tensor
        
        re_mov_list = list(map(lambda o: obs_tensor_reform(o), obs_tensor_list))
        re_mov_pad = pad_sequence(re_mov_list, batch_first = True)

        if self.use_gpu:
            re_mov_pad=re_mov_pad.cuda()

        if self.mode == 'self_attn':
            lengths = torch.as_tensor(mov_len, dtype=torch.long, device=re_mov_pad.device)
            max_len = re_mov_pad.shape[1]
            x = self.input_proj(re_mov_pad)
            idx = torch.arange(max_len, device=x.device).unsqueeze(0)
            key_padding_mask = idx >= lengths.unsqueeze(1)
            h = self.attn_net(x, src_key_padding_mask=key_padding_mask)
            valid = (~key_padding_mask).float().unsqueeze(-1)
            denom = lengths.clamp_min(1).float().unsqueeze(-1)
            hnv = (h * valid).sum(dim=1) / denom
        else:
            moving_state_pack = pack_padded_sequence(re_mov_pad, mov_len, batch_first=True, enforce_sorted=False)
            
            if self.mode == 'GRU':
                output, hn= self.rnn_net(moving_state_pack)
            elif self.mode == 'biGRU':
                output, hn= self.rnn_net(moving_state_pack)
            elif self.mode == 'LSTM':
                output, (hn, cn) = self.rnn_net(moving_state_pack)

            if self.mode == 'biGRU':
                hnv = hn.sum(dim=0)
            else:
                hnv = hn.squeeze(0)

        cnn_features = self.resmodel(front_map_pad)
        cnn_risk_features = 1.0 - torch.clamp(cnn_features, 0.0, 1.0)
        cnn_features_enhanced = self.feature_enhancer(cnn_risk_features)

        hnv = F.normalize(hnv, p=2, dim=-1)
        cnn_features_enhanced = F.normalize(cnn_features_enhanced, p=2, dim=-1)

        return robot_state_batch, hnv, cnn_features_enhanced, cnn_features


class Actor(nn.Module):

    def _distribution(self, obs_dict):
        raise NotImplementedError

    def _log_prob_from_distribution(self, pi, act):
        raise NotImplementedError

    def forward(self, obs_dict, act=None, std_factor=1):
        pi = self._distribution(obs_dict, std_factor)
        logp_a = None

        if act is not None:   
            logp_a = self._log_prob_from_distribution(pi, act)

        return pi, logp_a


class GaussianActor(Actor):
    def __init__(self, state_dim, hnv_dim, cnn_dim, act_dim, 
                 dyn_head_hid_sizes, stat_head_hid_sizes, fusion_hid_sizes,
                 dyn_head_out_dim, stat_head_out_dim,
                 activation, output_activation, rnn_reader=None, use_gpu=False):
        super().__init__()

        self.rnn_reader = rnn_reader
        self.use_gpu = use_gpu
        self.log_std_min = -5.0
        self.log_std_max = 1.0

        dyn_head_input_dim = state_dim + hnv_dim
        self.dynamic_head = mlp(
            [dyn_head_input_dim] + list(dyn_head_hid_sizes) + [dyn_head_out_dim], 
            activation, 
            activation
        )

        stat_head_input_dim = state_dim + cnn_dim
        self.static_head = mlp(
            [stat_head_input_dim] + list(stat_head_hid_sizes) + [stat_head_out_dim],
            activation,
            activation
        )

        fusion_input_dim = dyn_head_out_dim + stat_head_out_dim
        self.fusion_layer = mlp(
            [fusion_input_dim] + list(fusion_hid_sizes) + [act_dim],
            activation,
            output_activation
        )

        log_std = -1 * np.ones(act_dim, dtype=np.float32)

        if use_gpu:
            self.log_std = torch.nn.Parameter(torch.as_tensor(log_std, device=torch.device('cuda')))
            self.dynamic_head = self.dynamic_head.cuda()
            self.static_head = self.static_head.cuda()
            self.fusion_layer = self.fusion_layer.cuda()
        else:
            self.log_std = torch.nn.Parameter(torch.as_tensor(log_std))

    def clamp_log_std_(self):
        self.log_std.data.clamp_(self.log_std_min, self.log_std_max)

    def _distribution_features_debug(self, obs_dict, std_factor=1):
        # PPO supplies observations as batches of tensors.
        if isinstance(obs_dict['state'], list):
            robot_state, hnv, cnn_features_enhanced, _ = self.rnn_reader.obs_rnn_list(obs_dict)
        else:
            robot_state, hnv, cnn_features_enhanced, _ = self.rnn_reader.obs_rnn(obs_dict)

        dyn_in = torch.cat([robot_state, hnv], dim=-1)
        dyn_out = self.dynamic_head(dyn_in)

        stat_in = torch.cat([robot_state, cnn_features_enhanced], dim=-1)
        stat_out = self.static_head(stat_in)

        fusion_in = torch.cat([dyn_out, stat_out], dim=-1)
        mu = self.fusion_layer(fusion_in) 
        
        std = torch.exp(torch.clamp(self.log_std, self.log_std_min, self.log_std_max))
        std = std_factor * std

        dyn_abs = torch.mean(torch.abs(dyn_out), dim=-1)
        stat_abs = torch.mean(torch.abs(stat_out), dim=-1)
        debug = {
            'dynamic_head_abs': dyn_abs,
            'static_head_abs': stat_abs,
            'fusion_mean_abs': torch.mean(torch.abs(fusion_in), dim=-1),
            'static_dynamic_abs_ratio': stat_abs / (dyn_abs + 1e-6),
            'log_std_mean': torch.ones_like(dyn_abs) * torch.mean(torch.clamp(self.log_std, self.log_std_min, self.log_std_max)),
        }

        return Normal(mu, std), cnn_features_enhanced, debug

    def _distribution_and_features(self, obs_dict, std_factor=1):
        pi, cnn_features_enhanced, _ = self._distribution_features_debug(obs_dict, std_factor)
        return pi, cnn_features_enhanced

    def _distribution(self, obs_dict, std_factor=1):
        pi, _ = self._distribution_and_features(obs_dict, std_factor)
        return pi

    def forward(self, obs_dict, act=None, std_factor=1, return_features=False):
        pi, cnn_features_enhanced = self._distribution_and_features(obs_dict, std_factor)
        logp_a = None

        if act is not None:
            logp_a = self._log_prob_from_distribution(pi, act)

        if return_features:
            return pi, logp_a, cnn_features_enhanced

        return pi, logp_a
        
    def _log_prob_from_distribution(self, pi, act):

        if self.use_gpu:
            act = act.cuda()

        return pi.log_prob(act).sum(axis=-1)


class Critic(nn.Module):
    def __init__(self, state_dim, hnv_dim, cnn_dim,
                 dyn_head_hid_sizes, stat_head_hid_sizes, fusion_hid_sizes,
                 dyn_head_out_dim, stat_head_out_dim,
                 activation, output_activation, rnn_reader=None, use_gpu=False):
        super().__init__()

        dyn_head_input_dim = state_dim + hnv_dim
        self.dynamic_head = mlp(
            [dyn_head_input_dim] + list(dyn_head_hid_sizes) + [dyn_head_out_dim], 
            activation, 
            activation
        )

        stat_head_input_dim = state_dim + cnn_dim
        self.static_head = mlp(
            [stat_head_input_dim] + list(stat_head_hid_sizes) + [stat_head_out_dim],
            activation,
            activation
        )

        fusion_input_dim = dyn_head_out_dim + stat_head_out_dim
        self.fusion_layer = mlp(
            [fusion_input_dim] + list(fusion_hid_sizes) + [1],
            activation,
            output_activation
        )

        if use_gpu:
            self.dynamic_head = self.dynamic_head.cuda()
            self.static_head = self.static_head.cuda()
            self.fusion_layer = self.fusion_layer.cuda()

        self.rnn_reader = rnn_reader

    def forward(self, obs_dict):

        if self.rnn_reader != None:
            if isinstance(obs_dict['state'], list):
                robot_state, hnv, cnn_features_enhanced, cnn_features = self.rnn_reader.obs_rnn_list(obs_dict)
            else:
                robot_state, hnv, cnn_features_enhanced, cnn_features = self.rnn_reader.obs_rnn(obs_dict)

        dyn_in = torch.cat([robot_state, hnv], dim=-1)
        dyn_out = self.dynamic_head(dyn_in)
        stat_in = torch.cat([robot_state, cnn_features_enhanced], dim=-1)
        stat_out = self.static_head(stat_in)

        fusion_in = torch.cat([dyn_out, stat_out], dim=-1)
        v = self.fusion_layer(fusion_in)

        return torch.squeeze(v, -1), cnn_features, robot_state, hnv, cnn_features_enhanced
