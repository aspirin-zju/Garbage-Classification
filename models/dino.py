"""DINOv2-S/14 的图像编码器和 Hugging Face 权重映射。"""
import torch
from torch import nn
from torch.nn import functional as F


class Block(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.scale1 = nn.Parameter(torch.ones(dim))
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.fc1 = nn.Linear(dim, 4 * dim)
        self.fc2 = nn.Linear(4 * dim, dim)
        self.scale2 = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        b, n, d = x.shape
        qkv = self.qkv(self.norm1(x)).view(b, n, 3, d // 64, 64)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        y = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, d)
        x = x + self.scale1 * self.proj(y)
        return x + self.scale2 * self.fc2(F.gelu(self.fc1(self.norm2(x))))


class DinoSmall(nn.Module):
    """DINOv2 ViT-S/14，只取 CLS token，与 ViT-B/16 的输出形式一致。"""
    def __init__(self, dim=384):
        super().__init__()
        self.patch = nn.Conv2d(3, dim, 14, 14)
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos = nn.Parameter(torch.zeros(1, 1370, dim))
        self.blocks = nn.ModuleList([Block(dim) for _ in range(12)])
        self.norm = nn.LayerNorm(dim, eps=1e-6)

    def forward(self, x):
        patches = self.patch(x)
        g = patches.shape[-1]
        grid = self.pos[:, 1:].transpose(1, 2).reshape(1, -1, 37, 37)
        grid = F.interpolate(grid, size=(g, g), mode='bicubic', align_corners=False)
        pos = torch.cat((self.pos[:, :1], grid.flatten(2).transpose(1, 2)), 1)
        x = torch.cat((self.cls.expand(len(x), -1, -1), patches.flatten(2).transpose(1, 2)), 1) + pos
        for block in self.blocks:
            x = block(x)
        x = self.norm(x).float()
        return x[:, 0]


def dino_state(path):
    from safetensors.torch import load_file
    src = load_file(str(path))
    state = {'cls': src['embeddings.cls_token'], 'pos': src['embeddings.position_embeddings']}
    for suffix in ('.weight', '.bias'):
        state['patch' + suffix] = src['embeddings.patch_embeddings.projection' + suffix]
        state['norm' + suffix] = src['layernorm' + suffix]
    for i in range(12):
        a, b = 'encoder.layer.%d.' % i, 'blocks.%d.' % i
        for j in ('1', '2'):
            state[b+'scale'+j] = src[a+'layer_scale'+j+'.lambda1']
        for s in ('.weight', '.bias'):
            state[b+'qkv'+s] = torch.cat([src[a+'attention.attention.'+k+s]
                                         for k in ('query', 'key', 'value')])
            for dst, origin in [('norm1','norm1'), ('norm2','norm2'), ('proj','attention.output.dense'),
                                ('fc1','mlp.fc1'), ('fc2','mlp.fc2')]:
                state[b+dst+s] = src[a+origin+s]
    return state
