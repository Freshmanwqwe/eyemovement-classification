import torch
from torch import nn, einsum
from torch.utils.checkpoint import checkpoint
from einops import rearrange, repeat
from einops.layers.torch import Rearrange


class PreNorm(nn.Module):
    def __init__(self, dim, fn):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fn = fn
    def forward(self, x, **kwargs):
        return self.fn(self.norm(x), **kwargs)

class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, dropout = 0.):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout)
        )
    def forward(self, x):
        return self.net(x)

class SelfAttention(nn.Module):
    def __init__(self, dim, heads = 8, dim_head = 64, dropout = 0.):
        super().__init__()
        inner_dim = dim_head *  heads
        project_out = not (heads == 1 and dim_head == dim)

        self.heads = heads
        self.scale = dim_head ** -0.5

        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias = False)

        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout)
        ) if project_out else nn.Identity()

    def forward(self, x):
        b, n, _, h = *x.shape, self.heads
        qkv = self.to_qkv(x).chunk(3, dim = -1)
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h = h), qkv)

        dots = einsum('b h i d, b h j d -> b h i j', q, k) * self.scale

        attn = dots.softmax(dim=-1)

        out = einsum('b h i j, b h j d -> b h i d', attn, v)
        out = rearrange(out, 'b h n d -> b n (h d)')
        out =  self.to_out(out)
        return out


class TransformerBlock(nn.Module):
    def __init__(self, dim, heads, dim_head, mlp_dim, dropout = 0.):
        super().__init__()
        self.attn = PreNorm(dim, SelfAttention(dim, heads = heads, dim_head = dim_head, dropout = dropout))
        self.ff = PreNorm(dim, FeedForward(dim, mlp_dim, dropout = dropout))
        
    def forward(self, x):
        x = self.attn(x) + x
        x = self.ff(x) + x
        return x

class Transformer(nn.Module):
    def __init__(self, dim, depth, heads, dim_head, mlp_dim, dropout = 0., use_checkpointing=False):
        super(Transformer, self).__init__()
        self.use_checkpointing = use_checkpointing
        self.layers = nn.ModuleList([])
        self.norm = nn.LayerNorm(dim)
        for _ in range(depth):
            self.layers.append(TransformerBlock(dim, heads, dim_head, mlp_dim, dropout = dropout))
            
    def forward(self, x):
        for block in self.layers:
            if self.use_checkpointing and x.requires_grad:
                x = checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)
        return self.norm(x)


class ViViT(nn.Module):
    def __init__(self, num_frames, in_ch, out_ch, frame_size, patch_size, dim = 192, depth = 4, heads = 3, dim_head = 64,
                 dropout = 0., emb_dropout = 0., scale_dim = 4, pool = 'cls', use_checkpointing=True):
        super(ViViT, self).__init__()
        
        assert frame_size % patch_size == 0, 'Image dimensions must be divisible by the patch size.'
        num_patches = (frame_size // patch_size) ** 2
        patch_dim = in_ch * patch_size ** 2
        self.to_patch_embedding = nn.Sequential(
            Rearrange('b t c (h p1) (w p2) -> b t (h w) (c p1 p2)', p1 = patch_size, p2 = patch_size),
            nn.Linear(patch_dim, dim)
        )
        self.space_token = nn.Parameter(torch.randn(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.randn(1, num_frames, num_patches + 1, dim))
        self.space_transformer = Transformer(dim, depth, heads, dim_head, dim * scale_dim, dropout, use_checkpointing=use_checkpointing)
        
        self.temporal_token = nn.Parameter(torch.randn(1, 1, dim))
        self.temporal_transformer = Transformer(dim, depth, heads, dim_head, dim * scale_dim, dropout, use_checkpointing=use_checkpointing)
        
        self.emb_dropout = nn.Dropout(emb_dropout)
        
        self.pool = pool
        
        self.mlp_head = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, out_ch),
        )

    # x = [BATCH, T, C, H, W]
    def forward(self, x):
        # x = [b, t, seq_len, dim]
        x = self.to_patch_embedding(x)
        b, t, n, d = x.shape
        
        cls_space_tokens = repeat(self.space_token, '() n d -> b t n d', b = b, t = t)
        x = torch.cat((cls_space_tokens, x), dim = 2)
        x += self.pos_embed[:, :, :(n + 1)]
        x = self.emb_dropout(x)
        
        x = rearrange(x, 'b t n d -> (b t) n d')
        x = self.space_transformer(x)
        x = rearrange(x[:, 0], '(b t) ... -> b t ...', b = b)
        
        cls_temporal_tokens = repeat(self.temporal_token, '() t d -> b t d', b = b)
        x = torch.cat((cls_temporal_tokens, x), dim = 1)
        
        x = self.temporal_transformer(x)
        
        x = x.mean(dim = 1) if self.pool == 'mean' else x[:, 0]
        
        return self.mlp_head(x)
    
    
def test_shape():
    model = ViViT(num_frames=100, in_ch=2, out_ch=128, frame_size=256, patch_size=16, dropout=0.2).to('cuda')
    x = torch.randn(2, 100, 2, 256, 256).to('cuda')
    print(f"x:{ x.shape }")
    y = model(x)
    print(f"y:{ y.shape }")
    
    
if __name__  == "__main__":
    test_shape()
    