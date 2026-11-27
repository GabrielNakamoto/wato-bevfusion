"""MapTR-style polyline decoder over an existing BEV feature grid.

Pure PyTorch: no custom CUDA ops, nothing from mmcv 2.x, so it runs in our
existing mmdet3d 0.17 / torch 2.9 environment on Blackwell.

Design follows MapTR's decoder rather than the first stub:
  * N queries, each predicting K ordered points + a class
  * self-attention among queries (instance separation)
  * deformable-style cross-attention: sample the BEV feature at the current K
    points, learn a softmax weight per point, aggregate  (no dense attention
    over 40k BEV cells)
  * iterative refinement of the reference points, R layers
  * FFN per layer

Input : feat (B, C, H, W) on the ego BEV grid -- x = gx*extent, y = gy*extent,
        row index increasing with +y (BEVGridTransform's convention)
Output: dict(points=(B, N, K, 2) metres, logits=(B, N, num_classes))
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def points_to_norm(xy, extent):
    """metres -> grid_sample normalised coords. Row grows with +y, so no flip."""
    return torch.stack([xy[..., 0] / extent, xy[..., 1] / extent], dim=-1)


def sample_features(feat, xy, extent):
    """Bilinear sample feat (B,C,H,W) at xy (B,N,K,2) metres -> (B,N,K,C)."""
    b, c, h, w = feat.shape
    n, k = xy.shape[1], xy.shape[2]
    grid = points_to_norm(xy, extent).reshape(b, n * k, 1, 2)
    f = F.grid_sample(feat, grid, mode="bilinear", align_corners=False,
                      padding_mode="border")
    return f.view(b, c, n, k).permute(0, 2, 3, 1).contiguous()


class VectorDecoderLayer(nn.Module):
    def __init__(self, d=256, heads=4, num_points=20):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.norm_q = nn.LayerNorm(d)
        self.point_score = nn.Sequential(nn.Linear(2 * d, d), nn.ReLU(inplace=True),
                                         nn.Linear(d, 1))
        self.cross = nn.Sequential(nn.Linear(2 * d, d), nn.ReLU(inplace=True),
                                   nn.Linear(d, d))
        self.norm_c = nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.offset = nn.Sequential(nn.Linear(2 * d, d), nn.ReLU(inplace=True),
                                    nn.Linear(d, 2))

    def forward(self, q, feat, ref, extent):
        b, n, k, _ = ref.shape
        q = self.norm_q(q + self.self_attn(q, q, q, need_weights=False)[0])

        samp = sample_features(feat, ref, extent)            # (B,N,K,d)
        qk = q.unsqueeze(2).expand(-1, -1, k, -1)
        w = self.point_score(torch.cat([samp, qk], dim=-1)).squeeze(-1).softmax(-1)
        ctx = (samp * w.unsqueeze(-1)).sum(dim=2)            # (B,N,d)
        q = self.norm_c(q + self.cross(torch.cat([q, ctx], dim=-1)))
        q = q + self.ffn(q)

        delta = self.offset(torch.cat([samp, q.unsqueeze(2).expand(-1, -1, k, -1)], dim=-1))
        ref = (ref + delta * (extent * 0.08)).clamp(-extent, extent)
        return q, ref


class VectorMapHead(nn.Module):
    def __init__(self, in_channels=512, d=256, num_queries=64, num_points=20,
                 num_classes=3, refine_steps=4, extent=50.0, grid=None, heads=4,
                 temporal=False):
        super().__init__()
        self.extent = extent
        self.num_queries = num_queries
        grid = grid or max(2, int(round(num_queries ** 0.5)))
        self.num_points = num_points

        self.temporal = temporal
        self.proj = nn.Sequential(
            nn.Conv2d(in_channels, d, 1, bias=False),
            # GroupNorm, not BatchNorm: the head is often trained with batch 1-2
            # and BN then makes train and eval disagree violently
            nn.GroupNorm(32, d),
            nn.ReLU(inplace=True),
        )
        if temporal:
            # fuse [current, warped-previous, |difference|]: cheap at d=256
            # (3*d*d = 196 k) and it tolerates the small misalignments left by
            # SE(2)+bilinear warping
            self.fuse = nn.Sequential(
                nn.Conv2d(3 * d, d, 1, bias=False),
                nn.GroupNorm(16, d),
                nn.ReLU(inplace=True),
            )
        self.query = nn.Embedding(num_queries, d)
        # queries must know *where* they are, or every query looks the same and
        # the classifier cannot assign a lane to one of them
        self.pos = nn.Sequential(nn.Linear(2, d), nn.ReLU(inplace=True), nn.Linear(d, d))
        self.layers = nn.ModuleList(
            [VectorDecoderLayer(d, heads, num_points) for _ in range(refine_steps)])
        self.cls = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.ReLU(inplace=True),
                                 nn.Linear(d, num_classes))

        step = extent * 1.8 / max(1, grid - 1) if grid > 1 else 0.0
        init = torch.zeros(num_queries, num_points, 2)
        idx = 0
        for i in range(grid):
            for j in range(grid):
                if idx >= num_queries:
                    break
                x = -extent * 0.9 + i * step
                y = -extent * 0.9 + j * step
                t = torch.linspace(0, 1, num_points).unsqueeze(1)
                init[idx] = torch.cat([x + t * step, y + t * 0.0], dim=1)
                idx += 1
        self.register_buffer("ref_init", init)

    def forward(self, feat, prev=None):
        f = self.proj(feat)
        if self.temporal and prev is not None:
            fp = self.proj(prev)
            f = self.fuse(torch.cat([f, fp, (f - fp).abs()], dim=1))
        ref = self.ref_init.unsqueeze(0).expand(f.shape[0], -1, -1, -1).clone()
        q = self.query.weight.unsqueeze(0).expand(f.shape[0], -1, -1)
        for layer in self.layers:
            q = q + self.pos(ref.mean(dim=2))          # position-conditioned queries
            q, ref = layer(q, f, ref, self.extent)
        return {"points": ref, "logits": self.cls(q)}
