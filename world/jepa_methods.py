"""Compact maritime adaptations of H-JEPA, LeVJEPA and LeWAM.

Physical raster channels are generated from causal simulator observations, not
camera video. These are small CPU research models, not published checkpoints.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F

CHANNELS = 24
LATENT = 24
WIDTH = 32


def raster(states, env, anchor):
    """Fixed local N/E frame for the whole clip. Never recenter future frames."""
    relative = (states[..., :2]-anchor[..., None, :])/128
    yaw = states[..., 5]
    features = torch.cat((relative, states[..., 2:5], yaw.sin()[..., None], yaw.cos()[..., None],
                          states[..., 6:12], states[..., 13:14]/math.radians(15), env), -1)
    # 22 physical quantities plus a boat glyph and its heading arrow.
    grid = torch.linspace(-1, 1, 8, device=states.device)
    north, east = torch.meshgrid(grid, grid, indexing='ij')
    dn, de = north-relative[..., 0, None, None], east-relative[..., 1, None, None]
    glyph = torch.exp(-((dn/.22)**2+(de/.22)**2)/2)
    arrow = glyph*(dn*yaw.cos()[..., None, None]+de*yaw.sin()[..., None, None])/.22
    return torch.cat((features[..., None, None].expand(*features.shape, 8, 8),
                      glyph[..., None, :, :], arrow[..., None, :, :]), -3)


def sigreg(z, directions=64):
    """Epps-Pulley Gaussian ECF statistic, per time/view, half-domain quadrature."""
    if z.ndim == 2:
        z = z[:, None]
    n, _, d = z.shape
    theta = F.normalize(torch.randn(d, directions, device=z.device), dim=0)
    p = torch.einsum('btd,dk->tbk', z, theta)
    t = torch.linspace(0, 3, 17, device=z.device)
    phase = p[..., None]*t
    target = torch.exp(-t*t/2)
    error = (phase.cos().mean(1)-target).square()+phase.sin().mean(1).square()
    # Even integrand: the positive half-domain represents both +/- frequencies.
    return 2*n*torch.trapezoid(error*target, t, dim=-1).mean()


class FrameEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(CHANNELS, 32, 3, padding=1), nn.GELU(),
                                 nn.Conv2d(32, 32, 3, stride=2, padding=1), nn.GELU(),
                                 nn.Flatten(), nn.Linear(512, 64), nn.GELU(), nn.Linear(64, LATENT))

    def forward(self, image):
        shape = image.shape[:-3]
        return self.net(image.reshape(-1, CHANNELS, 8, 8)).reshape(*shape, LATENT)


def mlp(i, o, hidden=64):
    return nn.Sequential(nn.Linear(i, hidden), nn.GELU(), nn.Linear(hidden, o))


class Dynamics(nn.Module):
    def __init__(self, action=2):
        super().__init__()
        self.net = mlp(LATENT+action, LATENT)

    def forward(self, z, action):
        return z+self.net(torch.cat((z, action), -1))


class FlatJEPA(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = FrameEncoder()
        self.predictor = Dynamics()
        self.inverse = mlp(2*LATENT, 2)

    def encode(self, clip):
        return self.encoder(clip[..., -1, :, :, :])

    def predict(self, z, a):
        return self.predictor(z, a)

    def loss(self, images, actions):
        z = self.encoder(images)
        pred = self.predict(z[:, :-1], actions[:, :z.shape[1]-1])
        dyn = F.mse_loss(pred, z[:, 1:])
        inverse = F.mse_loss(self.inverse(torch.cat((z[:, :-1], z[:, 1:]), -1)), actions[:, :z.shape[1]-1])
        reg = sigreg(z)
        return dyn+.08*reg+inverse, dict(dynamics=dyn, sigreg=reg, inverse=inverse)


class HJEPA(FlatJEPA):
    def __init__(self):
        super().__init__()
        self.upper_encoder = mlp(LATENT, LATENT)
        self.action_encoder = mlp(4, 4)
        self.upper_predictor = Dynamics(4)
        self.upper_inverse = mlp(2*LATENT, 4)

    def loss(self, images, actions):
        base, values = super().loss(images, actions)
        z = self.encoder(images[:, ::2])
        upper = self.upper_encoder(z)
        count = upper.shape[1]-1
        pair = actions[:, :count*2].reshape(actions.shape[0], count, 4)
        macro = self.action_encoder(pair)
        dyn = F.mse_loss(self.upper_predictor(upper[:, :-1], macro), upper[:, 1:])
        inv = F.mse_loss(self.upper_inverse(torch.cat((upper[:, :-1], upper[:, 1:]), -1)), pair)
        reg = sigreg(upper)
        values.update(upper_dynamics=dyn, upper_sigreg=reg, upper_inverse=inv)
        return base+dyn+.16*reg+inv+.005*sigreg(macro), values


def video_mask(times):
    """CLS reads all patches; patches cannot read CLS or future frames."""
    n = times.numel()
    allowed = torch.zeros(n+1, n+1, dtype=torch.bool, device=times.device)
    allowed[0] = True
    allowed[1:, 1:] = times[None, :] <= times[:, None]
    return allowed


def rope(q, positions):
    # Three independent coordinate rotations, one pair/axis in an 8-D head.
    chunks = []
    for axis in range(3):
        a, b = q[..., 2*axis], q[..., 2*axis+1]
        angle = positions[:, axis]
        chunks.extend((a*angle.cos()-b*angle.sin(), a*angle.sin()+b*angle.cos()))
    return torch.cat((torch.stack(chunks, -1), q[..., 6:]), -1)


class VideoBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(WIDTH)
        self.qkv = nn.Linear(WIDTH, WIDTH*3)
        self.out = nn.Linear(WIDTH, WIDTH)
        self.ffnorm = nn.LayerNorm(WIDTH)
        self.ff = mlp(WIDTH, WIDTH)

    def forward(self, x, mask, positions):
        b, n, _ = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(b, n, 3, 4, 8).permute(2, 0, 3, 1, 4)
        q, k = rope(q, positions), rope(k, positions)
        value = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x+self.out(value.transpose(1, 2).reshape(b, n, WIDTH))
        return x+self.ff(self.ffnorm(x))


class VideoEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch = nn.Conv2d(CHANNELS, WIDTH, 2, stride=2)
        self.cls = nn.Parameter(torch.zeros(1, 1, WIDTH))
        self.blocks = nn.ModuleList([VideoBlock(), VideoBlock()])
        self.out = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, LATENT))

    def forward(self, images, drop=0., return_tokens=False):
        b, t = images.shape[:2]
        x = self.patch(images.reshape(-1, CHANNELS, 8, 8)).flatten(2).transpose(1, 2).reshape(b, t*16, WIDTH)
        pos = torch.cartesian_prod(torch.arange(t, device=x.device), torch.arange(4, device=x.device), torch.arange(4, device=x.device)).float()
        if drop:
            keep = torch.randperm(len(pos), device=x.device)[:max(1, round(len(pos)*(1-drop)))].sort().values
            x, pos = x[:, keep], pos[keep]
        mask = video_mask(pos[:, 0])
        pos = torch.cat((torch.zeros(1, 3, device=x.device), pos))
        x = torch.cat((self.cls.expand(b, -1, -1), x), 1)
        for block in self.blocks:
            x = block(x, mask, pos)
        return (self.out(x[:, 0]), x[:, 1:]) if return_tokens else self.out(x[:, 0])


class LeVJEPA(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = VideoEncoder()
        self.projector = mlp(LATENT, LATENT)
        self.predictor = Dynamics()
        self.inverse = mlp(2*LATENT, 2)

    def encode(self, clip):
        return self.encoder(clip)

    def predict(self, z, a):
        return self.predictor(z, a)

    def pretrain_loss(self, images):
        views = [images]
        for _ in range(2):
            top, left = torch.randint(0, 3, (2,)).tolist()
            crop = images[..., top:top+6, left:left+6]
            views.append(F.interpolate(crop.flatten(0, 1), size=(8, 8), mode='bilinear', align_corners=False).reshape_as(images))
        z = [self.projector(self.encoder(view, drop=.95)) for view in views]
        inv = sum(F.mse_loss(z[0], other) for other in z)/len(z)
        reg = sum(sigreg(value) for value in z)/len(z)
        return inv+.02*reg, dict(invariance=inv, sigreg=reg)


def mot_mask(history=2, chunk=4, clean=2):
    """No indirect action/goal leakage across multiple expert blocks."""
    # [history, query, clean actions, noisy actions, goal]
    n = history+1+clean+chunk+1
    mask = torch.zeros(n, n, dtype=torch.bool)
    query, c, a, goal = history, history+1, history+1+clean, n-1
    mask[:history, :history] = True
    mask[query, :history+1+clean] = True
    for i in range(clean):
        mask[c+i, :history] = True
        mask[c+i, c:c+i+1] = True
    for i in range(chunk):
        mask[a+i, :history] = True
        mask[a+i, a:a+i+1] = True
        mask[a+i, goal] = True
    mask[goal, goal] = True
    return mask


class MoTBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.norms = nn.ModuleList([nn.LayerNorm(WIDTH), nn.LayerNorm(WIDTH)])
        self.qkvs = nn.ModuleList([nn.Linear(WIDTH, 3*WIDTH), nn.Linear(WIDTH, 3*WIDTH)])
        self.outs = nn.ModuleList([nn.Linear(WIDTH, WIDTH), nn.Linear(WIDTH, WIDTH)])
        self.ffs = nn.ModuleList([nn.Sequential(nn.LayerNorm(WIDTH), mlp(WIDTH, WIDTH)) for _ in range(2)])
        self.time = nn.Linear(WIDTH, 3*WIDTH)
        nn.init.zeros_(self.time.weight)
        nn.init.zeros_(self.time.bias)

    def forward(self, x, typ, mask, time, noisy):
        shift, scale, gate = self.time(time).chunk(3, -1)
        values = []
        for i in range(2):
            y = self.norms[i](x)
            y = torch.where(noisy[None, :, None], y*(1+scale[:, None])+shift[:, None], y)
            values.append(self.qkvs[i](y))
        qkv = torch.where(typ[None, :, None], values[1], values[0])
        b, n, _ = x.shape
        q, k, v = qkv.reshape(b, n, 3, 4, 8).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask).transpose(1, 2).reshape(b, n, WIDTH)
        y = torch.where(typ[None, :, None], self.outs[1](y), self.outs[0](y))
        y = torch.where(noisy[None, :, None], y*gate[:, None], y)
        x = x+y
        return x+torch.where(typ[None, :, None], self.ffs[1](x), self.ffs[0](x))


class LeWAM(nn.Module):
    K, C = 2, 4

    def __init__(self):
        super().__init__()
        self.encoder = FrameEncoder()
        self.state_in = nn.Linear(LATENT, WIDTH)
        self.action_in = nn.Linear(2, WIDTH)
        self.goal_in = nn.Linear(LATENT+1, WIDTH)
        self.time_in = mlp(1, WIDTH)
        self.query = nn.Parameter(torch.zeros(1, 1, WIDTH))
        self.position = nn.Parameter(torch.randn(1, 10, WIDTH)*.02)
        self.blocks = nn.ModuleList([MoTBlock(), MoTBlock()])
        self.state_out = nn.Linear(WIDTH, LATENT)
        self.action_out = nn.Linear(WIDTH, 2)
        self.register_buffer('mask', mot_mask())
        self.register_buffer('typ', torch.tensor([0, 0, 0, 1, 1, 1, 1, 1, 1, 0], dtype=torch.bool))
        self.register_buffer('noisy', torch.tensor([0, 0, 0, 0, 0, 1, 1, 1, 1, 0], dtype=torch.bool))

    def encode(self, clip):
        return self.encoder(clip[:, [-3, -1]])

    def forward(self, history, clean, noisy, goal, time, horizon):
        b = history.shape[0]
        x = torch.cat((self.state_in(history), self.query.expand(b, -1, -1), self.action_in(clean),
                       self.action_in(noisy), self.goal_in(torch.cat((goal, horizon[:, None]), -1))[:, None]), 1)
        x = x+self.position
        for block in self.blocks:
            x = block(x, self.typ, self.mask, self.time_in(time[:, None]), self.noisy)
        return history[:, -1]+self.state_out(x[:, 2]), self.action_out(x[:, 5:9])

    def transition(self, history, clean):
        b = len(history)
        return self(history, clean, clean.new_zeros(b, 4, 2), history[:, -1]*0,
                    clean.new_zeros(b), clean.new_ones(b))[0]

    def loss(self, images, actions):
        z = self.encoder(images)
        history, target, goal = z[:, [0, 2]], z[:, 4], z[:, -1]
        a = actions[:, 2:6]
        noise, t = torch.randn_like(a), torch.rand(len(a), device=a.device)
        noisy = (1-t[:, None, None])*noise+t[:, None, None]*a
        pred, velocity = self(history, a[:, :2], noisy, goal, t, t.new_full((len(t),), .75))
        dyn, flow, reg = F.mse_loss(pred, target), F.mse_loss(velocity, a-noise), sigreg(z)
        return dyn+flow+.04*reg, dict(dynamics=dyn, flow=flow, sigreg=reg)


MODELS = {'flat_jepa': FlatJEPA, 'h_jepa': HJEPA, 'levjepa': LeVJEPA, 'lewam': LeWAM}


def project_actions(actions, previous):
    """Normalized box/slew constraints; projection preserves autograd."""
    result = []
    slew = actions.new_tensor([.5, 1/3])
    for a in actions.unbind(-2):
        previous = torch.maximum(torch.minimum(a, (previous+slew).clamp(-1, 1)), (previous-slew).clamp(-1, 1))
        result.append(previous)
    return torch.stack(result, -2)
