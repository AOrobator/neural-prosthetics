"""Small CPU reference implementations. All embedding spans come from the caller."""
import torch
from torch import nn


def route_state(z):
    """One unbatched navigator state. Channels are binary except signed reachability."""
    if z.ndim != 2 or z.size(0) != 8 or z.size(1) < 124:
        raise ValueError('Expected eight navigator slots with >=124 channels')
    route = (z[0, 97] + z[0, 99]).clamp(0, 1)
    reachable = ((1 + z[0, 108]) / 2).clamp(0, 1)
    active = (route + reachable - 1).relu()
    unreachable = (route - reachable).relu()
    moves = z[2:8, 96:124].reshape(24, 7)[:, 1:5].clamp(0, 1)
    return (moves + active - 1).relu(), unreachable


def wsp_v4(prompt, z, banks, tail=5):
    """Splice a compact frozen embedding sequence before the assistant tail."""
    if not 0 < tail <= len(prompt):
        raise ValueError('Invalid assistant tail')
    moves, unreachable = route_state(z)
    reach, endpoint = z[0, 96], z[0, 98]
    route = (z[0, 97] + z[0, 99]).clamp(0, 1)
    parts = [banks['cue']]

    def select(name, weights):
        # Ragged spans, in bank order. Valid input has at most one active bit.
        for index in (weights > .5).nonzero().flatten().tolist():
            parts.append(banks[name][index])

    select('headers', torch.stack([reach, route, endpoint]))
    select('body', torch.cat([unreachable.view(1), reach * z[7, 96:104]]))
    select('x', endpoint * z[2, 96:116])
    select('y', endpoint * z[3, 96:116])
    for i, move in enumerate(moves):
        select('first' if i == 0 else 'next', move)
    if moves.sum() > .5:
        parts.append(banks['stop'])
    return torch.cat([prompt[:-tail], *parts, prompt[-tail:]])


def features(z):
    moves, unreachable = route_state(z)
    reroute = torch.maximum(z[0, 99], z[0, 111]).clamp(0, 1)
    valid = (moves[0].sum() + unreachable).clamp(0, 1)
    return torch.cat([moves[0], torch.stack([unreachable, reroute,
                                              z[0, 110].clamp(0, 1), valid])])


def rms(x):
    return (x.float() * (x.float().square().mean(-1, keepdim=True) + 1e-6).rsqrt()).to(x.dtype)


class Compass(nn.Module):
    taps = (17, 19, 23)

    def __init__(self, width=6656):
        super().__init__()
        self.in_norm_weight = nn.Parameter(torch.ones(8))
        self.pos_emb = nn.Parameter(torch.randn(4, 8) * .05)
        self.w_shared = nn.Linear(8, width, bias=False)
        self.tap_rot = nn.ModuleDict({str(i): nn.Linear(8, 8, bias=False) for i in self.taps})
        self.tap_log_radius = nn.ParameterDict({
            str(i): nn.Parameter(torch.zeros(1, 1)) for i in self.taps})

    def forward(self, inputs):
        x = rms(inputs.to(self.pos_emb))[:, None, :] * self.in_norm_weight + self.pos_emb
        out = {}
        for i in self.taps:
            y = self.w_shared(self.tap_rot[str(i)](x))
            radius = self.tap_log_radius[str(i)].float().clamp(-15, 10).exp()
            out[i] = (rms(y).float() * radius).to(y.dtype)
        return out


def pre_layer(hidden, layer, deltas):
    """Apply once per prefill before the indicated zero-based block."""
    if layer not in deltas:
        return hidden
    delta = deltas[layer].to(hidden)
    if layer == min(deltas):
        return torch.cat([delta, hidden], dim=1)
    k = delta.size(1)
    return torch.cat([hidden[:, :k] + delta, hidden[:, k:]], dim=1)


if __name__ == '__main__':
    torch.manual_seed(7)
    z = torch.zeros(8, 128)
    z[0, 97] = z[0, 108] = z[2, 97] = z[2, 107] = 1
    z[0, 110] = 2 / 24
    # Synthetic one-vector spans make the order easy to inspect.
    table = torch.eye(16)
    banks = dict(cue=table[:1], headers=table[1:4, None], first=table[4:8, None],
                 next=table[8:12, None], stop=table[12:13])
    prompt = torch.zeros(6, 16)
    result = wsp_v4(prompt, z, banks)
    print('WSP span indices for UP, RIGHT:', result[1:-5].argmax(1).tolist())
    bridge = Compass()
    deltas = bridge(features(z)[None])
    hidden = torch.zeros(1, 6, 6656)
    for tap in bridge.taps:
        hidden = pre_layer(hidden, tap, deltas)
    print('Random Compass parameters:', sum(p.numel() for p in bridge.parameters()))
    print('Sequence shape after injection:', tuple(hidden.shape))
