"""Run from virtual60 with python -B test_fused23.py after building fused23.cmd."""
from fused23 import pool, torch


def reference(h, M, kind):
    """FP64, fully ordered pairs, no division by a Gram entry."""
    x = 1 + h.double().reshape(-1, 10, 8)
    v = torch.einsum('rikj,bij->brik', M.double(), x)
    if kind == 'diag':
        terms = v.square()
    else:
        terms = (v[:, :, None] * v[:, None, :]).flatten(1, 2)
    gram = terms.mean(-1)
    weights = torch.stack([
        torch.cat((gram[..., :i], gram[..., i+1:]), -1).prod(-1)
        for i in range(10)
    ], -1)
    t = (terms * weights.unsqueeze(-1)).sum(1)
    return (8*t / t.sum(-1, keepdim=True) - 1).flatten(1)


def explicit_binary_support(h, M, kind):
    """Independent 2**10 enumeration when indices 2..7 have zero amplitudes."""
    assert M[:, :, 2:, :].count_nonzero().item() == 0
    x = 1 + h.double().reshape(-1, 10, 8)
    v = torch.einsum('rikj,bij->brik', M.double(), x)
    amp = v[:, :, 0, :2]
    for i in range(1, 10):
        amp = (amp.unsqueeze(-1) * v[:, :, i, None, :2]).flatten(2)
    mass = amp.sum(1).square() if kind == 'kron' else amp.square().sum(1)
    mass = (mass / mass.sum(-1, keepdim=True)).reshape(len(h), *([2]*10))
    z = torch.full((len(h), 10, 8), -1., dtype=torch.float64, device=h.device)
    for i in range(10):
        axes = tuple(j+1 for j in range(10) if j != i)
        z[:, i, :2] = 8*mass.sum(axes) - 1
    return z.flatten(1)


def compare(h, M, kind, expected_fn=reference):
    y = pool(h, M, kind)
    assert y.dtype == torch.float32 and y.shape == h.shape and y.device == h.device
    ref = torch.cat([expected_fn(part, M, kind) for part in h.split(256)])
    torch.testing.assert_close(y.double(), ref, atol=1e-5, rtol=2e-5)
    return (y.double()-ref).abs().max().item()


@torch.inference_mode()
def run():
    torch.manual_seed(23)
    device = 'cuda'
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        eye = torch.eye(8, device=device).expand(4,10,8,8)
        for kind in ('kron','diag'):
            for n in (1,64,4096):
                h = torch.randn(n,80,device=device).tanh()
                M = eye + torch.randn_like(eye)*.1
                err = compare(h, M, kind)
                print(kind, n, 'max_abs_error', err)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    captured = pool(h, M, kind)
                h.neg_()
                M.add_(.01)
                graph.replay()
                torch.testing.assert_close(captured, pool(h, M, kind), atol=0, rtol=0)
            assert pool(h[:0], M, kind).shape == (0,80)
            # Contiguous tensor with an intentionally unaligned data pointer.
            shifted = torch.empty(2561,device=device)[1:].view_as(M)
            shifted.copy_(M)
            compare(h[:7], shifted, kind)
            shifted[:, :, 2:, :] = 0
            compare(h[:7], shifted, kind, explicit_binary_support)
            # One zero Gram term. Off-diagonal terms in that mode still matter.
            mixed = eye.clone()
            mixed[1, 0, :4, :] *= -1
            compare(torch.zeros_like(h[:1]), mixed, kind)
            assert pool(h[:1], torch.zeros_like(M), kind).isnan().all().item()
        torch.testing.assert_close(pool(h, M), pool(h, M, 'kron'), atol=0, rtol=0)
        for args in ((h[:, :79], M), (h, M[:2]), (h.half(), M),
                     (h, M.transpose(-2,-1)), (h, M, 'other')):
            try:
                pool(*args)
            except (TypeError, ValueError):
                continue
            raise AssertionError('malformed input was accepted')
    stream.synchronize()
    print('PASS: FP64, explicit support, CUDA Graph, layout and edge cases')


if __name__ == '__main__':
    run()
