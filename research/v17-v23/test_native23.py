"""Run python -B test_native23.py from virtual60 after native23.cmd.

CPU PyTorch provides the reference without cuDNN or GPU matrix libraries.
"""
from pathlib import Path
from native23 import torch, logits
import model22
import model23

ROOT = Path(__file__).resolve().parent


def check(kind, trained):
    if trained:
        folder = 'v22' if kind == 'gru' else 'v23'
        raw = (ROOT / folder / 'main' / (kind+'_0.bin')).read_bytes()
        model = model23.load(kind, raw)
    else:
        model = (model22 if kind == 'gru' else model23).Net(kind).eval()
        raw = model23.serialize(model)
    names = (['M'] if kind != 'gru' else []) + [
        'emb.weight', 'gru.weight_ih_l0', 'gru.weight_hh_l0',
        'gru.bias_ih_l0', 'gru.bias_hh_l0', 'head.weight']
    assert [name for name, _ in model.named_parameters()] == names
    flat = torch.frombuffer(bytearray(raw), dtype=torch.float32)
    assert torch.equal(flat, torch.nn.utils.parameters_to_vector(model.parameters()))
    weights = flat.cuda()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for n in (1, 64, 4096):
            ids = torch.randint(64, (n,9), dtype=torch.uint8)
            x = ids.cuda()
            got = logits(x, weights, kind)
            assert got.shape == (n,64) and got.dtype == torch.float32 and got.is_cuda
            ref = model(ids.long())
            y = got.cpu()
            err = (y-ref).abs().max().item()
            wrong = int((y.argmax(-1)!=ref.argmax(-1)).sum())
            print(kind, 'trained' if trained else 'random', n,
                  'max_abs', err, 'changed_top1', wrong)
            torch.testing.assert_close(y, ref, atol=1e-4, rtol=2e-5)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                captured = logits(x,weights,kind)
            x.copy_(ids.flip(1))
            graph.replay()
            torch.testing.assert_close(captured, logits(x,weights,kind), atol=0,rtol=0)
            x[0,0] = 64
            x[-1,-1] = 255
            graph.replay()
            assert captured[0].isnan().all() and captured[-1].isnan().all()
            assert captured[1:-1].isfinite().all()
        w = weights.new_empty(len(weights)+1)[1:]
        w.copy_(weights)
        torch.testing.assert_close(logits(x[1:9],w,kind),
                                   logits(x[1:9],weights,kind), atol=1e-6,rtol=1e-6)
        assert logits(x[:0],weights,kind).shape == (0,64)
        for args in ((x.float(), weights,kind), (x, weights[:-1],kind),
                     (x, weights, 'other'), (x[:,:8],weights,kind)):
            try:
                logits(*args)
            except (TypeError, ValueError):
                continue
            raise AssertionError('malformed input accepted')
    stream.synchronize()


@torch.inference_mode()
def run():
    torch.set_num_threads(2)
    torch.manual_seed(230)
    for name in ('kron','diag','gru'):
        for trained in (False, True):
            check(name, trained)
    print('PASS: random, trained, CUDA Graph, invalid symbols and shapes')


if __name__ == '__main__':
    run()
