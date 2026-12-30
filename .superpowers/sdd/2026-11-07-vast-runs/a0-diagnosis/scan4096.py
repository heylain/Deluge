import sys, torch
sys.path.insert(0, "/home/LAIN/dev/Deluge")
from deluge.kernels.head_scan import head_chunked_scan
torch.manual_seed(0)
B, T, H, P = 2, 4096, 12, 96
# trained-like per-head decays: memories ~1.1 to ~60k tokens, plus per-token jitter
mem = torch.tensor([1.1, 1.5, 2, 3, 5, 8, 20, 100, 500, 3000, 20000, 60000], dtype=torch.float64)
base = torch.log1p(-1 / mem)                        # log a
log_a = (base[None, None] * torch.exp(0.3 * torch.randn(B, T, H, dtype=torch.float64))).cuda()
bv = torch.randn(B, T, H * P, dtype=torch.float64).cuda() * torch.sqrt(-torch.expm1(2 * log_a)).repeat_interleave(P, -1)
h0 = torch.randn(B, H * P, dtype=torch.float64).cuda()

def seq(la, v, h):
    a = la.exp().repeat_interleave(P, -1); out = []
    for t in range(T):
        h = a[:, t] * h + v[:, t]; out.append(h)
    return torch.stack(out, 1)

ref = seq(log_a, bv, h0)
got, last = head_chunked_scan(log_a.float(), bv.float(), h0.float(), 64)
err = (got.double() - ref).abs()
per_head = err.view(B, T, H, P).amax((0, 1, 3)); rms = ref.view(B, T, H, P).pow(2).mean((0, 1, 3)).sqrt()
print("forward max rel err per head:", " ".join(f"{e/r:.1e}" for e, r in zip(per_head.tolist(), rms.tolist())))

# backward: d(sum of states at t=4095) / d bv[:, 0] must equal prod of a over 1..4095 per head
la32 = log_a.float().requires_grad_(True); v32 = bv.float().requires_grad_(True); h32 = h0.float().requires_grad_(True)
s, _ = head_chunked_scan(la32, v32, h32, 64)
s[:, -1].sum().backward()
analytic = torch.exp(log_a[:, 1:].sum(1))           # [B, H]
g = v32.grad[:, 0].view(B, H, P).mean(-1).double()
print("d h[4095]/d bv[0] got     :", " ".join(f"{x:.3e}" for x in g[0].tolist()))
print("d h[4095]/d bv[0] analytic:", " ".join(f"{x:.3e}" for x in analytic[0].tolist()))
# gradient wrt log_a at an early position (long-range credit assignment)
la64 = log_a.clone().requires_grad_(True); v64 = bv.clone(); 
r = seq(la64, v64, h0); r[:, -1].sum().backward()
gl = la32.grad[:, 10]; gr = la64.grad[:, 10]
print("d/dlog_a[t=10] rel err per head:", " ".join(f"{x:.1e}" for x in ((gl.double()-gr).abs().amax(0)/(gr.abs().amax(0)+1e-30)).tolist()))
