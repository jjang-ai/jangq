"""Per-layer statistics + per-expert Hessians in the N0.5 capture-v3 schema (INTERNAL).

Mac (MLX) design: per-expert accumulators with a provisional mean fixed after the first 64 rows and a first-moment
correction at the end. Spark design: every routed row is spilled to disk during the layer pass (bf16 x, bf16 a, f32
w per expert) and the EXACT router-w^2-weighted mean and centered covariance are computed per expert afterwards in
fp32 (TF32 off). Same stored quantities:
  <w>_mean  = sum(w^2 x) / sum(w^2)
  <w>_cov   = sum(w^2 (x-mean)(x-mean)^T) / sum(w^2)   stored as fp32 diag + int16 correlation upper triangle
              + exact fp32 rows of the 32 largest-diagonal channels (gu_top_idx/gu_top_rows), so that
              n05.hess_cpu.HessStore / unpack_hess read the file unchanged
  wsum      = sum(w^2),  rows = number of routed rows
Experts with no routed row store zeros (mean 0, diag 0, tri 0, top_idx = first 32 channels) like the Mac file.
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import numpy as np
import torch

NTOP = 32
TRI_SCALE = 32767.0


class Reservoir:
    """Uniform reservoir of calibration rows (the Mac's Reservoir: random keys, keep the R smallest)."""

    def __init__(self, R: int, D: int, k: int, rng: np.random.Generator):
        self.R, self.rng = R, rng
        self.keys = np.zeros((0,), np.float64)
        self.rows = np.zeros((0, D), np.float16)
        self.tidx = np.zeros((0, k), np.int32)
        self.tw = np.zeros((0, k), np.float32)

    def add(self, x16: np.ndarray, idx: np.ndarray, w: np.ndarray):
        N = x16.shape[0]
        keys = self.rng.random(N)
        allk = np.concatenate([self.keys, keys])
        keep = np.argsort(allk, kind="stable")[: self.R]
        old = keep[keep < len(self.keys)]
        new = np.sort(keep[keep >= len(self.keys)] - len(self.keys))
        if len(new) == 0:
            return
        self.keys = np.concatenate([self.keys[old], keys[new]])
        self.rows = np.concatenate([self.rows[old], x16[new]])
        self.tidx = np.concatenate([self.tidx[old], idx[new]])
        self.tw = np.concatenate([self.tw[old], w[new]])


class Spill:
    """Per-expert append-only spill of routed rows for one layer (bounded host buffer, flushed to files)."""

    def __init__(self, d: Path, E: int, flush_bytes: int = int(1.5 * 2**30), resume: bool = False):
        self.d = Path(d)
        if self.d.exists() and not resume:
            shutil.rmtree(self.d)
        self.d.mkdir(parents=True, exist_ok=True)
        self.E = E
        self.buf: dict[int, list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}
        self.pending = 0
        self.flush_bytes = flush_bytes
        self.rows = np.zeros(E, np.int64)
        if resume:                                   # rows per expert from the file sizes (f32 weights, 4 bytes each)
            for e in range(E):
                pw = self.d / f"e{e}.w"
                if pw.exists():
                    self.rows[e] = pw.stat().st_size // 4

    def add(self, e: int, x: np.ndarray, a: np.ndarray, w: np.ndarray):
        self.buf.setdefault(e, []).append((x, a, w))
        self.pending += x.nbytes + a.nbytes + w.nbytes
        self.rows[e] += x.shape[0]
        if self.pending >= self.flush_bytes:
            self.flush()

    def flush(self):
        for e, lst in self.buf.items():
            for suf, i in (("x", 0), ("a", 1), ("w", 2)):
                with open(self.d / f"e{e}.{suf}", "ab") as f:
                    for t in lst:
                        f.write(t[i].tobytes())
                    f.flush()
                    try:                                  # keep spill pages out of the page cache (GB10 wedge guard)
                        os.fsync(f.fileno()); os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
                    except OSError:
                        pass
        self.buf = {}
        self.pending = 0

    def paths(self, e: int):
        return self.d / f"e{e}.x", self.d / f"e{e}.a", self.d / f"e{e}.w"

    def remove(self):
        shutil.rmtree(self.d, ignore_errors=True)


class LayerStats:
    """Everything the Mac `Stats` produced for one MoE layer, fed from moe.moe_forward's recorder callback."""

    def __init__(self, E: int, D: int, I: int, k: int, R: int, Rte: int, seed: int, spill: Spill | None, device):
        self.E, self.D, self.I, self.k = E, D, I, k
        self.dev = device
        self.sum_x2 = torch.zeros(D, dtype=torch.float32, device=device)
        self.count = 0
        self.e_x2 = torch.zeros((E, D), dtype=torch.float32, device=device)
        self.e_cnt = torch.zeros(E, dtype=torch.float32, device=device)
        self.e_a2 = torch.zeros((E, I), dtype=torch.float32, device=device)
        rng = np.random.default_rng(seed)
        self.tr, self.te = Reservoir(R, D, k, rng), Reservoir(Rte, D, k, rng)
        self.spill = spill

    def recorder(self, heldout_reservoir: bool, stats_from: int = 0):
        """stats_from: positions before it are context only (multi-turn rows share their prefix with earlier rows of the
        same scenario; the shared prefix feeds statistics once, through the row that carries stats_from = 0)."""
        def rec(x, idx, w, st, se, sw, acts, counts, offs):
            if stats_from > 0:
                keep = st >= stats_from                                  # routed (token, expert) pairs in the new part
                st, se, sw, acts = st[keep], se[keep], sw[keep], acts[keep]
                counts = torch.bincount(se, minlength=self.E)
                offs = torch.cumsum(counts, 0) - counts
                x, idx, w = x[stats_from:], idx[stats_from:], w[stats_from:]
                st = st - stats_from
            T = x.shape[0]
            if T == 0:
                return
            idn = idx.to("cpu").numpy().astype(np.int32)
            wn = w.float().to("cpu").numpy()
            x16 = x.to(torch.float16).to("cpu").numpy()
            if heldout_reservoir:
                self.te.add(x16, idn, wn)
                return
            xf = x.float()
            self.sum_x2 += (xf * xf).sum(0)
            self.count += T
            self.e_cnt += counts.float()
            # per-expert second moments over routed rows (sorted order: expert blocks)
            xs = x.index_select(0, st)                                   # (T*k, D) bf16
            xs2 = (xs.float() ** 2)
            self.e_x2.index_add_(0, se, xs2)
            self.e_a2.index_add_(0, se, acts.float() ** 2)
            self.tr.add(x16, idn, wn)
            if self.spill is not None:
                xs_np = xs.view(torch.int16).to("cpu").numpy().view(np.uint16)
                a_np = acts.view(torch.int16).to("cpu").numpy().view(np.uint16)
                w_np = sw.float().to("cpu").numpy().astype(np.float32)
                c = counts.tolist()
                o = offs.tolist()
                for e in range(self.E):
                    n = c[e]
                    if n:
                        self.spill.add(e, xs_np[o[e]:o[e] + n], a_np[o[e]:o[e] + n], w_np[o[e]:o[e] + n])
        return rec

    def state(self) -> dict:
        return {"sum_x2": self.sum_x2.cpu(), "count": self.count, "e_x2": self.e_x2.cpu(), "e_cnt": self.e_cnt.cpu(), "e_a2": self.e_a2.cpu(),
                "tr": (self.tr.keys, self.tr.rows, self.tr.tidx, self.tr.tw), "te": (self.te.keys, self.te.rows, self.te.tidx, self.te.tw)}

    def load_state(self, s: dict):
        self.sum_x2 = s["sum_x2"].to(self.dev); self.count = s["count"]; self.e_x2 = s["e_x2"].to(self.dev); self.e_cnt = s["e_cnt"].to(self.dev); self.e_a2 = s["e_a2"].to(self.dev)
        self.tr.keys, self.tr.rows, self.tr.tidx, self.tr.tw = s["tr"]; self.te.keys, self.te.rows, self.te.tidx, self.te.tw = s["te"]

    def stats_dict(self, prefix: str) -> dict:
        b = f"{prefix}.mlp"
        out = {b + ".sum_x2": self.sum_x2.cpu().numpy(), b + ".count": np.array([float(self.count)], np.float32),
               b + ".expert_sum_x2": self.e_x2.cpu().numpy(), b + ".expert_count": self.e_cnt.cpu().numpy(),
               b + ".rows": self.tr.rows, b + ".rows_topk_idx": self.tr.tidx, b + ".rows_topk_w": self.tr.tw,
               b + ".te_rows": self.te.rows, b + ".te_rows_topk_idx": self.te.tidx, b + ".te_rows_topk_w": self.te.tw,
               b + ".switch_mlp.down_proj.expert_sum_a2": self.e_a2.cpu().numpy(),
               b + ".switch_mlp.down_proj.expert_count": self.e_cnt.cpu().numpy()}
        return {k: v for k, v in out.items() if v.size > 0}


class ResidentDiag:
    """Input second moment, row count and |x| max per input channel for every nn.Linear of a layer (not the n-gram
    table), keyed in MLX runtime naming `<prefix>.<module path>` -> .diag / .rows / .amax (feeds imatrix + AWQ)."""

    def __init__(self):
        self.acc: dict[str, list] = {}
        self.handles = []
        self.enabled = True
        self.stats_from = 0

    def install(self, layer: torch.nn.Module, prefix: str):
        for path, m in layer.named_modules():
            if isinstance(m, torch.nn.Linear) and "ngram" not in path:
                name = f"{prefix}.{path}"

                def hook(mod, args, _name=name):
                    if not self.enabled:
                        return
                    x = args[0]
                    if self.stats_from:
                        if x.ndim == 3 and x.shape[1] > self.stats_from:      # (1, T, D) linears
                            x = x[:, self.stats_from:]
                        elif x.ndim == 2 and x.shape[0] > self.stats_from:    # (T, D): router / shared expert from moe_forward
                            x = x[self.stats_from:]
                    xf = x.reshape(-1, x.shape[-1]).float()
                    d = (xf * xf).sum(0)
                    am = xf.abs().amax(0)
                    a = self.acc.get(_name)
                    if a is None:
                        self.acc[_name] = [d, xf.shape[0], am]
                    else:
                        a[0] += d
                        a[1] += xf.shape[0]
                        torch.maximum(a[2], am, out=a[2])

                self.handles.append(m.register_forward_pre_hook(hook))

    def uninstall(self):
        for h in self.handles:
            h.remove()
        self.handles = []

    def state(self) -> dict:
        return {k: [v[0].cpu(), v[1], v[2].cpu()] for k, v in self.acc.items()}

    def load_state(self, s: dict, device):
        self.acc = {k: [v[0].to(device), v[1], v[2].to(device)] for k, v in s.items()}

    def dump(self) -> dict:
        out = {}
        for k, v in self.acc.items():
            out[k + ".diag"] = (v[0] / max(v[1], 1)).cpu().numpy()
            out[k + ".rows"] = np.array([float(v[1])], np.float32)
            out[k + ".amax"] = v[2].cpu().numpy()
        return out


@torch.no_grad()
def weighted_cov_from_files(px: Path, pw: Path, n: int, D: int, device, chunk: int = 32768):
    """Exact w^2-weighted mean and centered covariance (fp32) of n bf16 rows stored as uint16 bits.
    The expert's rows are read from disk ONCE into GPU memory (<= ~1 GB per expert) and both passes run there."""
    w = torch.from_numpy(np.fromfile(pw, dtype=np.float32, count=n)).to(device)
    w2 = w * w
    S = float(w2.sum().item())
    X = torch.from_numpy(np.fromfile(px, dtype=np.uint16, count=n * D).view(np.int16)).view(torch.bfloat16).reshape(n, D).to(device)
    for p_ in (px, pw):                                   # drop the just-read pages (no page-cache build-up)
        try:
            fd = os.open(p_, os.O_RDONLY); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); os.close(fd)
        except OSError:
            pass
    m = torch.zeros(D, dtype=torch.float32, device=device)
    for s0 in range(0, n, chunk):
        xb = X[s0:s0 + chunk].float()
        m += (xb * w2[s0:s0 + chunk, None]).sum(0)
    mu = m / max(S, 1e-30)
    H = torch.zeros((D, D), dtype=torch.float32, device=device)
    for s0 in range(0, n, chunk):
        Y = (X[s0:s0 + chunk].float() - mu) * w[s0:s0 + chunk, None]
        H.addmm_(Y.T, Y)
    H /= max(S, 1e-30)
    del X
    return mu, H, S


def compress(H: torch.Tensor, iu: torch.Tensor):
    d = torch.clamp(torch.diagonal(H), min=0.0)
    s = torch.where(d > 0, torch.rsqrt(torch.clamp(d, min=1e-30)), torch.zeros_like(d))
    corr = (H * s[:, None] * s[None, :]).reshape(-1)[iu]
    tri = torch.round(torch.clamp(corr, -1.0, 1.0) * TRI_SCALE).to(torch.int16)
    top = torch.argsort(-d)[:NTOP].to(torch.int32)
    rows = H[top.long()]
    return d, tri, top, rows


@torch.no_grad()
def build_hess_file(spill: Spill, out_path: Path, E: int, D: int, I: int, device, log=print) -> dict:
    """Second pass over the spilled rows -> capture-v3 Hessian file. Returns diagnostics."""
    from safetensors.numpy import save_file
    iu_d = torch.from_numpy(tri_index(D)).to(device)
    iu_i = torch.from_numpy(tri_index(I)).to(device)
    nd, ni = D * (D + 1) // 2, I * (I + 1) // 2
    gu_diag = np.zeros((E, D), np.float32); gu_tri = np.zeros((E, nd), np.int16)
    dn_diag = np.zeros((E, I), np.float32); dn_tri = np.zeros((E, ni), np.int16)
    gu_top_idx = np.tile(np.arange(NTOP, dtype=np.int32), (E, 1)); dn_top_idx = gu_top_idx.copy()
    gu_top_rows = np.zeros((E, NTOP, D), np.float32); dn_top_rows = np.zeros((E, NTOP, I), np.float32)
    gu_mean = np.zeros((E, D), np.float32); dn_mean = np.zeros((E, I), np.float32)
    wsum = np.zeros(E, np.float32); rows = spill.rows.astype(np.float32)
    nonpos = [0, 0]; ratio = [0.0, 0.0]
    for e in range(E):
        n = int(spill.rows[e])
        if n == 0:
            continue
        px, pa, pw = spill.paths(e)
        for gi, (p, dim, iu, dl, tl, il, rl, ml) in enumerate(((px, D, iu_d, gu_diag, gu_tri, gu_top_idx, gu_top_rows, gu_mean),
                                                              (pa, I, iu_i, dn_diag, dn_tri, dn_top_idx, dn_top_rows, dn_mean))):
            mu, H, S = weighted_cov_from_files(p, pw, n, dim, device)
            d, tri, top, r = compress(H, iu)
            dl[e] = d.cpu().numpy(); tl[e] = tri.cpu().numpy(); il[e] = top.cpu().numpy(); rl[e] = r.cpu().numpy(); ml[e] = mu.cpu().numpy()
            nonpos[gi] += int((torch.diagonal(H) <= 0).sum().item())
            ratio[gi] = max(ratio[gi], float(torch.max(torch.where(d > 0, mu * mu / torch.clamp(d, min=1e-30), torch.zeros_like(d))).item()))
            if gi == 0:
                wsum[e] = S
    out = {"gu_diag": gu_diag, "gu_tri": gu_tri, "dn_diag": dn_diag, "dn_tri": dn_tri,
           "gu_top_idx": gu_top_idx, "gu_top_rows": gu_top_rows, "dn_top_idx": dn_top_idx, "dn_top_rows": dn_top_rows,
           "gu_mean": gu_mean, "dn_mean": dn_mean, "wsum": wsum, "rows": rows}
    tmp = out_path.with_suffix(".tmp.safetensors")
    save_file(out, str(tmp))
    tmp.replace(out_path)
    fd = os.open(str(out_path), os.O_RDONLY); os.fsync(fd); os.close(fd)
    r_ = spill.rows
    return {"rows_min": int(r_.min()), "rows_median": float(np.median(r_)), "rows_max": int(r_.max()),
            "experts_ge_1000": int((r_ >= 1000).sum()), "var_le0_gu": nonpos[0], "var_le0_dn": nonpos[1],
            "max_mean2_over_var_gu": ratio[0], "max_mean2_over_var_dn": ratio[1]}


def tri_index(n: int) -> np.ndarray:
    r, c = np.triu_indices(n)
    return (r.astype(np.int64) * n + c)
