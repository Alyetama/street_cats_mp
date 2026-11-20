#!/usr/bin/env python3
"""Fine-tune DINOv3 ViT-L/16 as a binary cat-gate classifier (cat vs not_cat)
on ONE cat-gate CV fold (or the final fit), the dog leash recipe.

    <dino python> tools/catgate/cv/dino_ft.py --jobs JOBS.json --out DIR [--save-model] [recipe flags]

Called by run_cv.py under `dino_python` of data/gate/catgate_cv_local.json
(torch + transformers + the locally cached DINOv3 weights; HF offline). It
never decides folds: JOBS.json lists the crops with their role
(train / inner_val / outer / test), label y (1 = cat) and the crop file in the
arm's framing. Outputs in DIR: log.txt, summary.json, oof.jsonl (p(cat) of
every inner_val and outer/test crop at the CHOSEN epoch), epochs.npz
(per-epoch inner-val p), and with --save-model the chosen-epoch weights
(trainable.pt + config.json + parity.json: frame_path, box, p of 64
inner-val crops, the leash_vit parity format) for later production wiring.

RECIPE = the dog leash fine-tune (barracuda dogs_detection/leash90/finetune/
finetune.py, the CV that chose pad050 and stopped the final fit at epoch 4),
copied, not imported (another repo), with only the label / fold plumbing
changed:
  * facebook/dinov3-vitl16-pretrain-lvd1689m; last 4 of 24 blocks + final
    norm trainable, the rest frozen (no autograd graph, asserted); backbone
    kept in eval() (train mode jitters DINOv3's RoPE coordinates);
  * head LN(2048) -> Dropout(0.1) -> Linear(2048, 1) on concat[pooler_output,
    mean patch tokens excl. CLS + 4 registers], fp32;
  * input: crop decoded RGB, long side capped at 1.15 x 448 = 515 (BICUBIC,
    only if larger) and held in RAM as uint8; letterbox 448 on the ImageNet
    mean; ImageNet normalise. Train aug before the letterbox: hflip p .5,
    random crop 0.8-1.0 of the area at 0.9-1.1 x the aspect,
    brightness/contrast/saturation U(0.8, 1.2) in random order;
  * AdamW (fused, state pre-allocated), head lr 1e-3, backbone lr 2e-5 at the
    top block and the norm x0.8 per block down, wd 0.05 on >= 2-D weights,
    1 warmup epoch then cosine to 0 over --epochs (12), clip 1.0, batch 16,
    class-balanced BCE, bf16 autocast with fp32 master weights, TF32 matmuls;
  * eval batch 32 (2 x batch; under bf16 the batch SHAPE moves p by up to
    1e-2, so every prediction here and in production is made at 32: a last
    partial batch is padded with mean-grey canvases and the padding's outputs
    dropped, as leash_vit.Forward does -- the one deviation from the leash
    finetune.py, which scored its last batch unpadded);
  * augmentation / shuffle seeds [seed, tag, epoch(, index)], tag = the fold
    number, 99 for the final fit (the leash finetune.py rule).
Epoch: after every epoch the inner_val crops are predicted; the chosen epoch
is the max inner-val BA at 0.5 (ties -> higher inner-val AUC -> EARLIER
epoch), as the leash CV chose by inner-val BA@0.5. The chosen epoch's
weights are kept on the CPU; the outer/test crops are predicted ONCE, after
the last epoch, with those weights -- they are never seen before the choice.
"""
import argparse
import gc
import hashlib
import io
import itertools
import json
import math
import os
import resource
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np  # noqa: E402
from PIL import Image, ImageEnhance  # noqa: E402

MODEL_ID = "facebook/dinov3-vitl16-pretrain-lvd1689m"
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
FILL = tuple(int(round(v * 255)) for v in MEAN)
CACHE_SCALE = 1.15
LOG = None
OOM_CFG = {"mem_frac": None, "wait": 10.0, "cap_tries": 3}
RECIPE_KEYS = ("unfreeze", "epochs", "batch", "eval_batch", "lr_head", "lr_backbone", "layer_decay", "wd",
               "warmup_epochs", "clip", "head_dropout", "res", "seed")


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    if LOG:
        with open(LOG, "a") as fh:
            fh.write(s + "\n")


# ── metrics (no sklearn) ────────────────────────────────────────────────────
def ba(y, p, t=0.5):
    y, p = np.asarray(y), np.asarray(p)
    pos = y == 1
    if pos.sum() == 0 or (~pos).sum() == 0:
        return float("nan")
    return float(0.5 * ((p[pos] >= t).mean() + (p[~pos] < t).mean()))


def auc(y, p):
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    pos, neg = p[y == 1], p[y == 0]
    if not len(pos) or not len(neg):
        return float("nan")
    allp = np.concatenate([pos, neg])
    order = np.argsort(allp, kind="mergesort")
    srt = allp[order]
    _, first, counts = np.unique(srt, return_index=True, return_counts=True)
    r = np.empty(len(allp))
    r[order] = np.repeat(first + (counts + 1) / 2.0, counts)
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


# ── images (leash finetune.py, verbatim) ────────────────────────────────────
def read_file(path):
    with open(path, "rb") as fh:
        return fh.read()


def decode_cached(b, res):
    """bytes -> RGB uint8 array, long side <= round(CACHE_SCALE*res) (BICUBIC)."""
    im = Image.open(io.BytesIO(b))
    im.load()
    im = im.convert("RGB")
    cap = int(round(CACHE_SCALE * res))
    w, h = im.size
    if max(w, h) > cap:
        s = cap / max(w, h)
        im = im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BICUBIC)
    return np.asarray(im, dtype=np.uint8).copy()


def letterbox(im, res):
    w, h = im.size
    s = res / max(w, h)
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    im = im.resize((nw, nh), Image.BICUBIC)
    canvas = Image.new("RGB", (res, res), FILL)
    canvas.paste(im, ((res - nw) // 2, (res - nh) // 2))
    a = (np.asarray(canvas, np.float32) / 255.0 - MEAN) / STD
    return a.transpose(2, 0, 1)


def augment(arr, rng):
    im = Image.fromarray(arr)
    if rng.random() < 0.5:
        im = im.transpose(Image.FLIP_LEFT_RIGHT)
    W, H = im.size
    s = rng.uniform(0.8, 1.0)
    r = math.exp(rng.uniform(math.log(0.9), math.log(1.1)))
    cw = min(W, max(1, round(W * math.sqrt(s * r))))
    ch = min(H, max(1, round(H * math.sqrt(s / r))))
    x0 = int(rng.integers(0, W - cw + 1))
    y0 = int(rng.integers(0, H - ch + 1))
    im = im.crop((x0, y0, x0 + cw, y0 + ch))
    ops = (ImageEnhance.Brightness, ImageEnhance.Contrast, ImageEnhance.Color)
    for k in rng.permutation(3):
        im = ops[k](im).enhance(rng.uniform(0.8, 1.2))
    return im


def batch_iter(batches, fn, workers):
    with ThreadPoolExecutor(max(1, workers)) as ex:
        it = iter(batches)
        q = deque(ex.submit(fn, b) for b in itertools.islice(it, max(1, workers)))
        while q:
            f = q.popleft()
            nb = next(it, None)
            if nb is not None:
                q.append(ex.submit(fn, nb))
            yield f.result()


# ── model (leash finetune.py) ───────────────────────────────────────────────
def build_backbone(torch):
    from transformers import AutoModel
    return AutoModel.from_pretrained(MODEL_ID, dtype=torch.float32)


def backbone_fingerprint(backbone):
    h = hashlib.sha256()
    for n, p in backbone.named_parameters():
        if not p.requires_grad:
            h.update(n.encode())
            h.update(np.ascontiguousarray(p.detach().cpu().float().numpy()))
    return {"frozen_sha256": h.hexdigest(), "commit": getattr(backbone.config, "_commit_hash", None)}


def make_net(torch, backbone, head_dropout):
    nn = torch.nn
    nreg = int(getattr(backbone.config, "num_register_tokens", 0) or 0)
    D = backbone.config.hidden_size

    class GateNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = backbone
            self.nreg = nreg
            self.head = nn.Sequential(nn.LayerNorm(2 * D), nn.Dropout(head_dropout), nn.Linear(2 * D, 1))
            nn.init.normal_(self.head[2].weight, std=0.01)
            nn.init.zeros_(self.head[2].bias)

        def train(self, mode=True):
            super().train(mode)
            self.backbone.eval()
            return self

        def forward(self, x):
            o = self.backbone(pixel_values=x)
            hs = o.last_hidden_state
            feat = torch.cat([o.pooler_output, hs[:, 1 + self.nreg:].mean(1)], 1)
            with torch.autocast(device_type=x.device.type, enabled=False):
                return self.head(feat.float()).squeeze(1)

    return GateNet()


def freeze(backbone, n):
    for p in backbone.parameters():
        p.requires_grad_(False)
    L = len(backbone.model.layer)
    blocks = list(range(L - n, L)) if n > 0 else []
    for i in blocks:
        for p in backbone.model.layer[i].parameters():
            p.requires_grad_(True)
    if n > 0:
        for p in backbone.norm.parameters():
            p.requires_grad_(True)
    return blocks


def param_groups(net, blocks, a):
    L = len(net.backbone.model.layer)
    groups = []

    def add(named, lr, tag):
        dec = [p for n, p in named if p.requires_grad and p.ndim >= 2]
        nod = [p for n, p in named if p.requires_grad and p.ndim < 2]
        if dec:
            groups.append({"params": dec, "lr": lr, "base_lr": lr, "weight_decay": a.wd, "tag": tag})
        if nod:
            groups.append({"params": nod, "lr": lr, "base_lr": lr, "weight_decay": 0.0, "tag": tag + "/nd"})
    add(list(net.head.named_parameters()), a.lr_head, "head")
    if blocks:
        add(list(net.backbone.norm.named_parameters()), a.lr_backbone, "norm")
    for i in blocks:
        add(list(net.backbone.model.layer[i].named_parameters()), a.lr_backbone * a.layer_decay ** (L - 1 - i),
            "block%d" % i)
    return groups


def autograd_check(torch, net, x, blocks):
    rec, hooks = {}, []
    layers = net.backbone.model.layer

    def mk(name):
        def h(m, i, o):
            t = o[0] if isinstance(o, (tuple, list)) else o
            rec[name] = bool(t.requires_grad) or (t.grad_fn is not None)
        return h
    hooks.append(net.backbone.embeddings.register_forward_hook(mk("embeddings")))
    for i, lay in enumerate(layers):
        hooks.append(lay.register_forward_hook(mk(i)))
    net.train()
    out = net(x)
    for h in hooks:
        h.remove()
    frozen = [i for i in range(len(layers)) if i not in blocks]
    fg = [i for i in frozen if rec[i]]
    tg = [i for i in blocks if rec[i]]
    log("  autograd check: embeddings graph=%s; frozen blocks with a graph %d/%d; trainable %d/%d; logit grad=%s"
        % (rec["embeddings"], len(fg), len(frozen), len(tg), len(blocks), out.requires_grad))
    assert not rec["embeddings"] and not fg and len(tg) == len(blocks) and out.requires_grad
    del out


def _cap_bound(torch):
    try:
        if OOM_CFG["mem_frac"] is None or not (torch.cuda.is_available() and torch.cuda.is_initialized()):
            return None
        free, total = torch.cuda.mem_get_info()
        room = OOM_CFG["mem_frac"] * total - torch.cuda.memory_reserved()
        return free > room + 2 ** 30
    except Exception:  # noqa: BLE001
        return None


def with_oom_retry(torch, fn, what, on_oom=None, tries=60):
    """Run fn(); on an OOM wait and run it again (fn must be idempotent: never
    wrap optimizer.step())."""
    cap_hits = 0
    for attempt in range(tries):
        try:
            return fn()
        except torch.OutOfMemoryError as e:
            msg = str(e).splitlines()[0][:160] if str(e) else ""
        if on_oom:
            on_oom()
        gc.collect()
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            torch.cuda.empty_cache()
        log("  OOM in %s, retry %d/%d in %gs: %s" % (what, attempt + 1, tries, OOM_CFG["wait"], msg))
        cap_hits = cap_hits + 1 if _cap_bound(torch) else 0
        if cap_hits >= OOM_CFG["cap_tries"]:
            raise SystemExit("OOM in %s %dx while the GPU had room: raise --mem-frac (do not lower --batch)"
                             % (what, cap_hits))
        time.sleep(OOM_CFG["wait"])
    raise SystemExit("GPU never freed up (%s)" % what)


def predict_arrays(torch, net, arrs, res, device, batch, workers, amp):
    net.eval()
    out = []
    batches = [arrs[i:i + batch] for i in range(0, len(arrs), batch)]
    pad = np.empty((res, res, 3), np.uint8)
    pad[:] = FILL                 # leash_vit.Forward's padding canvas

    def prep(b):
        n = len(b)
        b = list(b) + [pad] * (batch - n)     # every batch has the shape production scores at
        return np.stack([letterbox(Image.fromarray(x), res) for x in b]), n
    for xb, n in batch_iter(batches, prep, workers):
        def run():
            x = torch.from_numpy(xb).to(device)
            with torch.inference_mode(), torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                                                        enabled=amp):
                return torch.sigmoid(net(x).float()).cpu().numpy()[:n]
        out.append(with_oom_retry(torch, run, "eval") if device.type == "cuda" else run())
    out = np.concatenate(out) if out else np.zeros(0, np.float32)
    assert len(out) == len(arrs)
    return out


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--save-model", action="store_true", help="save the chosen-epoch weights (final fit)")
    ap.add_argument("--unfreeze", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=12, help="cosine schedule length = epochs run")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--eval-batch", type=int, default=32)
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--lr-backbone", type=float, default=2e-5)
    ap.add_argument("--layer-decay", type=float, default=0.8)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--warmup-epochs", type=float, default=1.0)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--head-dropout", type=float, default=0.1)
    ap.add_argument("--res", type=int, default=448)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    ap.add_argument("--mem-frac", type=float, default=0.6)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--io-threads", type=int, default=4)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--max-steps", type=int, default=0, help="smoke only: stop each epoch after N steps")
    return ap


def main():
    global LOG
    a = build_parser().parse_args()
    out = a.out
    os.makedirs(out, exist_ok=True)
    for f in ("summary.json", "log.txt", "oof.jsonl", "epochs.npz", "trainable.pt", "config.json",
              "parity.json", "selfcheck.json"):
        if os.path.exists(os.path.join(out, f)):
            os.remove(os.path.join(out, f))
    LOG = os.path.join(out, "log.txt")
    T0 = time.time()
    jobs = json.load(open(a.jobs))
    items = jobs["items"]
    recipe = {k: getattr(a, k) for k in RECIPE_KEYS}
    fold = str(jobs.get("fold"))
    tag = 99 if fold == "final" else int(fold.replace("fold", ""))     # leash finetune.py: 99 = final
    log("== dino_ft %s" % " ".join(sys.argv[1:]))
    log("  arm %s fold %s framing %s  recipe %s" % (jobs.get("arm"), jobs.get("fold"), jobs.get("framing"),
                                                     json.dumps(recipe)))
    import torch
    torch.set_num_threads(a.threads)
    dev = torch.device(a.device)
    is_cuda = dev.type == "cuda"
    if is_cuda:
        assert torch.cuda.is_available(), "cuda requested but not available"
        torch.cuda.set_per_process_memory_fraction(a.mem_frac, 0)
        OOM_CFG["mem_frac"] = a.mem_frac
        torch.backends.cuda.matmul.allow_tf32 = True
    amp = is_cuda
    log("  torch %s transformers %s device %s precision %s" % (torch.__version__,
                                                               __import__("transformers").__version__, dev,
                                                               "bf16 autocast, fp32 master" if amp else "fp32"))
    role = np.array([it["role"] for it in items])
    y = np.array([int(it["y"]) for it in items])
    tr = np.flatnonzero(role == "train")
    iv = np.flatnonzero(role == "inner_val")
    te = np.flatnonzero((role == "outer") | (role == "test"))
    assert len(tr) and len(iv), "need train and inner_val crops"
    for nm, ix in (("train", tr), ("inner_val", iv), ("held-out", te)):
        log("  %-9s n=%5d cat=%5d not_cat=%5d" % (nm, len(ix), int(y[ix].sum()), int(len(ix) - y[ix].sum())))

    t = time.time()
    paths = [it["path"] for it in items]
    with ThreadPoolExecutor(a.io_threads) as ex:
        raw = list(ex.map(read_file, paths))
    in_sha = hashlib.sha256()
    for it, b in zip(items, raw):
        in_sha.update(it["cand_id"].encode())
        in_sha.update(hashlib.sha256(b).digest())
    with ThreadPoolExecutor(a.io_threads) as ex:
        imgs = list(ex.map(lambda b: decode_cached(b, a.res), raw))
    del raw
    log("  loaded %d crops in %.0fs, %.0f MiB uint8 in RAM (long side <= %d); input sha256 %s"
        % (len(imgs), time.time() - t, sum(x.nbytes for x in imgs) / 2 ** 20, int(round(CACHE_SCALE * a.res)),
           in_sha.hexdigest()[:16]))

    t = time.time()
    torch.manual_seed(a.seed)
    backbone = build_backbone(torch)
    net = make_net(torch, backbone, a.head_dropout)
    blocks = freeze(backbone, a.unfreeze)
    n_tr = sum(p.numel() for p in net.parameters() if p.requires_grad)
    bfp = backbone_fingerprint(backbone)
    log("  model %s: trainable blocks %s + final norm + head; trainable params %s; frozen fingerprint %s"
        % (MODEL_ID, blocks, format(n_tr, ","), bfp["frozen_sha256"][:16]))
    if is_cuda:
        with_oom_retry(torch, lambda: net.to(dev), "model to GPU", on_oom=lambda: net.cpu(), tries=120)
    else:
        net.to(dev)
    groups = param_groups(net, blocks, a)
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.999), eps=1e-8, fused=is_cuda)
    trainable = [p for p in net.parameters() if p.requires_grad]

    def prime():
        opt.zero_grad(set_to_none=True)
        for q in trainable:
            q.grad = torch.zeros_like(q)
        lrs = [g["lr"] for g in opt.param_groups]
        for g in opt.param_groups:
            g["lr"] = 0.0
        try:
            opt.step()
        finally:
            for g, lr in zip(opt.param_groups, lrs):
                g["lr"] = lr
            opt.zero_grad(set_to_none=True)
        for st in opt.state.values():
            st["step"].zero_()
    before = [q.detach().cpu().clone() for q in trainable]
    if is_cuda:
        with_oom_retry(torch, prime, "optimizer state", on_oom=lambda: opt.zero_grad(set_to_none=True))
    else:
        prime()
    assert all(torch.equal(b, q.detach().cpu()) for b, q in zip(before, trainable)), "priming changed weights"
    del before
    log("  model ready in %.0fs" % (time.time() - t))

    ytr = y[tr].astype(np.float32)
    npos, nneg = ytr.sum(), len(ytr) - ytr.sum()
    wpos, wneg = len(ytr) / (2 * npos), len(ytr) / (2 * nneg)
    log("  class weights: cat %.3f (n=%d), not_cat %.3f (n=%d)" % (wpos, npos, wneg, nneg))
    spe = math.ceil(len(tr) / a.batch)
    steps_ep = min(spe, a.max_steps) if a.max_steps else spe
    total = a.epochs * spe
    warm = max(1, int(round(a.warmup_epochs * spe)))

    def lr_mult(step):
        if step < warm:
            return (step + 1) / warm
        return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warm) / max(1, total - warm))))
    loss_fn = torch.nn.functional.binary_cross_entropy_with_logits

    def build_train(ixs, ep):
        xs = [letterbox(augment(imgs[i], np.random.default_rng([a.seed, tag, ep, int(i)])), a.res) for i in ixs]
        return np.stack(xs), y[ixs].astype(np.float32)
    x0, _ = build_train(tr[:2], 0)

    def chk(xa=x0):
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp):
            autograd_check(torch, net, torch.from_numpy(xa).to(dev), blocks)
    with_oom_retry(torch, chk, "autograd check") if is_cuda else chk()
    opt.zero_grad(set_to_none=True)
    del x0

    hist, P_in = [], []
    best_key, best_state, best_ep = None, None, None
    step = 0
    if is_cuda:
        torch.cuda.reset_peak_memory_stats()
    for ep in range(1, a.epochs + 1):
        t0 = time.time()
        net.train()
        order = np.random.default_rng([a.seed, tag, ep]).permutation(tr)
        batches = [order[i:i + a.batch] for i in range(0, len(order), a.batch)][:steps_ep]
        losses = []
        for xb, yb in batch_iter(batches, lambda b: build_train(b, ep), a.workers):
            m = lr_mult(step)
            for g in opt.param_groups:
                g["lr"] = g["base_lr"] * m

            def fwd_bwd():
                opt.zero_grad(set_to_none=True)
                x = torch.from_numpy(xb).to(dev, non_blocking=True)
                yt = torch.from_numpy(yb).to(dev)
                w = yt * float(wpos) + (1 - yt) * float(wneg)
                with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp):
                    logit = net(x)
                loss = (w * loss_fn(logit.float(), yt, reduction="none")).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, a.clip)
                return float(loss.item())
            lv = (with_oom_retry(torch, fwd_bwd, "train forward/backward",
                                 on_oom=lambda: opt.zero_grad(set_to_none=True)) if is_cuda else fwd_bwd())
            try:
                opt.step()       # never retried: a half-applied AdamW update must not be applied twice
            except torch.OutOfMemoryError as e:
                raise SystemExit("OOM inside optimizer.step() at epoch %d step %d (%s): aborting this fold"
                                 % (ep, step, str(e)[:120]))
            if not math.isfinite(lv):
                raise SystemExit("non-finite loss at epoch %d step %d" % (ep, step))
            losses.append(lv)
            step += 1
        assert {float(st["step"]) for st in opt.state.values()} == {float(step)}, "Adam step count != steps taken"
        ttrain = time.time() - t0
        p_iv = predict_arrays(torch, net, [imgs[i] for i in iv], a.res, dev, a.eval_batch, a.workers, amp)
        P_in.append(p_iv)
        rec = {"epoch": ep, "train_loss": round(float(np.mean(losses)), 5), "lr_mult_end": round(lr_mult(step - 1), 4),
               "steps": step, "train_s": round(ttrain, 1), "inner_ba05": ba(y[iv], p_iv), "inner_auc": auc(y[iv], p_iv)}
        key = (rec["inner_ba05"] if math.isfinite(rec["inner_ba05"]) else -1,
               rec["inner_auc"] if math.isfinite(rec["inner_auc"]) else -1, -ep)
        if best_key is None or key > best_key:
            best_key, best_ep = key, ep
            best_state = {n: p.detach().cpu().clone() for n, p in net.named_parameters() if p.requires_grad}
        rec["epoch_s"] = round(time.time() - t0, 1)
        if is_cuda:
            rec["peak_gpu_gib"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 3)
        hist.append(rec)
        np.savez(os.path.join(out, "epochs.tmp.npz"), p_inner=np.stack(P_in), iv_idx=iv,
                 iv_ids=np.array([items[i]["cand_id"] for i in iv]))
        os.replace(os.path.join(out, "epochs.tmp.npz"), os.path.join(out, "epochs.npz"))
        log("  epoch %2d/%d loss %.4f lr x%.3f steps %d train %.0fs (%.2f s/step) | inner-val BA@0.5 %.4f AUC %.4f"
            " | peak GPU %s | %.0fs" % (ep, a.epochs, rec["train_loss"], rec["lr_mult_end"], step, ttrain,
                                        ttrain / max(1, len(batches)), rec["inner_ba05"], rec["inner_auc"],
                                        rec.get("peak_gpu_gib"), rec["epoch_s"]))

    # ---- restore the chosen epoch; predict the held-out crops once
    with torch.no_grad():
        named = dict(net.named_parameters())
        for n, v in best_state.items():
            named[n].copy_(v.to(named[n].device))
    p_iv = P_in[best_ep - 1]
    p_iv_re = predict_arrays(torch, net, [imgs[i] for i in iv], a.res, dev, a.eval_batch, a.workers, amp)
    restore_dp = float(np.abs(p_iv_re - p_iv).max())
    t1 = time.time()
    p_te = (predict_arrays(torch, net, [imgs[i] for i in te], a.res, dev, a.eval_batch, a.workers, amp)
            if len(te) else np.zeros(0))
    log("  CHOSEN epoch %d (inner-val BA@0.5 %.4f AUC %.4f); restored weights re-predict inner val max |dp| %.2e; "
        "held-out %d crops predicted in %.0fs" % (best_ep, best_key[0], best_key[1], restore_dp, len(te),
                                                  time.time() - t1))
    with open(os.path.join(out, "oof.jsonl.tmp"), "w") as fh:
        for ix, p in [(i, float(v)) for i, v in zip(iv, p_iv)] + [(i, float(v)) for i, v in zip(te, p_te)]:
            it = items[ix]
            fh.write(json.dumps({"cand_id": it["cand_id"], "role": it["role"], "y": int(it["y"]), "p": p}) + "\n")
    os.replace(os.path.join(out, "oof.jsonl.tmp"), os.path.join(out, "oof.jsonl"))
    peak_gpu = round(torch.cuda.max_memory_allocated() / 2 ** 30, 3) if is_cuda else None
    summ = {"arm": jobs.get("arm"), "fold": jobs.get("fold"), "framing": jobs.get("framing"), "model_id": MODEL_ID,
            "recipe": recipe, "args": vars(a), "backbone": bfp, "torch": torch.__version__,
            "transformers": __import__("transformers").__version__, "pillow": Image.__version__,
            "n_trainable_params": n_tr, "n_train": int(len(tr)), "n_inner_val": int(len(iv)),
            "n_heldout": int(len(te)), "input_sha256": in_sha.hexdigest(), "history": hist,
            "chosen_epoch": best_ep, "selection": "max inner-val BA@0.5; ties -> higher inner-val AUC -> earlier",
            "restore_max_abs_dp_inner": restore_dp, "steps_per_epoch": steps_ep,
            "seconds_total": round(time.time() - T0, 1), "peak_gpu_gib": peak_gpu,
            "peak_rss_gib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20, 2)}
    if a.save_model:
        sp = os.path.join(out, "trainable.pt")
        torch.save(best_state, sp)
        sha = hashlib.sha256(open(sp, "rb").read()).hexdigest()
        cfg = {"model_id": MODEL_ID, "kind": "dinov3-catgate", "framing": jobs.get("framing"), "res": a.res,
               "unfreeze": a.unfreeze, "head_dropout": a.head_dropout, "nreg": net.nreg,
               "features": "concat[pooler_output, mean patch tokens excl. CLS+registers] -> LN -> Dropout -> Linear",
               "preprocess": "q95 JPEG crop -> decode RGB -> long side <= %d (BICUBIC, only if larger) -> letterbox "
                             "%d on the ImageNet mean -> ImageNet normalise" % (int(round(CACHE_SCALE * a.res)), a.res),
               "epochs_schedule": a.epochs, "chosen_epoch": best_ep, "trainable_keys": sorted(best_state),
               "state_sha256": sha, "backbone": bfp, "recipe": recipe, "args": vars(a), "smoke": bool(a.max_steps),
               "torch": torch.__version__, "transformers": __import__("transformers").__version__}
        json.dump(cfg, open(os.path.join(out, "config.json"), "w"), indent=1)
        sel = list(iv[:64])
        json.dump({"note": "leash_vit parity format: p of the chosen-epoch model on the first 64 inner-val crops, "
                           "scored here in full batches of %d; production re-cuts each crop from frame_path at box "
                           "(the catbin_v1 manifest box) with the %s framing and must reproduce p" %
                           (a.eval_batch, jobs.get("framing")),
                   "framing": jobs.get("framing"),
                   "items": [{"cand_id": items[i]["cand_id"], "path": items[i]["path"],
                              "frame_path": items[i].get("frame_path"), "box": items[i].get("box"),
                              "p": float(p_iv[k])} for k, i in enumerate(sel)]},
                  open(os.path.join(out, "parity.json"), "w"), indent=1)
        summ["state_sha256"] = sha
        log("  saved %d tensors -> %s" % (len(best_state), sp))
    json.dump(summ, open(os.path.join(out, "summary.json"), "w"), indent=1)
    log("  done in %.0fs  peak RSS %s GiB  peak GPU %s GiB" % (time.time() - T0, summ["peak_rss_gib"], peak_gpu))
    return 0


if __name__ == "__main__":
    sys.exit(main())
