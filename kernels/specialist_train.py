"""Sibling specialist trainer (PRI-16). One file, two kernels (triangle / claude5), same code.

Qwen3 LoRA sequence classifier over one sibling group, on passage text only, trained on the
PRI-12 licence-clean pool only (per-class cap + balanced weights). Scores every competition
train row (leak-free: no train row is ever seen in training) and the 5,402-row holdout panel.
Single XLA device (one v5e chip): 4B bf16 + LoRA fits and avoids multi-process host RAM blow-up.
Falls back to CPU for the smoke test (SMOKE=1, tiny random Qwen3, no downloads).

Group defaults to triangle; scripts/build_specialist_notebooks.py bakes the group into each kernel notebook; env GROUP overrides (CPU smoke).
"""
import glob, json, math, os, sys, time
from pathlib import Path

T0 = time.time()
GROUP = os.environ.get("GROUP") or "triangle"  # baked in per kernel folder
GROUPS = {
    "triangle": ["glm-5.3", "glm-5.3-flash", "claude-fable-5"],
    "claude5": ["claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5"],
}
LABELS = GROUPS[GROUP]
SMOKE = os.environ.get("SMOKE") == "1"
CFG = dict(
    group=GROUP, labels=LABELS, base="Qwen3-4B-Base", cap_per_class=int(os.environ.get("CAP", 3000)),
    max_len=int(os.environ.get("MAX_LEN", 384)), micro_bs=int(os.environ.get("MICRO_BS", 16)), accum=int(os.environ.get("ACCUM", 2)),
    epochs=float(os.environ.get("EPOCHS", 2)), lr=1e-4, head_lr=1e-3, lora_r=16, lora_alpha=32, lora_dropout=0.05,
    warmup=0.05, seed=0, dev_frac=0.05, max_train_s=float(os.environ.get("MAX_TRAIN_S", 75 * 60)),  # pilot cap 1.5 h
    score_bs=32,
)
OUT = Path(os.environ.get("OUT", "/kaggle/working"))
OUT.mkdir(parents=True, exist_ok=True)


LOGF = OUT / "train_log.txt"


def log(*a):
    line = f"[{time.time() - T0:7.0f}s] " + " ".join(str(x) for x in a)
    print(line, flush=True)
    with open(LOGF, "a") as fh:
        fh.write(line + "\n")


import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import torch_xla
    import torch_xla.core.xla_model as xm
    DEV = torch_xla.device() if hasattr(torch_xla, "device") else xm.xla_device()
    mark = torch_xla.sync if hasattr(torch_xla, "sync") else xm.mark_step
except Exception as e:  # CPU fallback (smoke); on TPU this line in the log means torch_xla is missing
    print("torch_xla unavailable, using CPU:", repr(e), flush=True)
    xm, mark = None, (lambda: None)
    DEV = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")  # single-GPU variant (T4) or CPU smoke
DEV_TYPE = getattr(DEV, "type", "xla")
DYN = DEV_TYPE != "xla"  # dynamic padding off the TPU path (fixed shapes there avoid recompiles)
DTYPE = torch.float16 if DEV_TYPE == "cuda" else torch.bfloat16  # T4 has no bf16
SCALER = torch.amp.GradScaler("cuda") if DEV_TYPE == "cuda" else None  # fp16 loss scaling for the fp32 LoRA params
log("device", DEV, "group", GROUP, "smoke", SMOKE)
torch.manual_seed(CFG["seed"]); np.random.seed(CFG["seed"])


# ---------------------------------------------------------------- data
def find(name, root="/kaggle/input"):
    hits = glob.glob(f"{root}/**/{name}", recursive=True)
    if not hits:
        raise FileNotFoundError(f"{name} not found under {root}")
    return hits[0]


def load_data():
    if SMOKE:
        rng = np.random.default_rng(0)
        mk = lambda n, pre: pd.DataFrame({"id": [f"{pre}{i}" for i in range(n)], "text": [f"passage {i} " * 8 for i in range(n)],
                                          "model": rng.choice(LABELS, n), "prompt_cluster": [f"c{i % 10}" for i in range(n)]})
        tr = mk(60, "t").assign(prompt_id="p")
        return mk(300, "p"), tr, mk(40, "h")
    pool = pd.read_parquet(find("pool_clean.parquet"))  # licence-clean fallback; pool_full is not used here
    panel = pd.read_parquet(find("holdout_panel.parquet"))
    train = pd.read_csv(find("train.csv"))
    assert not (set(pool["id"]) & set(train["id"])), "pool/train id overlap"
    return pool, train, panel


def class_weights(cnt):
    """Balanced inverse-frequency weights; a zero-count class gets a finite weight instead of inf/nan."""
    cnt = np.asarray(cnt, dtype=float)
    return cnt.sum() / (len(cnt) * np.maximum(cnt, 1.0))


def build(pool):
    d = pool[pool["model"].isin(LABELS)]
    parts = [g.sample(n=min(len(g), CFG["cap_per_class"]), random_state=CFG["seed"]) for _, g in d.groupby("model")]
    ds = pd.concat(parts).reset_index(drop=True)
    clusters = ds["prompt_cluster"].astype(str).unique()
    clusters = np.array(sorted(clusters)); np.random.default_rng(CFG["seed"]).shuffle(clusters)
    dev_c = set(clusters[: max(1, int(len(clusters) * CFG["dev_frac"]))])
    dev = ds["prompt_cluster"].astype(str).isin(dev_c)  # dev split by prompt cluster, no prompt shared
    ds["label"] = ds["model"].map({l: i for i, l in enumerate(LABELS)})
    cnt = np.bincount(ds.loc[~dev, "label"], minlength=len(LABELS)).astype(float)
    ds["weight"] = class_weights(cnt)[ds["label"].to_numpy()]
    return ds[~dev].reset_index(drop=True), ds[dev].reset_index(drop=True), cnt


# ---------------------------------------------------------------- model
class LoRALinear(nn.Module):
    def __init__(self, base, r, alpha, p):
        super().__init__()
        self.base, self.scale = base, alpha / r
        self.A = nn.Parameter(torch.randn(r, base.in_features, dtype=torch.float32) / math.sqrt(base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, dtype=torch.float32))
        self.drop = nn.Dropout(p)

    def forward(self, x):
        lo = F.linear(F.linear(self.drop(x).to(self.A.dtype), self.A), self.B) * self.scale
        return self.base(x) + lo.to(x.dtype)


def add_lora(model, r, alpha, p, targets=("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")):
    for name, mod in list(model.named_modules()):
        for cn, ch in list(mod.named_children()):
            if cn in targets and isinstance(ch, nn.Linear):
                setattr(mod, cn, LoRALinear(ch, r, alpha, p))
    for n, prm in model.named_parameters():
        prm.requires_grad = n.endswith(".A") or n.endswith(".B")


class Clf(nn.Module):
    def __init__(self, enc, hidden, k):
        super().__init__()
        self.enc, self.head = enc, nn.Linear(hidden, k).float()

    def forward(self, ids, mask):
        h = self.enc(input_ids=ids, attention_mask=mask).last_hidden_state
        last = mask.sum(1) - 1  # right padding: last real token
        h = h[torch.arange(h.size(0), device=h.device), last]
        return self.head(h.float())


def load_model():
    from transformers import AutoModel, AutoTokenizer, AutoConfig
    if SMOKE:
        from transformers import Qwen3Config, Qwen3Model
        cfg = Qwen3Config(vocab_size=500, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
                          num_key_value_heads=2, head_dim=16, max_position_embeddings=512)
        enc = Qwen3Model(cfg).to(torch.bfloat16)
        class Tok:  # byte-level stand-in, pad id 0
            def __call__(self, texts, max_length, truncation=True, padding=False):
                return {"input_ids": [[1 + (b % 400) for b in t.encode()][:max_length] for t in texts]}
        return enc, Tok(), cfg.hidden_size
    hits = glob.glob("/kaggle/input/**/4b-base/**/config.json", recursive=True) or glob.glob("/kaggle/input/**/config.json", recursive=True)
    path = os.path.dirname(hits[0])
    log("model path", path)
    tok = AutoTokenizer.from_pretrained(path)
    enc = AutoModel.from_pretrained(path, torch_dtype=DTYPE)
    return enc, tok, enc.config.hidden_size


def encode(tok, texts):
    ids = tok(list(texts), max_length=CFG["max_len"], truncation=True)["input_ids"]
    n, L = len(ids), CFG["max_len"]
    x = np.zeros((n, L), dtype=np.int64); m = np.zeros((n, L), dtype=np.int64)
    for i, s in enumerate(ids):
        x[i, : len(s)] = s; m[i, : len(s)] = 1
    return torch.from_numpy(x), torch.from_numpy(m)


@torch.no_grad()
def score(model, tok, texts):
    model.eval()
    x, m = encode(tok, texts)
    bs, out = CFG["score_bs"], []
    for i in range(0, len(x), bs):
        xb, mb = x[i:i + bs], m[i:i + bs]
        pad = bs - len(xb)
        if pad:  # fixed shape for XLA
            xb = torch.cat([xb, xb[:1].repeat(pad, 1)]); mb = torch.cat([mb, mb[:1].repeat(pad, 1)])
        if DYN:
            L = int(mb.sum(1).max()); xb, mb = xb[:, :L], mb[:, :L]
        lg = model(xb.to(DEV), mb.to(DEV))
        out.append(F.log_softmax(lg.float(), -1).cpu().numpy()[: bs - pad])
        mark()
    return np.concatenate(out)


def main():
    pool, train, panel = load_data()
    tr, dev, cnt = build(pool)
    log("train rows", len(tr), "per class", dict(zip(LABELS, cnt.astype(int))), "dev rows", len(dev))
    enc, tok, hidden = load_model()
    add_lora(enc, CFG["lora_r"], CFG["lora_alpha"], CFG["lora_dropout"])
    if not SMOKE:
        enc.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model = Clf(enc, hidden, len(LABELS)).to(DEV)
    for n, p in model.named_parameters():
        if n.endswith(".A") or n.endswith(".B"):
            p.data = p.data.float()
    lora = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("head")]
    opt = torch.optim.AdamW([{"params": lora, "lr": CFG["lr"]}, {"params": model.head.parameters(), "lr": CFG["head_lr"]}], weight_decay=0.0)
    X, M = encode(tok, tr["text"]); Y = torch.tensor(tr["label"].to_numpy()); W = torch.tensor(tr["weight"].to_numpy(), dtype=torch.float32)
    mb, acc = CFG["micro_bs"], CFG["accum"]
    steps = int(len(tr) * CFG["epochs"] / (mb * acc))
    log("optimizer steps", steps, "micro bs", mb, "accum", acc, "trainable", sum(p.numel() for p in lora))
    perm = torch.cat([torch.randperm(len(tr)) for _ in range(math.ceil(CFG["epochs"]) + 1)])
    pos, losses, stopped = 0, [], False
    T_TRAIN = time.time()
    (OUT / "metrics.json").write_text(json.dumps({"status": "training_started", "cfg": CFG, "steps_planned": steps}, indent=2, default=str))
    for step in range(steps):
        lr_f = min(1.0, (step + 1) / max(1, CFG["warmup"] * steps)) * 0.5 * (1 + math.cos(math.pi * step / steps))
        for g, base in zip(opt.param_groups, (CFG["lr"], CFG["head_lr"])):
            g["lr"] = base * lr_f
        model.train()
        tot = 0.0
        for _ in range(acc):
            idx = perm[pos:pos + mb]; pos += mb
            xb, mk = X[idx], M[idx]
            if DYN:
                L = int(mk.sum(1).max()); xb, mk = xb[:, :L], mk[:, :L]
            lg = model(xb.to(DEV), mk.to(DEV))
            loss = (F.cross_entropy(lg.float(), Y[idx].to(DEV), reduction="none") * W[idx].to(DEV)).mean() / acc
            (SCALER.scale(loss) if SCALER else loss).backward(); mark(); tot += loss.detach()
        if SCALER:
            SCALER.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(lora + list(model.head.parameters()), 1.0)
        if SCALER:
            SCALER.step(opt); SCALER.update()
        else:
            opt.step()
        opt.zero_grad(set_to_none=True); mark()
        losses.append(float(tot))  # sync once per step
        if len(losses) >= 20 and not np.isfinite(losses[-20:]).any():
            raise RuntimeError("loss not finite for 20 steps (fp16 overflow?)")
        if step % 10 == 0:
            log(f"step {step}/{steps} loss {np.mean(losses[-10:]):.4f} elapsed_train {time.time() - T_TRAIN:.0f}s")
        if time.time() - T0 > CFG["max_train_s"]:
            log("wall guard hit, stopping training at step", step); stopped = True; break
    torch.save({n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}, OUT / "adapter.pt")  # before scoring
    log("training done", f"{time.time() - T_TRAIN:.0f}s", "steps", step + 1, "sec/step", f"{(time.time() - T_TRAIN) / (step + 1):.2f}")
    # ---- scoring
    res = {"status": "complete", "cfg": CFG, "train_loop_s": time.time() - T_TRAIN, "steps_done": step + 1, "steps_planned": steps, "stopped_by_guard": stopped,
           "final_loss": float(np.mean(losses[-10:])), "train_s": time.time() - T0}
    lab = {l: i for i, l in enumerate(LABELS)}
    dl = score(model, tok, dev["text"]); res["dev_acc"] = float((dl.argmax(1) == dev["label"].to_numpy()).mean())
    log("dev acc", res["dev_acc"])
    ps = panel[panel["model"].isin(LABELS)].reset_index(drop=True)
    pl = score(model, tok, ps["text"]); yp = ps["model"].map(lab).to_numpy()
    res["panel_within_group_ba"] = float(np.mean([(pl.argmax(1)[yp == k] == k).mean() for k in range(len(LABELS)) if (yp == k).any()]))
    res["panel_rows"] = int(len(ps)); log("panel within-group BA", res["panel_within_group_ba"])
    t_sc = time.time(); sc = score(model, tok, train["text"]); res["score_train_rows_s"] = time.time() - t_sc
    sp = pd.DataFrame(sc, columns=["sp_" + l for l in LABELS]); sp.insert(0, "id", train["id"].astype(str).values)
    sp.to_parquet(OUT / "sp_scores_train.parquet", index=False)
    pd.DataFrame(pl, columns=["sp_" + l for l in LABELS]).assign(id=ps["id"].values, model=ps["model"].values).to_parquet(OUT / "sp_scores_panel.parquet", index=False)
    inb = train["model"].isin(LABELS)  # specialist alone on train rows of the group (informational)
    ytr = train.loc[inb, "model"].map(lab).to_numpy()
    res["train_within_group_ba_specialist_alone"] = float(np.mean([(sc[inb.to_numpy()].argmax(1)[ytr == k] == k).mean() for k in range(len(LABELS))]))
    res["score_s"] = time.time() - T0
    (OUT / "metrics.json").write_text(json.dumps(res, indent=2, default=str))
    log("done", json.dumps({k: v for k, v in res.items() if k != "cfg"}))


if __name__ == "__main__":
    try:
        main()
    except BaseException as e:  # leave a readable failure record for the close-out
        import traceback
        log("FAILED", repr(e)); log(traceback.format_exc())
        (OUT / "metrics.json").write_text(json.dumps({"status": "failed", "error": repr(e)}, indent=2))
        raise
