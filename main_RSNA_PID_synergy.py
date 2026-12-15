"""
Pairwise synergy between the CC and MLO views of the RSNA mammography set, with respect to
breast density and BI-RADS, estimated with the BATCH algorithm (Liang et al.).

For every target label Y (density, BI-RADS), independently:
  1. Train three frozen predictors on the training patients: p(y|x1) from CC, p(y|x2) from MLO and
     p(y|x1,x2) from both views. They are trained with plain cross-entropy and temperature-scaled on a
     held-out split, because the information terms below require calibrated probabilities
     (class-weighted focal loss deliberately distorts them).
  2. Ip = E_p[log p(y|x1,x2) / p(y)] on a test split that no model or estimator has seen.
  3. Learn q* = argmin Iq with two MLP estimators f1, f2 (A[i,j,y] = exp(<f1(x1_i)[y], f2(x2_j)[y]>)),
     Sinkhorn-Knopp projecting A onto the marginals p(x1,y) and p(x2,y) given by the unimodal models,
     and
       Iq = E_q[log q(x2|x1,y) p(y|x1) / (p(y) sum_y' q(x2|x1,y') p(y'|x1))].
  4. Synergy S = Ip - Iq on the test split, plotted for density and BI-RADS.

Run `python main_RSNA_PID_synergy.py --self_test` to validate the estimator on synthetic gates
with known PID values (XOR, AND, copy, unique) without touching the data or the GPU.
"""

import os
import json
import math
import argparse
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.autograd import Variable
from torch.optim.lr_scheduler import StepLR
from torch.utils.data import DataLoader, Subset

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TASKS = ("density", "BIRADS")
VIEWS = ("CC", "MLO")


class Logger(object):
    """
    Logger class that duplicates stdout messages to both the console and a log file.
    """
    def __init__(self, filename="log.txt"):
        self.terminal = sys.stdout  # Save the original standard output.
        self.log = open(filename, "a", encoding="utf-8")

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)

    def flush(self):
        self.terminal.flush()
        self.log.flush()


class FocalLoss(nn.Module):
    """
    Focal Loss module that down-weights well-classified examples to focus training on hard negatives.
    With gamma=0 and alpha=None it is plain (calibrated) cross-entropy.
    """
    def __init__(self, gamma=0, alpha=None, size_average=True):
        super(FocalLoss, self).__init__()
        self.gamma = gamma
        self.alpha = alpha
        if isinstance(alpha, list):
            self.alpha = torch.Tensor(alpha)
        self.size_average = size_average

    def forward(self, input, target):
        if input.dim() > 2:
            input = input.view(input.size(0), input.size(1), -1)
            input = input.transpose(1, 2)
            input = input.contiguous().view(-1, input.size(2))
        target = target.view(-1, 1)

        logpt = F.log_softmax(input, dim=1)
        logpt = logpt.gather(1, target)
        logpt = logpt.view(-1)
        pt = logpt.exp()

        if self.alpha is not None:
            if self.alpha.type() != input.data.type():
                self.alpha = self.alpha.type_as(input.data)
            at = self.alpha.gather(0, target.data.view(-1))
            logpt = logpt * Variable(at)

        loss = -1 * (1 - pt) ** self.gamma * logpt
        if self.size_average:
            return loss.mean()
        else:
            return loss.sum()


# --------------------------------------------------------------------------------------------
# BATCH estimator
# --------------------------------------------------------------------------------------------

class PairwiseEstimator(nn.Module):
    """
    f1, f2: shallow MLPs mapping a frozen unimodal feature to one embedding per class y, so that
    log A[i, j, y] = <f1(x1_i)[y], f2(x2_j)[y]> / sqrt(d).
    """
    def __init__(self, in_dim1, in_dim2, num_classes, emb_dim=64, hidden=256):
        super().__init__()
        self.num_classes, self.emb_dim = num_classes, emb_dim
        self.f1 = nn.Sequential(nn.Linear(in_dim1, hidden), nn.ReLU(), nn.Linear(hidden, num_classes * emb_dim))
        self.f2 = nn.Sequential(nn.Linear(in_dim2, hidden), nn.ReLU(), nn.Linear(hidden, num_classes * emb_dim))

    def forward(self, h1, h2):
        e1 = self.f1(h1).view(-1, self.num_classes, self.emb_dim)
        e2 = self.f2(h2).view(-1, self.num_classes, self.emb_dim)
        return torch.einsum("ikd,jkd->ijk", e1, e2) / math.sqrt(self.emb_dim)  # log A: [z, z, |Y|]


def sinkhorn_log(log_a, row_marg, col_marg, n_iter=50):
    """
    Sinkhorn-Knopp in the log domain, independently for every label y.

    Args:
        log_a: [z, z, K] log of the unnormalised A[i, j, y].
        row_marg: [z, K] target sum_j q(i, j, y) = q(x1_i, y).
        col_marg: [z, K] target sum_i q(i, j, y) = q(x2_j, y).
    Returns:
        [z, z, K] log q(i, j, y). Row marginals are exact; column marginals hold to Sinkhorn tolerance.
    """
    log_r, log_c = row_marg.log(), col_marg.log()
    u = torch.zeros_like(log_r)
    v = torch.zeros_like(log_c)
    for _ in range(n_iter):
        u = log_r - torch.logsumexp(log_a + v.unsqueeze(0), dim=1)
        v = log_c - torch.logsumexp(log_a + u.unsqueeze(1), dim=0)
    u = log_r - torch.logsumexp(log_a + v.unsqueeze(0), dim=1)
    return log_a + u.unsqueeze(1) + v.unsqueeze(0)


def batch_marginals(p1, p2):
    """
    Marginals q(x1_i, y) = p(y|x1_i)/z and q(x2_j, y) = p(y|x2_j)/z for a batch of z samples.
    The two unimodal models only agree on the label marginal approximately, so both are rescaled to the
    common per-label mass T_y (mean of the two) so that the transport problem is feasible.
    """
    z = p1.shape[0]
    row, col = p1 / z, p2 / z
    total = 0.5 * (row.sum(0) + col.sum(0))
    return row * (total / row.sum(0)), col * (total / col.sum(0))


def iq_per_class(log_q, log_py):
    """
    Iq contribution of each label: sum_{i,j} q(i,j,y) log( q(i,j,y) / (p(y) sum_y' q(i,j,y')) ).
    Because q(i,j,y) = q(x2_j|x1_i,y) p(y|x1_i) / z this equals the formula
    log q(x2|x1,y) p(y|x1) / (p(y) sum_y' q(x2|x1,y') p(y'|x1)) averaged under q.
    """
    q = log_q.exp()
    log_qij = torch.logsumexp(log_q, dim=2, keepdim=True)
    return (q * (log_q - log_qij - log_py.view(1, 1, -1))).sum(dim=(0, 1))


def batch_iq(est, h1, h2, p1, p2, log_py, n_iter=50):
    row, col = batch_marginals(p1, p2)
    log_q = sinkhorn_log(est(h1, h2), row, col, n_iter)
    return iq_per_class(log_q, log_py)


def iter_batches(n, z, generator):
    perm = torch.randperm(n, generator=generator)
    for start in range(0, n - z + 1, z):
        yield perm[start:start + z]


@torch.no_grad()
def evaluate_iq(est, data, log_py, z, repeats, seed, device):
    """Average Iq over `repeats` random partitions of `data` into batches of z. Returns (per-class, per-batch totals)."""
    est.eval()
    generator = torch.Generator().manual_seed(seed)
    per_class, totals = [], []
    for _ in range(repeats):
        for idx in iter_batches(len(data["h1"]), z, generator):
            idx = idx.to(device)
            c = batch_iq(est, data["h1"][idx], data["h2"][idx], data["p1"][idx], data["p2"][idx], log_py)
            per_class.append(c.cpu())
            totals.append(c.sum().item())
    return torch.stack(per_class).mean(0).numpy(), np.array(totals)


def fit_estimator(fit, val, log_py, z, epochs, lr, seed, device, emb_dim=64, hidden=256, eval_every=5, verbose=True):
    """Minimise Iq over f1, f2 with batch gradient descent; keep the epoch with the lowest validation Iq."""
    torch.manual_seed(seed)
    est = PairwiseEstimator(fit["h1"].shape[1], fit["h2"].shape[1], len(log_py), emb_dim, hidden).to(device)
    optimizer = optim.Adam(est.parameters(), lr=lr)
    generator = torch.Generator().manual_seed(seed)
    best, best_state = float("inf"), None
    for epoch in range(1, epochs + 1):
        est.train()
        losses = []
        for idx in iter_batches(len(fit["h1"]), z, generator):
            idx = idx.to(device)
            loss = batch_iq(est, fit["h1"][idx], fit["h2"][idx], fit["p1"][idx], fit["p2"][idx], log_py).sum()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        if epoch % eval_every == 0 or epoch == epochs:
            _, vals = evaluate_iq(est, val, log_py, z, repeats=3, seed=seed + 1, device=device)
            val_iq = float(vals.mean())
            if val_iq < best:
                best, best_state = val_iq, {k: v.detach().clone() for k, v in est.state_dict().items()}
            if verbose:
                print(f"  estimator epoch {epoch}: train Iq {np.mean(losses):.4f}  val Iq {val_iq:.4f} (best {best:.4f})")
    est.load_state_dict(best_state)
    return est, best


def bootstrap_ci(values, n_boot=1000, seed=0):
    rng = np.random.RandomState(seed)
    means = [values[rng.randint(0, len(values), len(values))].mean() for _ in range(n_boot)]
    return np.percentile(means, [2.5, 97.5])


def compute_synergy(train_py, fit, val, test, z, epochs, lr, seed, device, repeats=20, verbose=True):
    """
    Args (all dicts of tensors on `device`): fit/val/test with features h1, h2, unimodal probabilities p1, p2,
    and `logp_both[n, y]` = log p(y|x1,x2) plus integer `y`. train_py is the label prior p(y).
    Returns a dict with Ip, Iq, S (+ per-class contributions and a 95% interval).
    """
    log_py = train_py.clamp_min(1e-8).log()
    est, _ = fit_estimator(fit, val, log_py, z, epochs, lr, seed, device, verbose=verbose)

    K = len(log_py)
    ip_samples = (test["logp_both"].gather(1, test["y"].view(-1, 1)).squeeze(1) - log_py[test["y"]]).cpu().numpy()
    ip_class = np.array([ip_samples[(test["y"] == k).cpu().numpy()].sum() / len(ip_samples) for k in range(K)])
    iq_class, iq_batches = evaluate_iq(est, test, log_py, z, repeats, seed + 2, device)
    ip, iq = float(ip_samples.mean()), float(iq_class.sum())
    ip_lo, ip_hi = bootstrap_ci(ip_samples)
    # Ip and Iq vary independently (different sampling units), so their half-widths add in quadrature.
    iq_half = 1.96 * iq_batches.std(ddof=1) / math.sqrt(len(iq_batches)) if len(iq_batches) > 1 else float("nan")
    half = math.sqrt(((ip_hi - ip_lo) / 2) ** 2 + iq_half ** 2)
    return {
        "Ip": ip, "Iq": iq, "S": ip - iq, "S_ci95_halfwidth": half,
        "Ip_class": ip_class.tolist(), "Iq_class": iq_class.tolist(), "S_class": (ip_class - iq_class).tolist(),
    }


# --------------------------------------------------------------------------------------------
# Self test on synthetic gates with known PID values
# --------------------------------------------------------------------------------------------

def self_test():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ok = True

    # 1. Sinkhorn reaches the requested marginals; Iq equals the literal formula from the paper.
    z, K = 24, 3
    p1 = torch.softmax(torch.randn(z, K), 1).double()
    p2 = torch.softmax(torch.randn(z, K), 1).double()
    row, col = batch_marginals(p1, p2)
    log_q = sinkhorn_log(torch.randn(z, z, K).double(), row, col, 200)
    q = log_q.exp()
    err = max((q.sum(1) - row).abs().max().item(), (q.sum(0) - col).abs().max().item())
    print(f"[sinkhorn] max marginal error {err:.2e}")
    ok &= err < 1e-6
    p_y = torch.tensor([0.5, 0.3, 0.2]).double()
    qx2_x1y = q / q.sum(1, keepdim=True)  # q(x2_j | x1_i, y)
    p1 = row * z  # p(y|x1) after the rescaling to a common label mass done by batch_marginals
    inner = (qx2_x1y * p1.unsqueeze(1)).sum(2, keepdim=True)  # sum_y' q(x2|x1,y') p(y'|x1)
    literal = (q * torch.log(qx2_x1y * p1.unsqueeze(1) / (p_y.view(1, 1, -1) * inner))).sum()
    ours = iq_per_class(log_q, p_y.log()).sum()
    print(f"[formula] literal {literal.item():.8f} vs implementation {ours.item():.8f}")
    ok &= abs(literal.item() - ours.item()) < 1e-8

    # 2. Binary gates with uniform inputs; expected synergy S = Ip - Iq* from BROJA PID (nats).
    ln2 = math.log(2)
    gates = {
        "XOR (S = 1 bit)": (lambda a, b: a ^ b, ln2),
        "AND (S = 0.5 bit)": (lambda a, b: a & b, 0.5 * ln2),
        "copy y=x1=x2 (S = 0)": (lambda a, b: a, 0.0),
        "unique y=x1 (S = 0)": (lambda a, b: a, 0.0),
    }
    n = 6000
    for name, (gate, expected) in gates.items():
        x1 = torch.randint(0, 2, (n,))
        x2 = x1.clone() if name.startswith("copy") else torch.randint(0, 2, (n,))
        y = gate(x1, x2)
        grid = [(a, b) for a in (0, 1) for b in (0, 1)]
        onehot = lambda v: F.one_hot(v, 2).float()
        p_y1 = torch.stack([onehot(torch.tensor([gate(a, b) for b in (0, 1) if not name.startswith("copy") or a == b])).mean(0)
                            for a in (0, 1)])
        p_y2 = torch.stack([onehot(torch.tensor([gate(a, b) for a in (0, 1) if not name.startswith("copy") or a == b])).mean(0)
                            for b in (0, 1)])
        p1, p2 = p_y1[x1].clamp_min(1e-6), p_y2[x2].clamp_min(1e-6)
        eps = 1e-6
        p_both = (onehot(y) * (1 - 2 * eps) + eps)
        py = torch.bincount(y, minlength=2).float() / n
        split = [slice(0, 3000), slice(3000, 4000), slice(4000, n)]
        mk = lambda s: {k: v.to(device) for k, v in {"h1": onehot(x1[s]), "h2": onehot(x2[s]), "p1": p1[s], "p2": p2[s],
                        "logp_both": p_both[s].log(), "y": y[s]}.items()}
        res = compute_synergy(py.to(device), mk(split[0]), mk(split[1]), mk(split[2]), z=128, epochs=60, lr=3e-3,
                              seed=0, device=device, repeats=10, verbose=False)
        good = abs(res["S"] - expected) < 0.04
        ok &= good
        print(f"[{name}] Ip {res['Ip']:.4f}  Iq {res['Iq']:.4f}  S {res['S']:.4f}  expected {expected:.4f}  "
              f"{'PASS' if good else 'FAIL'}")
    print("SELF TEST", "PASSED" if ok else "FAILED")
    return ok


# --------------------------------------------------------------------------------------------
# Model training and feature extraction
# --------------------------------------------------------------------------------------------

def build_model(mode, num_classes, num_experts):
    from models.models_m4oe_RSNA_singletask import SoftMoEVisionTransformer_RSNA_singletask
    from models.models_m4oe_RSNA_singletask_unimodal import SoftMoEVisionTransformer_RSNA_singletask_unimodal
    cls = SoftMoEVisionTransformer_RSNA_singletask if mode == "both" else SoftMoEVisionTransformer_RSNA_singletask_unimodal
    model = cls(num_experts=num_experts, slots_per_expert=1, moe_layer_index=0, img_size=224, patch_size=16,
                num_classes_1=num_classes, embed_dim=768, depth=2, num_heads=8, mlp_ratio=4)
    model.set_grad_checkpointing(True)  # lower VRAM for the ViT-B + MoE blocks
    return model


def features(model, mode, CC, MLO):
    """Return (pre-logit feature, logits, tc_loss) for the given view(s)."""
    x = (CC, MLO) if mode == "both" else CC if mode == "CC" else MLO
    feats, tc_loss = model.forward_features(x)
    feat = model.forward_head_1(feats, pre_logits=True)
    return feat, model.head1(feat), tc_loss


@torch.no_grad()
def extract(model, mode, loader, task_index, device):
    model.eval()
    feats, logits, labels = [], [], []
    for (CC, MLO), ys, _ in loader:
        f, l, _ = features(model, mode, CC.to(device), MLO.to(device))
        feats.append(f.float().cpu())
        logits.append(l.float().cpu())
        labels.append(ys[task_index].long())
    return torch.cat(feats), torch.cat(logits), torch.cat(labels)


def train_classifier(model, mode, task_index, train_loader, val_loader, num_classes, epochs, lr, weight_decay, device):
    criterion = FocalLoss(gamma=0)  # plain cross-entropy -> calibrated probabilities
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = StepLR(optimizer, step_size=5, gamma=0.1)
    for epoch in range(epochs):
        model.train()
        running = 0.0
        for i, ((CC, MLO), ys, _) in enumerate(train_loader):
            label = ys[task_index].long().to(device)
            _, logits, tc_loss = features(model, mode, CC.to(device), MLO.to(device))
            loss = criterion(logits, label) + 0.05 * tc_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running += loss.item()
            if i % 50 == 49:
                print(f"    [{mode} epoch {epoch + 1}, batch {i + 1}/{len(train_loader)}] loss {running / 50:.3f}", flush=True)
                running = 0.0
        scheduler.step()
        _, logits, labels = extract(model, mode, val_loader, task_index, device)
        acc = (logits.argmax(1) == labels).float().mean().item()
        nll = F.cross_entropy(logits, labels).item()
        print(f"    [{mode}] epoch {epoch + 1}: held-out accuracy {100 * acc:.2f}%  NLL {nll:.4f}", flush=True)
    return model


def fit_temperature(logits, labels):
    """Single-parameter temperature scaling (minimises NLL) so that softmax(logits / T) is calibrated."""
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=100)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(logits / log_t.exp(), labels)
        loss.backward()
        return loss
    opt.step(closure)
    return log_t.exp().item()


def log_gpu_memory():
    allocated = torch.cuda.memory_allocated() / (1024**3)
    reserved = torch.cuda.memory_reserved() / (1024**3)
    peak = torch.cuda.max_memory_allocated() / (1024**3)
    print(f"Allocated: {allocated:.2f} GB | Reserved: {reserved:.2f} GB | Peak: {peak:.2f} GB", flush=True)


def plot_synergy(results, class_names, path):
    """Top row: square CC x MLO synergy grid per label. Bottom row: per-class contributions to S."""
    fig, axes = plt.subplots(2, len(results), figsize=(5.5 * len(results), 10))
    for col, (task, res) in enumerate(results.items()):
        grid = np.array([[np.nan, res["S"]], [res["S"], np.nan]])
        ax = axes[0, col]
        im = ax.imshow(np.ma.masked_invalid(grid), cmap="viridis", vmin=min(0.0, res["S"]), vmax=max(res["S"], 1e-6))
        ax.set_xticks([0, 1], VIEWS)
        ax.set_yticks([0, 1], VIEWS)
        for i, j in ((0, 1), (1, 0)):
            ax.text(j, i, f"{res['S']:.4f}\n±{res['S_ci95_halfwidth']:.4f}", ha="center", va="center",
                    color="white", fontsize=12)
        ax.set_title(f"Pairwise synergy S(CC, MLO -> {task})\nIp={res['Ip']:.4f}  Iq={res['Iq']:.4f} nats")
        fig.colorbar(im, ax=ax, fraction=0.046, label="nats")

        ax = axes[1, col]
        names = class_names[task]
        ax.bar(range(len(names)), res["S_class"], color="tab:blue")
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_xticks(range(len(names)), names)
        ax.set_xlabel(f"{task} class y")
        ax.set_ylabel("contribution to S (nats)")
        ax.set_title(f"Per-class synergy contributions ({task})")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"Saved plot: {path}")


def main():
    parser = argparse.ArgumentParser(description='RSNA CC/MLO pairwise synergy to density and BI-RADS (BATCH estimator)')
    parser.add_argument('--save_dir', type=str, default='/scratch/engin_root/engin1/noahgard/saved/',
                        help='Directory to save/reuse the frozen predictors')
    parser.add_argument('--data_dir', type=str, default='/scratch/engin_root/engin1/noahgard/rsna/', help='Directory containing the RSNA dataset')
    parser.add_argument('--out_dir', type=str, default='.', help='Where the plot and JSON results are written')
    parser.add_argument('--epochs', type=int, default=5, help='Epochs for each frozen predictor')
    parser.add_argument('--batch_size', type=int, default=16, help='Predictor batch size (kept low for VRAM)')
    parser.add_argument('--eval_batch_size', type=int, default=32, help='Feature extraction batch size')
    parser.add_argument('--num_workers', type=int, default=4, help='DataLoader workers')
    parser.add_argument('--seed', type=int, default=442, help='Random seed')
    parser.add_argument('--lr', type=float, default=5e-5, help='Predictor learning rate')
    parser.add_argument('--weight_decay', type=float, default=5e-5, help='Predictor weight decay')
    parser.add_argument('--num_experts', type=int, default=64, help='Number of MToE experts in the model')
    parser.add_argument('--est_batch_size', type=int, default=128, help='BATCH batch size z (A is z x z x |Y|)')
    parser.add_argument('--est_epochs', type=int, default=100, help='Epochs for the f1/f2 estimator')
    parser.add_argument('--est_lr', type=float, default=1e-3, help='Estimator learning rate')
    parser.add_argument('--retrain', action='store_true', help='Ignore saved predictor checkpoints')
    parser.add_argument('--self_test', action='store_true', help='Validate the estimator on synthetic gates and exit')
    args = parser.parse_args()

    if args.self_test:
        sys.exit(0 if self_test() else 1)

    sys.stdout = Logger(f"RSNA_PID_log_{args.lr}_{args.batch_size}_{args.seed}_{args.num_experts}.txt")
    save_path = os.path.join(args.save_dir, f"RSNA_PID_{args.batch_size}_{args.lr}_{args.seed}_{args.num_experts}")
    os.makedirs(save_path, exist_ok=True)
    os.makedirs(args.out_dir, exist_ok=True)

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if not torch.cuda.is_available():
        raise RuntimeError("RSNA training requires a CUDA device")
    device = torch.device('cuda')

    from datasetss.RSNA import RSNADataset
    dataset = RSNADataset(data_dir=args.data_dir)
    df = dataset.df

    # Patient-level split so that both breasts of a patient never straddle splits:
    # 60% train the predictors, 25% fit/calibrate/select the estimator, 15% for the final S.
    patients = np.random.RandomState(args.seed).permutation(df["patient_id"].unique())
    n = len(patients)
    groups = {"train": patients[:int(0.60 * n)], "est": patients[int(0.60 * n):int(0.85 * n)], "test": patients[int(0.85 * n):]}
    indices = {k: np.flatnonzero(df["patient_id"].isin(v).to_numpy()) for k, v in groups.items()}
    print({k: len(v) for k, v in indices.items()}, "samples per split")

    def loader(split, shuffle, batch_size):
        return DataLoader(Subset(dataset, indices[split]), batch_size=batch_size, shuffle=shuffle,
                          num_workers=args.num_workers, drop_last=shuffle, pin_memory=True)

    num_classes = (4, int(df["BIRADS"].max()) + 1)
    class_names = {"density": ["A", "B", "C", "D"], "BIRADS": [str(k) for k in range(num_classes[1])]}
    est_rows = np.arange(len(indices["est"]))
    est_perm = np.random.RandomState(args.seed + 1).permutation(est_rows)
    est_fit_rows = torch.as_tensor(np.sort(est_perm[:int(0.8 * len(est_perm))]))
    est_val_rows = torch.as_tensor(np.sort(est_perm[int(0.8 * len(est_perm)):]))

    results = {}
    for task_index, task in enumerate(TASKS):
        K = num_classes[task_index]
        print(f"\n{'=' * 20} {task} ({K} classes) {'=' * 20}")
        train_labels = torch.as_tensor(df[task].to_numpy()[indices["train"]])
        py = torch.bincount(train_labels, minlength=K).float() / len(train_labels)

        out = {}
        for mode in ("CC", "MLO", "both"):
            ckpt = os.path.join(save_path, f"{task}_{mode}.pt")
            torch.manual_seed(args.seed)
            model = build_model(mode, K, args.num_experts).to(device)
            if os.path.exists(ckpt) and not args.retrain:
                print(f"Loading {ckpt}")
                model.load_state_dict(torch.load(ckpt, map_location=device))
            else:
                print(f"Training {mode} predictor for {task}")
                train_classifier(model, mode, task_index, loader("train", True, args.batch_size),
                                 loader("est", False, args.eval_batch_size), K, args.epochs, args.lr,
                                 args.weight_decay, device)
                torch.save(model.state_dict(), ckpt)
            out[mode] = {s: extract(model, mode, loader(s, False, args.eval_batch_size), task_index, device)
                         for s in ("est", "test")}
            log_gpu_memory()
            del model
            torch.cuda.empty_cache()

        for s in ("est", "test"):
            assert torch.equal(out["CC"][s][2], out["MLO"][s][2]) and torch.equal(out["CC"][s][2], out["both"][s][2]), \
                "sample order differs between models"

        # Temperature-scale each frozen predictor on the estimator split.
        log_probs = {}
        for mode in out:
            T = fit_temperature(*out[mode]["est"][1:])
            log_probs[mode] = {s: F.log_softmax(out[mode][s][1] / T, 1) for s in ("est", "test")}
            test_labels = out[mode]["test"][2]
            acc = (log_probs[mode]["test"].argmax(1) == test_labels).float().mean().item()
            nll = F.nll_loss(log_probs[mode]["test"], test_labels).item()
            print(f"[{mode}] temperature {T:.3f}  test accuracy {100 * acc:.2f}%  test NLL {nll:.4f}")

        def pack(s, rows=None):
            data = {"h1": out["CC"][s][0], "h2": out["MLO"][s][0], "p1": log_probs["CC"][s].exp(),
                    "p2": log_probs["MLO"][s].exp(), "logp_both": log_probs["both"][s], "y": out["CC"][s][2]}
            if rows is not None:
                data = {k: v[rows] for k, v in data.items()}
            return {k: v.to(device) for k, v in data.items()}

        py_dev = py.to(device)
        res = compute_synergy(py_dev, pack("est", est_fit_rows), pack("est", est_val_rows), pack("test"),
                              args.est_batch_size, args.est_epochs, args.est_lr, args.seed, device)
        # Sanity values: unimodal informations must be non-negative and not exceed the multimodal one by much.
        test = pack("test")
        log_py = py_dev.clamp_min(1e-8).log()
        for name, lp in (("I(Y;CC)", torch.log(test["p1"].clamp_min(1e-12))), ("I(Y;MLO)", torch.log(test["p2"].clamp_min(1e-12)))):
            res[name] = float((lp.gather(1, test["y"].view(-1, 1)).squeeze(1) - log_py[test["y"]]).mean())
        results[task] = res
        print(f"\n{task}: Ip={res['Ip']:.4f}  Iq={res['Iq']:.4f}  S={res['S']:.4f} ± {res['S_ci95_halfwidth']:.4f} (95%) nats; "
              f"I(Y;CC)={res['I(Y;CC)']:.4f}  I(Y;MLO)={res['I(Y;MLO)']:.4f}")
        if res["Iq"] < max(res["I(Y;CC)"], res["I(Y;MLO)"]) - 0.02:
            print("  WARNING: Iq below a unimodal information; marginal constraints are not being met.")

    with open(os.path.join(args.out_dir, "rsna_pid_synergy_results.json"), "w") as file:
        json.dump(results, file, indent=2)
    plot_synergy(results, class_names, os.path.join(args.out_dir, "rsna_pid_synergy.png"))
    log_gpu_memory()


if __name__ == '__main__':
    main()
