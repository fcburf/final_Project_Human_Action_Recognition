import sys
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import p2_create_dataset as p2
from p3_train_mlp import ActionMLP, BATCH_SIZE, EPOCHS, LEARNING_RATE

OUT = ROOT / "results" / "feature_experiment"
OUT.mkdir(parents=True, exist_ok=True)
SEEDS = [0, 1, 2]
plt.rcParams["font.family"] = "Malgun Gothic"


def load_videos():
    class_dirs = sorted(p for p in p2.INPUT_DIR.iterdir() if p.is_dir())
    labels = {d.name: i for i, d in enumerate(class_dirs)}
    videos = []
    for d in class_dirs:
        for p in sorted(d.glob("*.npz")):
            seqs = p2.create_sequences(p2.load_raw_keypoints(p))
            X = np.asarray(seqs, np.float32).reshape(-1, p2.SEQ_LENGTH, 33, 3)
            videos.append(dict(cls=d.name, label=labels[d.name], vid=p.stem, X=X))
    return labels, videos


def folds(videos, labels):
    by_cls = {c: [v for v in videos if v["cls"] == c] for c in labels}
    k = min(len(v) for v in by_cls.values())
    out = []
    for i in range(k):
        val = set()
        for c, vs in by_cls.items():
            val.update(v["vid"] for j, v in enumerate(vs) if j % k == i)
        out.append(val)
    return out


def angle(a, b, c):
    v1, v2 = a - b, c - b
    cos = np.sum(v1 * v2, -1) / (np.linalg.norm(v1, axis=-1) * np.linalg.norm(v2, axis=-1) + 1e-8)
    return np.arccos(np.clip(cos, -1, 1)) / np.pi


def f_raw(X):
    return X.reshape(len(X), X.shape[1], -1)


def f_orient(X):
    hip = (X[:, :, 23] + X[:, :, 24]) / 2
    Xc = X - hip[:, :, None, :]
    d = (X[:, :, 24] - X[:, :, 23]).mean(1)
    theta = np.arctan2(d[:, 2], d[:, 0])
    c, s = np.cos(theta), np.sin(theta)
    R = np.zeros((len(X), 3, 3), np.float32)
    R[:, 0, 0], R[:, 0, 2], R[:, 1, 1], R[:, 2, 0], R[:, 2, 2] = c, s, 1, -s, c
    Xr = np.einsum("nij,ntkj->ntki", R, Xc)
    return Xr.reshape(len(X), X.shape[1], -1).astype(np.float32)


def f_angles(X):
    J = lambda i: X[:, :, i]
    hipw = np.linalg.norm(J(23) - J(24), axis=-1).mean(1, keepdims=True) + 1e-6
    feats = [
        angle(J(23), J(25), J(27)), angle(J(24), J(26), J(28)),
        angle(J(11), J(23), J(25)), angle(J(12), J(24), J(26)),
        angle(J(11), J(13), J(15)), angle(J(12), J(14), J(16)),
        angle(J(23), J(11), J(13)), angle(J(24), J(12), J(14)),
        angle(J(25), J(23), J(24)), angle(J(26), J(24), J(23)),
        np.linalg.norm(J(27) - J(28), axis=-1) / hipw / 4,
        np.linalg.norm(J(15) - J(16), axis=-1) / hipw / 8,
        (J(15)[..., 1] + J(16)[..., 1] - J(11)[..., 1] - J(12)[..., 1]) / 2 / hipw / 4,
        (J(25)[..., 1] - J(26)[..., 1]) / hipw / 2,
        (J(0)[..., 1] - (J(27)[..., 1] + J(28)[..., 1]) / 2) / hipw / 8,
    ]
    return np.stack(feats, -1).astype(np.float32)


def f_both(X):
    return np.concatenate([f_orient(X), f_angles(X)], -1)


CONDITIONS = {
    "A_baseline": ("A. 베이스라인 (원래 좌표)", f_raw),
    "B_orient": ("B. 방향 정규화 좌표", f_orient),
    "C_angles": ("C. 관절 각도 특징", f_angles),
    "D_both": ("D. B + C", f_both),
}


def train_eval(seed, Xtr, ytr, Xva, n_cls):
    torch.manual_seed(seed)
    model = ActionMLP(input_size=Xtr.shape[1] * Xtr.shape[2], num_classes=n_cls)
    opt = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    crit = nn.CrossEntropyLoss()
    loader = DataLoader(TensorDataset(torch.tensor(Xtr), torch.tensor(ytr)), batch_size=BATCH_SIZE, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    for _ in range(EPOCHS):
        model.train()
        for X, y in loader:
            opt.zero_grad(); crit(model(X), y).backward(); opt.step()
    model.eval()
    with torch.no_grad():
        return model(torch.tensor(Xva)).argmax(1).numpy()


def main():
    labels, videos = load_videos()
    names = list(labels)
    fold_sets = folds(videos, labels)
    print("videos:", len(videos), " folds:", len(fold_sets))
    results = {}
    for key, (title, fn) in CONDITIONS.items():
        feats = {v["vid"]: fn(v["X"]) for v in videos}
        accs, cm = [], np.zeros((len(names), len(names)), int)
        per_video = {v["vid"]: [] for v in videos}
        for fi, val in enumerate(fold_sets):
            tr = [v for v in videos if v["vid"] not in val]
            va = [v for v in videos if v["vid"] in val]
            Xtr = np.concatenate([feats[v["vid"]] for v in tr]); ytr = np.concatenate([[v["label"]] * len(v["X"]) for v in tr])
            Xva = np.concatenate([feats[v["vid"]] for v in va]); yva = np.concatenate([[v["label"]] * len(v["X"]) for v in va])
            vva = np.concatenate([[v["vid"]] * len(v["X"]) for v in va])
            for seed in SEEDS:
                pred = train_eval(seed, Xtr, ytr.astype(np.int64), Xva, len(names))
                accs.append(float((pred == yva).mean()))
                for t, p in zip(yva, pred):
                    cm[t, p] += 1
                for vid in np.unique(vva):
                    per_video[vid].append(float((pred[vva == vid] == yva[vva == vid]).mean()))
        accs = np.array(accs)
        per_cls = (cm.diagonal() / cm.sum(1)).tolist()
        results[key] = dict(title=title, mean=float(accs.mean()), std=float(accs.std()), runs=accs.tolist(),
                            per_class=dict(zip(names, per_cls)), confusion=cm.tolist(),
                            per_video={k: float(np.mean(v)) for k, v in per_video.items()},
                            input_shape=list(feats[videos[0]["vid"]].shape[1:]))
        print(f"{title:28s} acc={accs.mean():.3f} ± {accs.std():.3f}  per-class="
              + ", ".join(f"{n}:{a:.2f}" for n, a in zip(names, per_cls)), flush=True)

    json.dump(dict(labels=names, folds=[sorted(f) for f in fold_sets], seeds=SEEDS, results=results),
              open(OUT / "summary.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    plot(results, names)


def plot(results, names):
    keys = list(CONDITIONS)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw=dict(width_ratios=[1, 1.4]))
    ax = axes[0]
    means = [results[k]["mean"] for k in keys]; stds = [results[k]["std"] for k in keys]
    ax.bar(range(len(keys)), means, yerr=stds, capsize=4, color=["#9a9994", "#2a78d6", "#eb6834", "#1baf7a"])
    for i, m in enumerate(means):
        ax.text(i, m + stds[i] + 0.02, f"{m:.3f}", ha="center", fontsize=9)
    ax.set_xticks(range(len(keys)), [results[k]["title"].split(" (")[0] for k in keys], fontsize=8)
    ax.set_ylim(0, 1.1); ax.set_ylabel("검증 정확도 (6폴드 × 시드 3)")
    ax.set_title("입력 특징별 정확도 (평균 ± 표준편차)", loc="left")
    ax = axes[1]
    x = np.arange(len(names)); w = 0.2
    for i, k in enumerate(keys):
        ax.bar(x + (i - 1.5) * w, [results[k]["per_class"][n] for n in names], w, label=results[k]["title"],
               color=["#9a9994", "#2a78d6", "#eb6834", "#1baf7a"][i])
    ax.set_xticks(x, names); ax.set_ylim(0, 1.25); ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_ylabel("클래스별 정답률")
    ax.set_title("클래스별 정답률", loc="left"); ax.legend(frameon=False, fontsize=8, loc="upper center", ncol=4)
    plt.tight_layout(); plt.savefig(OUT / "feature_experiment.png", dpi=150)


if __name__ == "__main__":
    if "--plot-only" in sys.argv:
        s = json.load(open(OUT / "summary.json", encoding="utf-8"))
        plot(s["results"], s["labels"])
    else:
        main()
