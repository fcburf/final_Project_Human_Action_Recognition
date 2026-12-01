import sys
import json
import time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import fp3_feature_experiment as E
import fp4_lstm_experiment as L

OUT = ROOT / "results" / "mirror_experiment"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams["font.family"] = "Malgun Gothic"

PAIRS = [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16), (17, 18), (19, 20), (21, 22),
         (23, 24), (25, 26), (27, 28), (29, 30), (31, 32)]
SWAP = np.arange(33)
for a, b in PAIRS:
    SWAP[a], SWAP[b] = b, a


def mirror(X):
    M = X[:, :, SWAP].copy()
    M[..., 0] *= -1
    return M


def run(model_name, train_fn, videos, labels, fold_sets, augment):
    names = list(labels)
    feats = {v["vid"]: E.f_orient(v["X"]) for v in videos}
    feats_m = {v["vid"]: E.f_orient(mirror(v["X"])) for v in videos} if augment else None
    accs, cm = [], np.zeros((len(names), len(names)), int)
    per_video = {v["vid"]: [] for v in videos}
    for val in fold_sets:
        tr = [v for v in videos if v["vid"] not in val]
        va = [v for v in videos if v["vid"] in val]
        Xtr = [feats[v["vid"]] for v in tr]; ytr = [[v["label"]] * len(v["X"]) for v in tr]
        if augment:
            Xtr += [feats_m[v["vid"]] for v in tr]; ytr += [[v["label"]] * len(v["X"]) for v in tr]
        Xtr = np.concatenate(Xtr); ytr = np.concatenate(ytr).astype(np.int64)
        Xva = np.concatenate([feats[v["vid"]] for v in va]); yva = np.concatenate([[v["label"]] * len(v["X"]) for v in va])
        vva = np.concatenate([[v["vid"]] * len(v["X"]) for v in va])
        for seed in E.SEEDS:
            pred = train_fn(seed, Xtr, ytr, Xva, len(names))
            accs.append(float((pred == yva).mean()))
            for t, p in zip(yva, pred):
                cm[t, p] += 1
            for vid in np.unique(vva):
                per_video[vid].append(float((pred[vva == vid] == yva[vva == vid]).mean()))
    accs = np.array(accs)
    return dict(title=f"{model_name} + 좌우 반전", mean=float(accs.mean()), std=float(accs.std()), runs=accs.tolist(),
                per_class=dict(zip(names, (cm.diagonal() / cm.sum(1)).tolist())), confusion=cm.tolist(),
                per_video={k: float(np.mean(v)) for k, v in per_video.items()})


def main():
    labels, videos = E.load_videos()
    names = list(labels)
    fold_sets = E.folds(videos, labels)
    prev = json.load(open(ROOT / "results" / "lstm_experiment" / "summary.json", encoding="utf-8"))["results"]
    t0 = time.time()
    res = {"B_orient": prev["B_orient"], "E_lstm": prev["E_lstm"]}
    res["F_mlp_mirror"] = run("MLP", E.train_eval, videos, labels, fold_sets, True)
    print(f"MLP+mirror done ({time.time() - t0:.0f}s)", flush=True)
    res["G_lstm_mirror"] = run("LSTM", L.train_eval, videos, labels, fold_sets, True)
    print(f"LSTM+mirror done ({time.time() - t0:.0f}s)", flush=True)
    json.dump(dict(labels=names, folds=[sorted(f) for f in fold_sets], seeds=E.SEEDS, results=res,
                   train_seconds=round(time.time() - t0)), open(OUT / "summary.json", "w", encoding="utf-8"),
              indent=2, ensure_ascii=False)
    for k, r in res.items():
        print(f"{k:14s} acc={r['mean']:.3f} ± {r['std']:.3f}  " +
              ", ".join(f"{n}:{r['per_class'][n]:.2f}" for n in names))
    for base, aug in (("B_orient", "F_mlp_mirror"), ("E_lstm", "G_lstm_mirror")):
        a, b = np.array(res[base]["runs"]), np.array(res[aug]["runs"])
        print(f"{aug} vs {base}: diff {(b - a).mean():+.3f}, better {(b > a).sum()}/{len(a)}")
    plot(res, names)


def plot(res, names):
    keys = ["B_orient", "F_mlp_mirror", "E_lstm", "G_lstm_mirror"]
    lab = ["MLP", "MLP\n+좌우 반전", "LSTM", "LSTM\n+좌우 반전"]
    cols = ["#2a78d6", "#8fb8ea", "#6250d6", "#b1a8ef"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    ax = axes[0]
    m = [res[k]["mean"] for k in keys]; s = [res[k]["std"] for k in keys]
    ax.bar(range(4), m, yerr=s, capsize=4, color=cols)
    for i in range(4):
        ax.text(i, m[i] + s[i] + 0.02, f"{m[i]:.3f}", ha="center", fontsize=9)
    ax.set_xticks(range(4), lab); ax.set_ylim(0, 1.1)
    ax.set_ylabel("검증 정확도 (6폴드 × 시드 3)"); ax.set_title("좌우 반전 증강 효과 (입력: 방향 정규화)", loc="left")
    ax = axes[1]
    x = np.arange(len(names)); w = 0.2
    for i, k in enumerate(keys):
        ax.bar(x + (i - 1.5) * w, [res[k]["per_class"][n] for n in names], w, color=cols[i],
               label=lab[i].replace("\n", " "))
    ax.set_xticks(x, names); ax.set_ylim(0, 1.25); ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_ylabel("클래스별 정답률"); ax.set_title("클래스별 정답률", loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper center", ncol=4)
    plt.tight_layout(); plt.savefig(OUT / "mirror_experiment.png", dpi=150)


if __name__ == "__main__":
    main()
