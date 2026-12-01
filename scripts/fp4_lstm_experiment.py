import sys
import json
import time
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
import fp3_feature_experiment as E
from p3_train_mlp import BATCH_SIZE, EPOCHS, LEARNING_RATE

OUT = ROOT / "results" / "lstm_experiment"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams["font.family"] = "Malgun Gothic"


class ActionLSTM(nn.Module):
    def __init__(self, input_size=99, hidden=64, num_classes=3):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden, batch_first=True)
        self.head = nn.Linear(hidden, num_classes)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1])


def train_eval(seed, Xtr, ytr, Xva, n_cls):
    torch.manual_seed(seed)
    model = ActionLSTM(input_size=Xtr.shape[2], num_classes=n_cls)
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
    labels, videos = E.load_videos()
    names = list(labels)
    fold_sets = E.folds(videos, labels)
    feats = {v["vid"]: E.f_orient(v["X"]) for v in videos}
    accs, cm = [], np.zeros((len(names), len(names)), int)
    per_video = {v["vid"]: [] for v in videos}
    t0 = time.time()
    for fi, val in enumerate(fold_sets):
        tr = [v for v in videos if v["vid"] not in val]
        va = [v for v in videos if v["vid"] in val]
        Xtr = np.concatenate([feats[v["vid"]] for v in tr]); ytr = np.concatenate([[v["label"]] * len(v["X"]) for v in tr])
        Xva = np.concatenate([feats[v["vid"]] for v in va]); yva = np.concatenate([[v["label"]] * len(v["X"]) for v in va])
        vva = np.concatenate([[v["vid"]] * len(v["X"]) for v in va])
        for seed in E.SEEDS:
            pred = train_eval(seed, Xtr, ytr.astype(np.int64), Xva, len(names))
            accs.append(float((pred == yva).mean()))
            for t, p in zip(yva, pred):
                cm[t, p] += 1
            for vid in np.unique(vva):
                per_video[vid].append(float((pred[vva == vid] == yva[vva == vid]).mean()))
            print(f"fold {fi} seed {seed}: acc={accs[-1]:.3f}  ({time.time() - t0:.0f}s)", flush=True)
    accs = np.array(accs)
    res = dict(title="E. LSTM + 방향 정규화", mean=float(accs.mean()), std=float(accs.std()), runs=accs.tolist(),
               per_class=dict(zip(names, (cm.diagonal() / cm.sum(1)).tolist())), confusion=cm.tolist(),
               per_video={k: float(np.mean(v)) for k, v in per_video.items()})
    mlp = json.load(open(ROOT / "results" / "feature_experiment" / "summary.json", encoding="utf-8"))["results"]
    allres = {"A_baseline": mlp["A_baseline"], "B_orient": mlp["B_orient"], "E_lstm": res}
    json.dump(dict(labels=names, folds=[sorted(f) for f in fold_sets], seeds=E.SEEDS, results=allres,
                   train_seconds=round(time.time() - t0)), open(OUT / "summary.json", "w", encoding="utf-8"),
              indent=2, ensure_ascii=False)
    for k, r in allres.items():
        print(f"{r['title']:26s} acc={r['mean']:.3f} ± {r['std']:.3f}  "
              + ", ".join(f"{n}:{r['per_class'][n]:.2f}" for n in names))
    a, b, e = (np.array(allres[k]["runs"]) for k in ("A_baseline", "B_orient", "E_lstm"))
    print(f"LSTM vs MLP-A: diff {(e - a).mean():+.3f}, better {(e > a).sum()}/{len(a)}")
    print(f"LSTM vs MLP-B: diff {(e - b).mean():+.3f}, better {(e > b).sum()}/{len(b)}")
    plot(allres, names)


def plot(allres, names):
    keys = list(allres); cols = ["#9a9994", "#2a78d6", "#6250d6"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    ax = axes[0]
    m = [allres[k]["mean"] for k in keys]; s = [allres[k]["std"] for k in keys]
    ax.bar(range(3), m, yerr=s, capsize=4, color=cols)
    for i in range(3):
        ax.text(i, m[i] + s[i] + 0.02, f"{m[i]:.3f}", ha="center", fontsize=9)
    ax.set_xticks(range(3), ["MLP\n원래 좌표", "MLP\n방향 정규화", "LSTM\n방향 정규화"])
    ax.set_ylim(0, 1.1); ax.set_ylabel("검증 정확도 (6폴드 × 시드 3)"); ax.set_title("모델별 정확도", loc="left")
    ax = axes[1]
    x = np.arange(len(names)); w = 0.27
    for i, k in enumerate(keys):
        ax.bar(x + (i - 1) * w, [allres[k]["per_class"][n] for n in names], w, color=cols[i],
               label=["MLP 원래 좌표", "MLP 방향 정규화", "LSTM 방향 정규화"][i])
    ax.set_xticks(x, names); ax.set_ylim(0, 1.25); ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_ylabel("클래스별 정답률"); ax.set_title("클래스별 정답률", loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper center", ncol=3)
    plt.tight_layout(); plt.savefig(OUT / "lstm_experiment.png", dpi=150)


if __name__ == "__main__":
    main()
