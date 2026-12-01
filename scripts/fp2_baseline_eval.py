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

OUT = ROOT / "results" / "baseline_mlp"
OUT.mkdir(parents=True, exist_ok=True)
SEEDS = [0, 1, 2]
plt.rcParams["font.family"] = "Malgun Gothic"


def build_split(seed):
    rng = np.random.default_rng(seed)
    class_dirs = sorted(p for p in p2.INPUT_DIR.iterdir() if p.is_dir())
    labels = {d.name: i for i, d in enumerate(class_dirs)}
    data = {"train": [[], [], []], "val": [[], [], []]}
    val_videos = {}
    for d in class_dirs:
        paths = sorted(list(d.glob("*.npz")) + list(d.glob("*.npy")))
        tr, va = p2.split_video_paths(paths, rng)
        val_videos[d.name] = [p.stem for p in va]
        for split, ps in (("train", tr), ("val", va)):
            for p in ps:
                seqs = p2.create_sequences(p2.load_raw_keypoints(p))
                data[split][0].extend(seqs)
                data[split][1].extend([labels[d.name]] * len(seqs))
                data[split][2].extend([p.stem] * len(seqs))
    to = lambda s: (np.asarray(data[s][0], np.float32), np.asarray(data[s][1], np.int64), np.asarray(data[s][2]))
    return labels, val_videos, to("train"), to("val")


def train_eval(seed, Xtr, ytr, Xva, yva, n_cls):
    torch.manual_seed(seed)
    model = ActionMLP(num_classes=n_cls)
    opt = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    crit = nn.CrossEntropyLoss()
    loader = DataLoader(TensorDataset(torch.tensor(Xtr), torch.tensor(ytr)), batch_size=BATCH_SIZE, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    Xv = torch.tensor(Xva)
    hist = []
    for _ in range(EPOCHS):
        model.train()
        for X, y in loader:
            opt.zero_grad(); loss = crit(model(X), y); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            pred = model(Xv).argmax(1).numpy()
        hist.append(float((pred == yva).mean()))
    return pred, hist


def main():
    runs = []
    cm_total = None
    names = None
    for seed in SEEDS:
        labels, val_videos, (Xtr, ytr, _), (Xva, yva, vva) = build_split(seed)
        names = list(labels)
        pred, hist = train_eval(seed, Xtr, ytr, Xva, yva, len(labels))
        cm = np.zeros((len(names), len(names)), int)
        for t, p in zip(yva, pred):
            cm[t, p] += 1
        cm_total = cm if cm_total is None else cm_total + cm
        per_video = {v: round(float((pred[vva == v] == yva[vva == v]).mean()), 3) for v in np.unique(vva)}
        runs.append(dict(seed=seed, val_videos=val_videos, n_train=len(ytr), n_val=len(yva),
                         final_acc=hist[-1], best_acc=max(hist), best_epoch=int(np.argmax(hist)) + 1,
                         per_video_acc=per_video, history=hist))
        print(f"seed {seed}: final={hist[-1]:.3f} best={max(hist):.3f}@{np.argmax(hist) + 1}  val={val_videos}")
        print("   per-video:", per_video)

    finals = np.array([r["final_acc"] for r in runs]); bests = np.array([r["best_acc"] for r in runs])
    summary = dict(final_mean=float(finals.mean()), final_std=float(finals.std()),
                   best_mean=float(bests.mean()), best_std=float(bests.std()), labels=names,
                   confusion_matrix_sum=cm_total.tolist(), runs=runs)
    json.dump(summary, open(OUT / "summary.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(f"\nFinal-epoch val acc: {finals.mean():.3f} ± {finals.std():.3f}")
    print(f"Best-epoch  val acc: {bests.mean():.3f} ± {bests.std():.3f}")
    print("Confusion matrix (rows=true, cols=pred):", names); print(cm_total)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for r in runs:
        axes[0].plot(range(1, EPOCHS + 1), r["history"], label=f"seed {r['seed']}")
    axes[0].set_xlabel("epoch"); axes[0].set_ylabel("검증 정확도"); axes[0].set_ylim(0.5, 1.0)
    axes[0].set_title("베이스라인 MLP 검증 정확도", loc="left"); axes[0].legend(frameon=False)
    axes[0].grid(alpha=.3)
    cmn = cm_total / cm_total.sum(1, keepdims=True)
    axes[1].imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(names)):
        for j in range(len(names)):
            axes[1].text(j, i, f"{cmn[i, j]:.2f}\n({cm_total[i, j]})", ha="center", va="center",
                         color="white" if cmn[i, j] > .5 else "black", fontsize=9)
    axes[1].set_xticks(range(len(names)), names); axes[1].set_yticks(range(len(names)), names)
    axes[1].set_xlabel("예측"); axes[1].set_ylabel("정답"); axes[1].set_title("혼동행렬 (시드 3개 합)", loc="left")
    plt.tight_layout(); plt.savefig(OUT / "baseline_mlp.png", dpi=150)


if __name__ == "__main__":
    main()
