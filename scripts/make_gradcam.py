"""Generate a Grad-CAM gallery for the three frozen DenseNet-121 models.

Stratified sample from the main TEST images (fixed seed), chosen by the prediction of
the 3-seed logit ensemble (average of raw logits, then the saved ensemble temperature):
  - for each KL grade 0-4: up to 3 correct + 3 incorrect predictions
  - plus up to 6 extra KL0-vs-KL1 mistakes (not already in the sample)

The SAME images are used for all three seeds. Each panel shows the original image, the
Grad-CAM overlay of seed 42 / 43 / 44 (each for that seed's own predicted class) and
calibrated probabilities (per-seed temperature from outputs/runs/<tag>/temperature.json;
ensemble temperature from outputs/results/ensemble_temperature.json).

A randomly initialised DenseNet-121 is run on a few images as a sanity check.

Heatmap quality numbers (reported for every heatmap):
  - share of CAM mass in the outer 10% border,
  - share of CAM mass on bright pixels (> 240/255, marker-like),
  - heatmaps dominated (> 50% of mass) by the border or by bright pixels.

Usage (project root, Windows PowerShell):
  $env:NO_ALBUMENTATIONS_UPDATE=1; $env:PYTHONUTF8=1; $env:PYTHONPATH="."
  .\\.venv\\Scripts\\python.exe scripts\\make_gradcam.py --quick --out-dir C:\\Users\\Public\\gradcam_quick
  .\\.venv\\Scripts\\python.exe scripts\\make_gradcam.py

Heatmaps are SUPPORTIVE visualisations only, not proof of diagnostic validity.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets import KneeOADataset, get_val_transforms  # noqa: E402
from src.explain import (  # noqa: E402
    border_mass_fraction,
    bright_marker_mass_fraction,
    generate_gradcam,
    is_heatmap_border_dominated,
    is_heatmap_marker_dominated,
    overlay_heatmap,
)
from src.models import create_model  # noqa: E402

# ---------------------------------------------------------------------------
# Constants (all declared before any result was seen)
# ---------------------------------------------------------------------------

SEEDS = [42, 43, 44]
RUN_TAGS = {s: f"densenet121_base_s{s}" for s in SEEDS}
ARCH = "densenet121"
N_PER_GRADE = 3          # correct and incorrect, each, per grade
N_KL01_EXTRA = 6
N_SANITY = 6
SAMPLE_SEED = 0
BORDER_FRAC = 0.1
DOMINATED_THRESHOLD = 0.5
BRIGHT_THRESHOLD = 240
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

RUNS_DIR = PROJECT_ROOT / "outputs" / "runs"
ENSEMBLE_TEMP_PATH = PROJECT_ROOT / "outputs" / "results" / "ensemble_temperature.json"
DEFAULT_OUT_DIR = PROJECT_ROOT / "outputs" / "figures" / "gradcam"


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_cfg(seed: int) -> dict:
    with open(RUNS_DIR / RUN_TAGS[seed] / "config.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_model(seed: int, device: torch.device) -> torch.nn.Module:
    """Load a frozen checkpoint in eval mode (architecture only; weights from best.pt)."""
    ckpt_path = RUNS_DIR / RUN_TAGS[seed] / "best.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    cfg = load_cfg(seed)
    cfg.setdefault("model", {})["pretrained"] = False
    model = create_model(cfg)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    return model


def load_temperatures() -> tuple[dict[int, float], float]:
    per_seed = {}
    for s in SEEDS:
        with open(RUNS_DIR / RUN_TAGS[s] / "temperature.json", encoding="utf-8") as f:
            per_seed[s] = float(json.load(f)["temperature"])
    with open(ENSEMBLE_TEMP_PATH, encoding="utf-8") as f:
        t_ens = float(json.load(f)["temperature"])
    return per_seed, t_ens


def softmax_np(logits: np.ndarray, temperature: float) -> np.ndarray:
    z = logits / temperature
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def tensor_to_uint8(tensor: torch.Tensor) -> np.ndarray:
    """De-normalise an ImageNet-normalised (3,H,W) tensor to uint8 RGB."""
    img = tensor.permute(1, 2, 0).numpy() * IMAGENET_STD + IMAGENET_MEAN
    return np.clip(img * 255.0 + 0.5, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Predictions
# ---------------------------------------------------------------------------

def collect_predictions(ds, models, device, indices, batch_size=64) -> list[dict]:
    """Raw logits of every seed for the requested test indices (eval mode, no grad)."""
    records: list[dict] = []
    for start in range(0, len(indices), batch_size):
        chunk = indices[start:start + batch_size]
        items = [ds[i] for i in chunk]
        batch = torch.stack([it["image"] for it in items]).to(device)
        logits = {}
        with torch.no_grad():
            for s, m in models.items():
                logits[s] = m(batch).float().cpu().numpy()
        for j, (i, it) in enumerate(zip(chunk, items)):
            records.append({
                "idx": int(i),
                "path": Path(it["path"]).relative_to(PROJECT_ROOT).as_posix()
                if Path(it["path"]).is_absolute() and PROJECT_ROOT in Path(it["path"]).parents
                else str(it["path"]),
                "true_grade": int(it["label"]),
                "logits": {s: logits[s][j] for s in SEEDS},
            })
    return records


def add_calibrated(records, per_seed_T, t_ens) -> None:
    """Add per-seed calibrated probabilities, ensemble probabilities and predictions."""
    for r in records:
        r["probs"] = {s: softmax_np(r["logits"][s], per_seed_T[s]) for s in SEEDS}
        r["preds"] = {s: int(np.argmax(r["logits"][s])) for s in SEEDS}
        avg = np.mean([r["logits"][s] for s in SEEDS], axis=0)  # raw-logit average
        r["ens_probs"] = softmax_np(avg, t_ens)
        r["ens_pred"] = int(np.argmax(avg))


def stratified_sample(records, rng, n_per_grade, n_kl01) -> dict[str, list[dict]]:
    correct, incorrect = [], []
    for g in range(5):
        c_pool = [r for r in records if r["true_grade"] == g and r["ens_pred"] == g]
        i_pool = [r for r in records if r["true_grade"] == g and r["ens_pred"] != g]
        rng.shuffle(c_pool)
        rng.shuffle(i_pool)
        correct.extend(c_pool[:n_per_grade])
        incorrect.extend(i_pool[:n_per_grade])
    chosen = {r["idx"] for r in correct + incorrect}
    kl01_pool = [r for r in records
                 if r["idx"] not in chosen
                 and r["true_grade"] in (0, 1) and r["ens_pred"] in (0, 1)
                 and r["true_grade"] != r["ens_pred"]]
    rng.shuffle(kl01_pool)
    kl01 = kl01_pool[:n_kl01]
    print(f"  Sampled: {len(correct)} correct, {len(incorrect)} incorrect, "
          f"{len(kl01)} extra KL0/KL1 mistakes")
    for g in range(5):
        print(f"    KL{g}: correct={sum(r['true_grade']==g for r in correct)} "
              f"incorrect={sum(r['true_grade']==g for r in incorrect)}")
    return {"correct": correct, "incorrect": incorrect, "kl01": kl01}


# ---------------------------------------------------------------------------
# Heatmap metrics and panels
# ---------------------------------------------------------------------------

def cam_metrics(cam: np.ndarray, img_gray: np.ndarray) -> dict:
    return {
        "border_mass": round(border_mass_fraction(cam, BORDER_FRAC), 4),
        "marker_mass": round(bright_marker_mass_fraction(cam, img_gray, BRIGHT_THRESHOLD), 4),
        "border_dominated": bool(is_heatmap_border_dominated(cam, BORDER_FRAC, DOMINATED_THRESHOLD)),
        "marker_dominated": bool(is_heatmap_marker_dominated(cam, img_gray, BRIGHT_THRESHOLD,
                                                             DOMINATED_THRESHOLD)),
    }


def make_panel(img_rgb, cams, rec, title, out_path) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.6))
    tg = rec["true_grade"]
    axes[0, 0].imshow(img_rgb)
    ec = "green" if rec["ens_pred"] == tg else "red"
    axes[0, 0].set_title(
        f"Original  |  true KL{tg}\nensemble pred KL{rec['ens_pred']} "
        f"(calibrated conf {rec['ens_probs'][rec['ens_pred']]:.2f})",
        fontsize=8, color=ec)
    axes[0, 0].axis("off")
    for k, s in enumerate(SEEDS):
        p = rec["preds"][s]
        axes[0, k + 1].imshow(overlay_heatmap(img_rgb, cams[s]))
        axes[0, k + 1].set_title(
            f"Seed {s}: pred KL{p} (conf {rec['probs'][s][p]:.2f})\nCAM for KL{p}",
            fontsize=8, color="green" if p == tg else "red")
        axes[0, k + 1].axis("off")

    def bars(ax, prob, pred, name):
        b = ax.bar(range(5), prob, color="lightsteelblue")
        b[tg].set_edgecolor("navy"); b[tg].set_linewidth(2.5)
        b[pred].set_color("green" if pred == tg else "red")
        ax.set_xticks(range(5)); ax.set_xticklabels([f"KL{g}" for g in range(5)], fontsize=7)
        ax.set_ylim(0, 1); ax.tick_params(axis="y", labelsize=7)
        ax.set_title(name, fontsize=8)

    bars(axes[1, 0], rec["ens_probs"], rec["ens_pred"], "3-seed ensemble (calibrated)")
    for k, s in enumerate(SEEDS):
        bars(axes[1, k + 1], rec["probs"][s], rec["preds"][s], f"Seed {s} (calibrated)")
    fig.suptitle(title + "\nResearch prototype, not a diagnostic tool. Heatmaps are supportive, "
                 "not proof of diagnostic validity. (navy outline = true grade)",
                 fontsize=9, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=110)
    plt.close(fig)


def run_panels(ds, models, device, records, subset, out_dir) -> list[dict]:
    out = []
    for r in records:
        tensor = ds[r["idx"]]["image"]
        img_rgb = tensor_to_uint8(tensor)
        img_gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
        cams = {s: generate_gradcam(models[s], tensor, target_class=None, device=device,
                                    model_name=ARCH) for s in SEEDS}
        ok = r["ens_pred"] == r["true_grade"]
        fname = f"true_KL{r['true_grade']}_pred_KL{r['ens_pred']}_{'correct' if ok else 'incorrect'}_{r['idx']}.png"
        make_panel(img_rgb, cams, r,
                   f"{subset}: true KL{r['true_grade']}, ensemble predicted KL{r['ens_pred']} "
                   f"({'correct' if ok else 'INCORRECT'})", out_dir / subset / fname)
        out.append({
            "idx": r["idx"], "path": r["path"], "subset": subset, "file": f"{subset}/{fname}",
            "true_grade": r["true_grade"], "ensemble_pred": r["ens_pred"],
            "ensemble_confidence": round(float(r["ens_probs"][r["ens_pred"]]), 4),
            "bright_pixel_area_frac": round(float((img_gray > BRIGHT_THRESHOLD).mean()), 4),
            "per_seed": {str(s): {"pred": r["preds"][s],
                                  "confidence": round(float(r["probs"][s][r["preds"][s]]), 4),
                                  **cam_metrics(cams[s], img_gray)} for s in SEEDS},
        })
    print(f"  [OK] {subset}: {len(records)} panels -> {(out_dir / subset)}")
    return out


def run_sanity_check(ds, device, rng, out_dir, n) -> list[dict]:
    """Randomly initialised (untrained) DenseNet-121 on a few test images."""
    cfg = load_cfg(42)
    cfg.setdefault("model", {})["pretrained"] = False
    torch.manual_seed(SAMPLE_SEED)
    model = create_model(cfg).to(device).eval()
    idxs = rng.choice(len(ds), size=n, replace=False).tolist()
    fig, axes = plt.subplots(2, n, figsize=(n * 2.5, 5.4), squeeze=False)
    rows = []
    for col, idx in enumerate(idxs):
        tensor = ds[idx]["image"]
        img_rgb = tensor_to_uint8(tensor)
        img_gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
        cam = generate_gradcam(model, tensor, target_class=None, device=device, model_name=ARCH)
        axes[0, col].imshow(img_rgb); axes[0, col].axis("off")
        axes[0, col].set_title(f"test idx {idx}", fontsize=7)
        axes[1, col].imshow(overlay_heatmap(img_rgb, cam)); axes[1, col].axis("off")
        axes[1, col].set_title("random model", fontsize=7, color="grey")
        rows.append({"idx": idx, **cam_metrics(cam, img_gray)})
    fig.suptitle("Sanity check: randomly initialised DenseNet-121 (untrained)\n"
                 "Heatmaps are supportive, not proof of diagnostic validity", fontsize=8,
                 fontweight="bold")
    fig.tight_layout()
    (out_dir / "sanity").mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "sanity" / "random_model_gradcam.png", dpi=110)
    plt.close(fig)
    print(f"  [OK] sanity check: {n} images")
    return rows


def aggregate(per_image: list[dict]) -> dict:
    b, m, bd, md = [], [], 0, 0
    for r in per_image:
        for s in SEEDS:
            x = r["per_seed"][str(s)]
            b.append(x["border_mass"]); m.append(x["marker_mass"])
            bd += x["border_dominated"]; md += x["marker_dominated"]
    n = len(b)
    sd = lambda v: round(float(np.std(v, ddof=1)), 4) if len(v) > 1 else 0.0  # noqa: E731
    return {
        "n_heatmaps": n,
        "border_mass_mean": round(float(np.mean(b)), 4), "border_mass_std": sd(b),
        "border_mass_max": round(float(np.max(b)), 4),
        "marker_mass_mean": round(float(np.mean(m)), 4), "marker_mass_std": sd(m),
        "marker_mass_max": round(float(np.max(m)), 4),
        "n_border_dominated": int(bd), "n_marker_dominated": int(md),
    }


def border_area_fraction(size: int = 224) -> float:
    z = np.zeros((size, size), dtype=np.float32) + 1.0
    return round(border_mass_fraction(z, BORDER_FRAC), 4)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="auto", help="cpu, cuda or auto")
    ap.add_argument("--quick", action="store_true",
                    help="small smoke run: every 10th test image, 1 correct + 1 incorrect per grade, "
                         "1 extra KL0/KL1 mistake, 2 sanity images")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    args = ap.parse_args()

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available())
                          else ("cpu" if args.device == "auto" else args.device))
    out_dir = Path(args.out_dir)
    rng = np.random.default_rng(SAMPLE_SEED)
    n_pg, n_kl01, n_san = (1, 1, 2) if args.quick else (N_PER_GRADE, N_KL01_EXTRA, N_SANITY)

    print(f"Grad-CAM gallery | seeds {SEEDS} | device {device} | quick={args.quick} | out {out_dir}")
    models = {s: load_model(s, device) for s in SEEDS}
    assert all(not m.training for m in models.values()), "models must be in eval mode"
    per_seed_T, t_ens = load_temperatures()
    print(f"  temperatures: per-seed {per_seed_T}, ensemble {t_ens:.4f}")

    cfg = load_cfg(42)
    test_ds = KneeOADataset(root_dir=PROJECT_ROOT / cfg["data"]["test_dir"],
                            transform=get_val_transforms(cfg),
                            use_clahe=cfg.get("preprocessing", {}).get("use_clahe", False))
    print(f"  test images: {len(test_ds)}")
    indices = list(range(0, len(test_ds), 10)) if args.quick else list(range(len(test_ds)))

    print("[1] Inference (eval mode, no grad) ...")
    records = collect_predictions(test_ds, models, device, indices)
    add_calibrated(records, per_seed_T, t_ens)
    acc = {s: float(np.mean([r["preds"][s] == r["true_grade"] for r in records])) for s in SEEDS}
    acc_ens = float(np.mean([r["ens_pred"] == r["true_grade"] for r in records]))
    print(f"  accuracy on the {len(records)} images used: seeds "
          f"{ {s: round(a, 4) for s, a in acc.items()} }, ensemble {acc_ens:.4f}")

    print("[2] Stratified sampling (seed 0) ...")
    sampled = stratified_sample(records, rng, n_pg, n_kl01)

    print("[3] Grad-CAM panels ...")
    per_image = []
    per_image += run_panels(test_ds, models, device, sampled["correct"] + sampled["incorrect"],
                            "stratified", out_dir)
    per_image += run_panels(test_ds, models, device, sampled["kl01"], "kl01", out_dir)

    print("[4] Sanity check ...")
    sanity = run_sanity_check(test_ds, device, np.random.default_rng(SAMPLE_SEED + 1), out_dir, n_san)

    stats = {
        "note": "Research prototype. Heatmaps are supportive, not proof of diagnostic validity.",
        "quick_mode": bool(args.quick),
        "device": str(device),
        "target_layer": "features.norm5 (final 1024x7x7 feature map before global pooling)",
        "cam_class": "each seed's own predicted class (argmax of logits)",
        "sampling": {"seed": SAMPLE_SEED, "predictions_used": "3-seed logit ensemble",
                     "n_images_scored": len(records),
                     "n_correct": len(sampled["correct"]), "n_incorrect": len(sampled["incorrect"]),
                     "n_kl01_extra": len(sampled["kl01"])},
        "check_accuracy_on_scored_images": {"per_seed": acc, "ensemble": acc_ens},
        "temperatures": {"per_seed": per_seed_T, "ensemble": t_ens},
        "thresholds": {"border_frac": BORDER_FRAC, "dominated_mass": DOMINATED_THRESHOLD,
                       "bright_pixel": BRIGHT_THRESHOLD},
        "border_area_fraction_of_image": border_area_fraction(),
        "bright_pixel_area_fraction_mean_over_sampled_images":
            round(float(np.mean([r["bright_pixel_area_frac"] for r in per_image])), 4),
        "trained_models": aggregate(per_image),
        "random_model_sanity": {
            "n_images": len(sanity),
            "border_mass_mean": round(float(np.mean([x["border_mass"] for x in sanity])), 4),
            "marker_mass_mean": round(float(np.mean([x["marker_mass"] for x in sanity])), 4),
            "n_border_dominated": int(sum(x["border_dominated"] for x in sanity)),
            "n_marker_dominated": int(sum(x["marker_dominated"] for x in sanity)),
            "per_image": sanity},
        "per_image": per_image,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "summary_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    t = stats["trained_models"]
    print("\n=== Heatmap statistics (trained models) ===")
    print(f"  heatmaps scored: {t['n_heatmaps']}")
    print(f"  border mass (outer 10%): mean {t['border_mass_mean']} +- {t['border_mass_std']}, "
          f"max {t['border_mass_max']}  (area of border = {stats['border_area_fraction_of_image']})")
    print(f"  bright-pixel (>240) mass: mean {t['marker_mass_mean']} +- {t['marker_mass_std']}, "
          f"max {t['marker_mass_max']}  (bright area = "
          f"{stats['bright_pixel_area_fraction_mean_over_sampled_images']})")
    print(f"  border-dominated: {t['n_border_dominated']}/{t['n_heatmaps']}; "
          f"marker-dominated: {t['n_marker_dominated']}/{t['n_heatmaps']}")
    r = stats["random_model_sanity"]
    print(f"  random model: border mass mean {r['border_mass_mean']}, marker mass mean "
          f"{r['marker_mass_mean']}, border-dominated {r['n_border_dominated']}/{r['n_images']}")
    print(f"  saved: {out_dir / 'summary_stats.json'}")


if __name__ == "__main__":
    main()
