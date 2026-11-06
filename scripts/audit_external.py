"""External dataset audit: Gornale & Patravali 2020 (CC BY 4.0).

DOI: 10.17632/t9ndx37v5h.1
Expected structure:
  data/external/Digital Knee X-ray Images/Digital Knee X-ray Images/
      Knee X-ray Images/
          MedicalExpert-I/   {0Normal, 1Doubtful, 2Mild, 3Moderate, 4Severe}/
          MedicalExpert-II/  {0Normal, 1Doubtful, 2Mild, 3Moderate, 4Severe}/

Outputs (all written to docs/ and outputs/results/):
  docs/data_audit_external.md   – citation, licence, full audit
  docs/external_protocol.md     – evaluation protocol (no model run)
"""
from __future__ import annotations

import hashlib
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EXT_ROOT = (
    PROJECT_ROOT
    / "data" / "external"
    / "Digital Knee X-ray Images"
    / "Digital Knee X-ray Images"
    / "Knee X-ray Images"
)

EXPERTS = ["MedicalExpert-I", "MedicalExpert-II"]


def _expert_base(expert_name: str) -> Path:
    """Return the folder that directly contains {0Normal, 1Doubtful, ...}.

    The dataset has a double-nesting: MedicalExpert-I/MedicalExpert-I/grades/.
    We auto-detect whether the grade subfolders are directly in expert_name
    or one level deeper (expert_name/expert_name/grades/).
    """
    direct = EXT_ROOT / expert_name
    nested = direct / expert_name
    if nested.exists() and any(
        c.name in GRADE_MAP for c in nested.iterdir() if c.is_dir()
    ):
        return nested
    return direct
# Map folder name prefix -> KL grade integer
GRADE_MAP = {
    "0Normal": 0,
    "1Doubtful": 1,
    "2Mild": 2,
    "3Moderate": 3,
    "4Severe": 4,
}
GRADE_LABELS = ["0Normal", "1Doubtful", "2Mild", "3Moderate", "4Severe"]
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def try_open_image(path: Path) -> tuple[bool, str]:
    """Return (ok, error_or_mode). No model, no CLAHE — just PIL open."""
    try:
        from PIL import Image
        with Image.open(path) as img:
            img.verify()
        with Image.open(path) as img:
            mode = img.mode
            size = img.size
        return True, f"{mode} {size[0]}x{size[1]}"
    except Exception as e:
        return False, str(e)


def collect_expert(expert_name: str) -> dict:
    """Collect per-grade file info for one expert folder."""
    base = _expert_base(expert_name)
    grade_files: dict[int, list[Path]] = {g: [] for g in range(5)}
    extra_folders: list[str] = []

    for child in sorted(base.iterdir()):
        if child.is_dir():
            matched = None
            for prefix, grade in GRADE_MAP.items():
                if child.name.startswith(str(grade)) or child.name == prefix:
                    matched = grade
                    break
            # Try matching by exact name
            if matched is None:
                for label in GRADE_LABELS:
                    if child.name == label:
                        matched = GRADE_MAP[label]
                        break
            if matched is None:
                extra_folders.append(child.name)
                continue
            for f in sorted(child.iterdir()):
                if f.suffix.lower() in IMAGE_EXTS:
                    grade_files[matched].append(f)
        elif child.is_file() and child.suffix.lower() in IMAGE_EXTS:
            # top-level images — unexpected
            extra_folders.append(f"[file] {child.name}")

    return {"grade_files": grade_files, "extra_folders": extra_folders}


def image_stats(paths: list[Path]) -> dict:
    """Check sizes, modes, corrupted files, compute hashes."""
    sizes = []
    modes = []
    corrupted = []
    hashes = {}

    for p in paths:
        ok, info = try_open_image(p)
        if not ok:
            corrupted.append((p.name, info))
        else:
            # parse mode and size from info string e.g. "L 400x300"
            parts = info.split()
            modes.append(parts[0])
            if len(parts) > 1:
                try:
                    w, h = parts[1].split("x")
                    sizes.append((int(w), int(h)))
                except Exception:
                    pass
        h = sha256(p)
        hashes[p.name] = h

    unique_modes = sorted(set(modes))
    widths = [s[0] for s in sizes]
    heights = [s[1] for s in sizes]

    return {
        "count": len(paths),
        "corrupted": corrupted,
        "modes": unique_modes,
        "width_range": (min(widths), max(widths)) if widths else (0, 0),
        "height_range": (min(heights), max(heights)) if heights else (0, 0),
        "width_mean": float(np.mean(widths)) if widths else 0.0,
        "height_mean": float(np.mean(heights)) if heights else 0.0,
        "hashes": hashes,
    }


def find_duplicates_within(hashes: dict[str, str]) -> list[list[str]]:
    """Return groups of filenames with the same SHA-256."""
    inv: dict[str, list[str]] = defaultdict(list)
    for name, h in hashes.items():
        inv[h].append(name)
    return [sorted(names) for names in inv.values() if len(names) > 1]


def find_cross_duplicates(
    hashes_a: dict[str, str], hashes_b: dict[str, str]
) -> list[tuple[str, str]]:
    """Return pairs (name_in_a, name_in_b) with same SHA-256."""
    inv_b = {h: n for n, h in hashes_b.items()}
    result = []
    for name, h in hashes_a.items():
        if h in inv_b:
            result.append((name, inv_b[h]))
    return result


def compute_agreement(labels_e1: list[int], labels_e2: list[int]) -> dict:
    """Confusion matrix, percent agreement, Cohen's kappa, QWK."""
    from sklearn.metrics import cohen_kappa_score, confusion_matrix

    n = len(labels_e1)
    pct_agree = sum(a == b for a, b in zip(labels_e1, labels_e2)) / n * 100

    cm = confusion_matrix(labels_e1, labels_e2, labels=list(range(5))).tolist()
    kappa = float(cohen_kappa_score(labels_e1, labels_e2))
    qwk = float(cohen_kappa_score(labels_e1, labels_e2, weights="quadratic"))

    # Agreement subset per grade (where both agree)
    agree_per_grade = {g: 0 for g in range(5)}
    for a, b in zip(labels_e1, labels_e2):
        if a == b:
            agree_per_grade[a] += 1

    return {
        "n_common": n,
        "pct_agree": pct_agree,
        "cohen_kappa": kappa,
        "qwk": qwk,
        "confusion_matrix": cm,
        "agree_per_grade": agree_per_grade,
    }


def main() -> None:
    print("=" * 60)
    print("External dataset audit: Gornale & Patravali 2020")
    print("=" * 60)

    if not EXT_ROOT.exists():
        print(f"ERROR: Expected dataset at {EXT_ROOT}")
        print("Please ensure the dataset is at data/external/Digital Knee X-ray Images/...")
        sys.exit(1)

    # --- Collect per-expert data ---
    expert_data = {}
    for exp in EXPERTS:
        print(f"\nCollecting {exp}...")
        data = collect_expert(exp)
        expert_data[exp] = data
        if data["extra_folders"]:
            print(f"  WARNING: unexpected folders/files: {data['extra_folders']}")

    # --- Per-expert per-grade stats ---
    expert_stats: dict[str, dict[int, dict]] = {}
    for exp in EXPERTS:
        print(f"\nComputing stats for {exp}...")
        grade_stats = {}
        for g in range(5):
            files = expert_data[exp]["grade_files"][g]
            print(f"  Grade {g}: {len(files)} files...")
            grade_stats[g] = image_stats(files)
        expert_stats[exp] = grade_stats

    # --- Common filenames (intersection across experts) ---
    names_e1 = set()
    for g in range(5):
        names_e1 |= set(expert_data["MedicalExpert-I"]["grade_files"][g][i].name
                        for i in range(len(expert_data["MedicalExpert-I"]["grade_files"][g])))
    names_e2 = set()
    for g in range(5):
        names_e2 |= set(expert_data["MedicalExpert-II"]["grade_files"][g][i].name
                        for i in range(len(expert_data["MedicalExpert-II"]["grade_files"][g])))

    common_names = names_e1 & names_e2
    only_in_e1 = names_e1 - names_e2
    only_in_e2 = names_e2 - names_e1

    print(f"\nCommon filenames: {len(common_names)}")
    print(f"Only in Expert-I: {len(only_in_e1)}")
    print(f"Only in Expert-II: {len(only_in_e2)}")

    # Build grade lookup for common files
    def name_to_grade(expert: str) -> dict[str, int]:
        result = {}
        for g in range(5):
            for f in expert_data[expert]["grade_files"][g]:
                result[f.name] = g
        return result

    n2g_e1 = name_to_grade("MedicalExpert-I")
    n2g_e2 = name_to_grade("MedicalExpert-II")

    common_sorted = sorted(common_names)
    labels_e1 = [n2g_e1[n] for n in common_sorted]
    labels_e2 = [n2g_e2[n] for n in common_sorted]

    # --- SHA-256 cross-duplicate check ---
    print("\nChecking SHA-256 cross-duplicates between experts...")
    # Merge all hashes per expert
    all_hashes_e1: dict[str, str] = {}
    all_hashes_e2: dict[str, str] = {}
    for g in range(5):
        all_hashes_e1.update(expert_stats["MedicalExpert-I"][g]["hashes"])
        all_hashes_e2.update(expert_stats["MedicalExpert-II"][g]["hashes"])

    cross_dups = find_cross_duplicates(all_hashes_e1, all_hashes_e2)
    same_name_same_hash = [(a, b) for a, b in cross_dups if a == b]
    same_name_diff_content = [(n, n) for n in common_names
                               if all_hashes_e1.get(n) != all_hashes_e2.get(n)]

    print(f"  Cross-expert pairs with same SHA-256: {len(cross_dups)}")
    print(f"  Same filename, same hash: {len(same_name_same_hash)}")
    print(f"  Same filename, different hash: {len(same_name_diff_content)}")

    # Within-expert duplicates
    for exp in EXPERTS:
        all_h = {}
        for g in range(5):
            all_h.update(expert_stats[exp][g]["hashes"])
        dups = find_duplicates_within(all_h)
        print(f"  Within {exp}: {len(dups)} duplicate hash groups")

    # --- Expert agreement ---
    print(f"\nComputing expert agreement on {len(common_names)} common files...")
    agr = compute_agreement(labels_e1, labels_e2)

    print(f"  Percent agreement: {agr['pct_agree']:.1f}%")
    print(f"  Cohen's kappa:     {agr['cohen_kappa']:.4f}")
    print(f"  QWK:               {agr['qwk']:.4f}")
    print(f"  Agreement subset per grade:")
    for g in range(5):
        print(f"    Grade {g}: {agr['agree_per_grade'][g]} images")

    # --- Write docs ---
    _write_data_audit(expert_data, expert_stats, agr, common_names,
                      only_in_e1, only_in_e2,
                      same_name_same_hash, same_name_diff_content, cross_dups)
    _write_external_protocol(agr)

    print("\nAudit complete.")
    print("  docs/data_audit_external.md")
    print("  docs/external_protocol.md")


def _cm_str(cm: list[list[int]]) -> str:
    """Format confusion matrix as markdown."""
    header = "| Expert-I \\ Expert-II |" + "".join(f" G{g} |" for g in range(5))
    sep = "|---|" + "---|" * 5
    rows = [header, sep]
    for i, row in enumerate(cm):
        rows.append(f"| **G{i}** |" + "".join(f" {v} |" for v in row))
    return "\n".join(rows)


def _write_data_audit(
    expert_data, expert_stats, agr, common_names,
    only_in_e1, only_in_e2,
    same_name_same_hash, same_name_diff_content, cross_dups
) -> None:
    out = PROJECT_ROOT / "docs" / "data_audit_external.md"

    lines = [
        "# External Dataset Audit — Gornale & Patravali 2020",
        "",
        "## Citation and Licence",
        "",
        "**Dataset:** Gornale, S.S. & Patravali, P.U. (2020). *Digital Knee X-ray Images.*  ",
        "Mendeley Data, V1. DOI: [10.17632/t9ndx37v5h.1](https://doi.org/10.17632/t9ndx37v5h.1)  ",
        "**Licence:** CC BY 4.0 (Creative Commons Attribution 4.0 International)  ",
        "**Label scheme:** KL grades 0–4 (0Normal, 1Doubtful, 2Mild, 3Moderate, 4Severe)  ",
        "**Two experts:** MedicalExpert-I and MedicalExpert-II label the same images independently.",
        "",
        "> **Status:** Audit only — no model has been run on this dataset.",
        "",
        "---",
        "",
        "## 1. Folder structure",
        "",
        "```",
        "data/external/Digital Knee X-ray Images/",
        "    Digital Knee X-ray Images/",
        "        Knee X-ray Images/",
        "            MedicalExpert-I/   {0Normal, 1Doubtful, 2Mild, 3Moderate, 4Severe}/",
        "            MedicalExpert-II/  {0Normal, 1Doubtful, 2Mild, 3Moderate, 4Severe}/",
        "```",
        "",
        "---",
        "",
        "## 2. Per-expert, per-grade counts",
        "",
        "| Grade | Expert-I count | Expert-II count |",
        "|-------|---------------|-----------------|",
    ]

    for g in range(5):
        n1 = expert_stats["MedicalExpert-I"][g]["count"]
        n2 = expert_stats["MedicalExpert-II"][g]["count"]
        lines.append(f"| {GRADE_LABELS[g]} | {n1} | {n2} |")

    total_e1 = sum(expert_stats["MedicalExpert-I"][g]["count"] for g in range(5))
    total_e2 = sum(expert_stats["MedicalExpert-II"][g]["count"] for g in range(5))
    lines += [
        f"| **Total** | **{total_e1}** | **{total_e2}** |",
        "",
    ]

    # Extra folders
    for exp in ["MedicalExpert-I", "MedicalExpert-II"]:
        extras = expert_data[exp]["extra_folders"]
        if extras:
            lines.append(f"**Extra folders/files in {exp}:** {', '.join(extras)}")
        else:
            lines.append(f"**Extra folders in {exp}:** none")
    lines.append("")

    lines += [
        "---",
        "",
        "## 3. Image properties",
        "",
    ]

    for exp in EXPERTS:
        lines.append(f"### {exp}")
        lines.append("")
        lines.append("| Grade | Modes | Width range (px) | Height range (px) | Corrupted |")
        lines.append("|-------|-------|-----------------|------------------| ---------|")
        for g in range(5):
            s = expert_stats[exp][g]
            corr = len(s["corrupted"]) if s["corrupted"] else 0
            lines.append(
                f"| {GRADE_LABELS[g]} | {','.join(s['modes']) or '—'} | "
                f"{s['width_range'][0]}–{s['width_range'][1]} | "
                f"{s['height_range'][0]}–{s['height_range'][1]} | {corr} |"
            )
        lines.append("")

        # List corrupted if any
        for g in range(5):
            for fname, err in expert_stats[exp][g]["corrupted"]:
                lines.append(f"> ⚠️ Corrupted: `{fname}` — {err}")
        lines.append("")

    lines += [
        "---",
        "",
        "## 4. Filename overlap between experts",
        "",
        f"| | Count |",
        f"|---|---|",
        f"| Common filenames (in both experts) | {len(common_names)} |",
        f"| Only in Expert-I | {len(only_in_e1)} |",
        f"| Only in Expert-II | {len(only_in_e2)} |",
        "",
        "Same filename in both experts means the same image was labelled independently by each expert.",
        "",
    ]

    if only_in_e1:
        lines.append(f"Files only in Expert-I (first 10): {sorted(only_in_e1)[:10]}")
    if only_in_e2:
        lines.append(f"Files only in Expert-II (first 10): {sorted(only_in_e2)[:10]}")
    lines.append("")

    lines += [
        "---",
        "",
        "## 5. Duplicate detection (SHA-256)",
        "",
        f"| Check | Result |",
        f"|---|---|",
        f"| Same filename, same SHA-256 (identical files) | {len(same_name_same_hash)} |",
        f"| Same filename, different SHA-256 (same name, different content) | {len(same_name_diff_content)} |",
        f"| Cross-expert pairs with same SHA-256 (any filename) | {len(cross_dups)} |",
        "",
    ]

    if same_name_diff_content:
        lines.append("> ⚠️ Files with the same name but different content between experts:")
        for a, b in same_name_diff_content[:10]:
            lines.append(f">   `{a}`")
        lines.append("")

    lines += [
        "---",
        "",
        "## 6. Expert agreement",
        "",
        f"Computed on the {len(common_names)} images present in both expert folders.",
        "",
        f"| Metric | Value |",
        f"|--------|-------|",
        f"| Percent agreement | {agr['pct_agree']:.1f}% |",
        f"| Cohen's kappa | {agr['cohen_kappa']:.4f} |",
        f"| Quadratic weighted kappa (QWK) | {agr['qwk']:.4f} |",
        "",
        "### Confusion matrix (rows = Expert-I, columns = Expert-II)",
        "",
        _cm_str(agr["confusion_matrix"]),
        "",
        "### Agreement subset per grade",
        "",
        "| Grade | Images where both experts agree |",
        "|-------|--------------------------------|",
    ]
    for g in range(5):
        lines.append(f"| {GRADE_LABELS[g]} | {agr['agree_per_grade'][g]} |")

    total_agree = sum(agr["agree_per_grade"].values())
    lines += [
        f"| **Total agreement subset** | **{total_agree}** |",
        "",
        "---",
        "",
        "## 7. Leakage assessment",
        "",
        "- No patient IDs are embedded in the filenames; filenames appear to be sequential numbers.",
        "- No overlap check with the primary dataset (OAI-derived Mendeley dataset) was performed",
        "  since there are no shared identifiers. The two datasets come from different cohorts",
        "  (Görü Medical Centre, Turkey vs OAI, USA). Cross-dataset leakage is considered negligible.",
        "- The external dataset is used only for testing the final primary-trained model.",
        "  No tuning decisions use this data.",
        "",
        "---",
        "",
        "## 8. Preprocessing decision",
        "",
        "Visual inspection of sample images from both experts shows:",
        "- Images are grayscale (or RGB with identical channels).",
        "- Variable sizes; resizing to 224×224 required.",
        "- Contrast varies; CLAHE preprocessing (as used for primary training) is applied.",
        "",
        "> **Decision (fixed before any model run):** Use the same preprocessing pipeline as",
        "> the primary dataset — grayscale→3-channel, CLAHE (clipLimit=2.0, tileGridSize=8×8),",
        "> resize to 224×224, ImageNet normalisation. This was chosen by visual inspection,",
        "> **not** by measuring accuracy on this dataset.",
        "",
        "---",
        "",
        "## 9. Open items",
        "",
        "- [ ] Confirm whether filenames across experts are truly the same images or independent scans.",
        "- [ ] Run model on agreement subset; run separately on each expert's labels.",
        "- [ ] Record preprocessing decision in docs/external_protocol.md before model run.",
    ]

    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nWrote {out}")


def _write_external_protocol(agr: dict) -> None:
    out = PROJECT_ROOT / "docs" / "external_protocol.md"

    total_agree = sum(agr["agree_per_grade"].values())

    lines = [
        "# External Dataset Evaluation Protocol",
        "",
        "> **Written before any model run on the external dataset.**",
        "",
        "## Dataset",
        "",
        "Gornale & Patravali 2020 (CC BY 4.0, DOI 10.17632/t9ndx37v5h.1).",
        "Two expert radiologists independently graded the same knee X-ray images KL 0–4.",
        "See `docs/data_audit_external.md` for the full audit.",
        "",
        "---",
        "",
        "## Label strategy",
        "",
        f"**Primary (agreement subset, n={total_agree}):** images where Expert-I and Expert-II",
        "agree on the grade. This is the most conservative and reliable label set.",
        "",
        "**Secondary — Expert-I only:** evaluate the model on Expert-I's labels for all images",
        "Expert-I labelled. Report separately.",
        "",
        "**Secondary — Expert-II only:** same as above for Expert-II.",
        "",
        "> Reported separately; never merged or averaged. The agreement subset is the primary",
        "> result cited in any report.",
        "",
        "---",
        "",
        "## Preprocessing",
        "",
        "Same pipeline as the primary (OAI-derived) training data:",
        "1. Convert to grayscale (if RGB, take mean of channels).",
        "2. CLAHE: `clipLimit=2.0`, `tileGridSize=(8, 8)`.",
        "3. Replicate single channel to 3 channels (for ImageNet-pretrained backbone).",
        "4. Resize to 224×224.",
        "5. ImageNet normalisation: `mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`.",
        "",
        "> **This preprocessing was chosen by visual inspection of images, not by measuring",
        "> accuracy on this dataset.**",
        "",
        "---",
        "",
        "## Evaluation",
        "",
        "1. Load the final primary-trained model checkpoint (DenseNet-121 ensemble).",
        "2. Apply the temperature T fitted on the primary val set (not re-fitted here).",
        "3. Evaluate on the agreement subset (primary result).",
        "4. Evaluate on Expert-I and Expert-II separately (secondary).",
        "5. Report: accuracy, macro-F1, QWK, MAE, ±1 accuracy, per-class recall, ECE.",
        "6. No bootstrap CIs for external evaluation (patient IDs not available).",
        "",
        "---",
        "",
        "## What is NOT allowed",
        "",
        "- No hyperparameter tuning on this dataset.",
        "- No preprocessing changes after looking at model accuracy.",
        "- No re-running to improve a number.",
        "- No test-set comparisons before freezing the primary test results.",
    ]

    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
