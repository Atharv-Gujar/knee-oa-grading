#!/usr/bin/env python3
"""
audit_external_v6.py
Protocol v6 — CPU only, no model.

Item 1: Group by EXACT pixel identity after fixed 8-bit conversion.
        Report entries, distinct radiographs, within-expert duplicates,
        within-expert exact conflicts.
Item 2: Conflict classification → primary set.
Item 3: Near-duplicate threshold justification (SA-3 basis).
        Histogram of best correlation vs DIFFERENT radiographs + SSIM.
        Grade-2 near-duplicate group.
        Split 33 v5 conflicting CL-groups into exact vs near-duplicate conflicts.
"""
import hashlib, json, collections, itertools, time
import pathlib
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# optional SSIM — graceful fallback
try:
    from skimage.metrics import structural_similarity as ssim_fn
    HAS_SSIM = True
except ImportError:
    HAS_SSIM = False
    print("skimage not available — SSIM will be skipped")

OUT = pathlib.Path("outputs/figures/external_audit_v6")
OUT.mkdir(parents=True, exist_ok=True)

GRADE_DIRS = {0: "0Normal", 1: "1Doubtful", 2: "2Mild", 3: "3Moderate", 4: "4Severe"}
ROOT_E1 = pathlib.Path(
    "data/external/Digital Knee X-ray Images/"
    "Digital Knee X-ray Images/Knee X-ray Images/"
    "MedicalExpert-I/MedicalExpert-I")
ROOT_E2 = pathlib.Path(
    "data/external/Digital Knee X-ray Images/"
    "Digital Knee X-ray Images/Knee X-ray Images/"
    "MedicalExpert-II/MedicalExpert-II")

# ── helpers ──────────────────────────────────────────────────────────────────

def to_uint8_gray(path: pathlib.Path) -> np.ndarray:
    """Fixed 8-bit grayscale conversion (pre-declared rule)."""
    img = Image.open(path)
    if img.mode == "I;16":
        raw = np.frombuffer(img.tobytes(), dtype=np.uint16).reshape(
            img.size[1], img.size[0])
        p1 = float(np.percentile(raw, 1))
        p99 = float(np.percentile(raw, 99))
        if p99 > p1:
            arr = np.clip(raw.astype(np.float32), p1, p99)
            arr = ((arr - p1) / (p99 - p1) * 255).astype(np.uint8)
        else:
            arr = np.zeros((img.size[1], img.size[0]), dtype=np.uint8)
        return arr
    elif img.mode == "RGB":
        arr = np.array(img, dtype=np.float32)
        return arr.mean(axis=2).astype(np.uint8)
    else:
        return np.array(img.convert("L"), dtype=np.uint8)


def content_sha256(arr: np.ndarray) -> str:
    return hashlib.sha256(arr.tobytes()).hexdigest()


def norm_corr_flat(a: np.ndarray, b: np.ndarray) -> float:
    fa = a.astype(np.float32).flatten()
    fb = b.astype(np.float32).flatten()
    fa -= fa.mean(); fb -= fb.mean()
    na, nb = np.linalg.norm(fa), np.linalg.norm(fb)
    if na == 0 or nb == 0:
        return 1.0 if (na == 0 and nb == 0) else 0.0
    return float(np.dot(fa, fb) / (na * nb))


# ── Load all 3 300 images ────────────────────────────────────────────────────
print("=" * 65)
print("Loading all 3300 images and computing content SHA256 ...")
t0 = time.time()
entries = []   # one per file: expert, grade, fname, path, content_sha, arr
for expert, root in [(1, ROOT_E1), (2, ROOT_E2)]:
    for grade, dname in GRADE_DIRS.items():
        folder = root / dname
        for p in sorted(folder.glob("*.png")):
            arr = to_uint8_gray(p)
            csha = content_sha256(arr)
            entries.append({
                "expert": expert, "grade": grade,
                "fname": p.name, "path": p,
                "csha": csha, "size": arr.shape,
            })

N_entries = len(entries)
print(f"  {N_entries} entries loaded in {time.time()-t0:.1f}s")

# ═══════════════════════════════════════════════════════════════════════════
# ITEM 1 — Group by content SHA256
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "═" * 65)
print("ITEM 1: Grouping by content SHA256 (exact pixel identity)")

sha_to_entries = collections.defaultdict(list)
for e in entries:
    sha_to_entries[e["csha"]].append(e)

distinct_shas = list(sha_to_entries.keys())
N_distinct = len(distinct_shas)
print(f"\n  Total entries:          {N_entries}")
print(f"  Distinct radiographs:   {N_distinct}")

# Within-expert duplicates: same SHA appearing > once in one expert's folder
within_dup_e1 = {}   # sha -> list of entries in E1
within_dup_e2 = {}
for sha, group in sha_to_entries.items():
    g1 = [e for e in group if e["expert"] == 1]
    g2 = [e for e in group if e["expert"] == 2]
    if len(g1) > 1:
        within_dup_e1[sha] = g1
    if len(g2) > 1:
        within_dup_e2[sha] = g2

n_dup_e1 = sum(len(v) - 1 for v in within_dup_e1.values())  # extra entries
n_dup_e2 = sum(len(v) - 1 for v in within_dup_e2.values())
print(f"\n  Within-Expert-I duplicate entries (extra appearances): {n_dup_e1}")
print(f"  Within-Expert-II duplicate entries (extra appearances): {n_dup_e2}")
print(f"  Total extra entries: {n_dup_e1 + n_dup_e2}")
print(f"  Check: {N_distinct}×2 + {n_dup_e1 + n_dup_e2} = "
      f"{N_distinct*2 + n_dup_e1 + n_dup_e2} vs {N_entries}")

# Within-expert exact conflicts: same SHA in ≥ 2 different grade folders, same expert
within_conflict_e1 = {}
within_conflict_e2 = {}
for sha, group in sha_to_entries.items():
    for expert, store in [(1, within_conflict_e1), (2, within_conflict_e2)]:
        ex_entries = [e for e in group if e["expert"] == expert]
        grades_seen = set(e["grade"] for e in ex_entries)
        if len(grades_seen) > 1:
            store[sha] = ex_entries

print(f"\n  Within-Expert-I exact conflicts (same radiograph, ≥2 grades in E-I): "
      f"{len(within_conflict_e1)}")
for sha, grp in sorted(within_conflict_e1.items()):
    pairs = [(e["fname"], e["grade"]) for e in grp]
    print(f"    SHA ...{sha[-8:]}:  {pairs}")

print(f"  Within-Expert-II exact conflicts (same radiograph, ≥2 grades in E-II): "
      f"{len(within_conflict_e2)}")
for sha, grp in sorted(within_conflict_e2.items()):
    pairs = [(e["fname"], e["grade"]) for e in grp]
    print(f"    SHA ...{sha[-8:]}:  {pairs}")

# ═══════════════════════════════════════════════════════════════════════════
# ITEM 2 — Conflict classification → primary set
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "═" * 65)
print("ITEM 2: Conflict classification and primary set")

# For each distinct radiograph, classify:
# - Has within-expert conflict (E-I or E-II) → exclude
# - Has between-expert grade disagreement → exclude (and note as such)
# - Concordant: single grade in E-I, single grade in E-II, they agree → include

conflict_within = []   # (sha, reason)
conflict_between = []  # (sha, e1_grades, e2_grades)
primary = []           # (sha, grade, e1_entry, e2_entry)
e1_only_clean = []     # sha present only in E-I (clean)
e2_only_clean = []     # sha present only in E-II (clean)

all_conflict_shas = set(within_conflict_e1) | set(within_conflict_e2)

for sha in distinct_shas:
    group = sha_to_entries[sha]
    e1_grp = [e for e in group if e["expert"] == 1]
    e2_grp = [e for e in group if e["expert"] == 2]

    # Within-expert conflict?
    if sha in all_conflict_shas:
        conflict_within.append((sha, e1_grp, e2_grp))
        continue

    # Between-expert agreement?
    if not e1_grp:
        # Only in E-II (should not happen given audit_v5 findings)
        e2_only_clean.append((sha, e2_grp))
        continue
    if not e2_grp:
        e1_only_clean.append((sha, e1_grp))
        continue

    # Both experts present, no within-expert conflict
    e1_grades = set(e["grade"] for e in e1_grp)
    e2_grades = set(e["grade"] for e in e2_grp)
    # Since within-expert conflicts are already excluded, e1_grades has 1 element
    e1_grade = e1_grades.pop()
    e2_grade = e2_grades.pop()

    if e1_grade != e2_grade:
        conflict_between.append((sha, e1_grade, e2_grade, e1_grp, e2_grp))
    else:
        primary.append((sha, e1_grade, e1_grp[0], e2_grp[0]))

# E-I and E-II secondary sets (from primary + single-expert clean)
e1_sec = [(sha, grade, e1_e) for sha, grade, e1_e, _ in primary]
e1_sec += [(sha, e[0]["grade"], e[0]) for sha, e in e1_only_clean]

e2_sec = [(sha, grade, e2_e) for sha, grade, _, e2_e in primary]
e2_sec += [(sha, e[0]["grade"], e[0]) for sha, e in e2_only_clean]

def gcounts(lst, grade_idx=1):
    c = collections.Counter(x[grade_idx] for x in lst)
    return {g: c.get(g, 0) for g in range(5)}

gp = gcounts(primary)
g1s = gcounts(e1_sec)
g2s = gcounts(e2_sec)

print(f"\n  Concordant (primary set, E-I == E-II grade, no conflicts): {len(primary)}")
print(f"  Conflict — within-expert exact (excluded):                  {len(conflict_within)}")
print(f"  Conflict — between-expert disagreement (excluded):          {len(conflict_between)}")
print(f"  Radiographs only in E-I (clean):                           {len(e1_only_clean)}")
print(f"  Radiographs only in E-II (clean):                          {len(e2_only_clean)}")

print(f"\n  Between-expert disagreements ({len(conflict_between)}):")
for sha, g1g, g2g, e1e, e2e in conflict_between:
    e1f = [e["fname"] for e in e1e]
    e2f = [e["fname"] for e in e2e]
    print(f"    SHA ...{sha[-8:]}  E-I G{g1g} {e1f}  <->  E-II G{g2g} {e2f}")

print(f"\n  PER-GRADE COUNTS:")
print(f"  {'Grade':<8} {'Primary':>9} {'E-I sec':>9} {'E-II sec':>9}")
for g in range(5):
    print(f"  G{g}       {gp[g]:>9} {g1s[g]:>9} {g2s[g]:>9}")
print(f"  {'TOTAL':<8} {len(primary):>9} {len(e1_sec):>9} {len(e2_sec):>9}")

# ═══════════════════════════════════════════════════════════════════════════
# ITEM 3 — Near-duplicate threshold justification (SA-3 basis)
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "═" * 65)
print("ITEM 3: Near-duplicate threshold justification (SA-3)")

# Build one representative array per distinct radiograph
print(f"  Loading representative arrays for {N_distinct} distinct radiographs ...")
sha_list = list(sha_to_entries.keys())   # fixed order
sha_index = {s: i for i, s in enumerate(sha_list)}
rep_arrs = []
rep_meta = []
t1 = time.time()
for sha in sha_list:
    # pick first E-I entry as representative; fall back to E-II
    group = sha_to_entries[sha]
    e1_members = [e for e in group if e["expert"] == 1]
    rep = e1_members[0] if e1_members else group[0]
    arr = to_uint8_gray(rep["path"])
    rep_arrs.append(arr)
    rep_meta.append({"sha": sha, "fname": rep["fname"], "expert": rep["expert"],
                     "grade": rep["grade"], "shape": arr.shape})
print(f"  Loaded in {time.time()-t1:.1f}s")

# Build normalised fingerprint matrix using full-resolution content (300x162 = 48600 px)
print("  Building fingerprint matrix for pairwise correlation ...")
flat_len = rep_arrs[0].size
T = np.zeros((N_distinct, flat_len), dtype=np.float32)
for i, arr in enumerate(rep_arrs):
    if arr.size != flat_len:
        # pad or crop to flat_len (should not happen — all 300x162)
        v = arr.flatten()
        if v.size < flat_len:
            v = np.pad(v, (0, flat_len - v.size))
        else:
            v = v[:flat_len]
    else:
        v = arr.flatten().astype(np.float32)
    v = v.astype(np.float32)   # ensure float32 before in-place ops
    v -= v.mean()
    n = np.linalg.norm(v)
    T[i] = v / n if n > 0 else v

print(f"  Computing {N_distinct}×{N_distinct} pairwise correlation ...")
t2 = time.time()
C = T @ T.T
np.clip(C, -1.0, 1.0, out=C)
print(f"  Done in {time.time()-t2:.1f}s")

# Best correlation for each radiograph against DIFFERENT radiographs (not itself)
np.fill_diagonal(C, -1.0)
best_corr = C.max(axis=1)

print(f"\n  Best-corr stats across {N_distinct} distinct radiographs:")
print(f"    min: {best_corr.min():.4f}  max: {best_corr.max():.4f}  mean: {best_corr.mean():.4f}")
print(f"    < 0.90:        {(best_corr < 0.90).sum()}")
print(f"    0.90 - 0.95:   {((best_corr >= 0.90) & (best_corr < 0.95)).sum()}")
print(f"    0.95 - 0.97:   {((best_corr >= 0.95) & (best_corr < 0.97)).sum()}")
print(f"    0.97 - 0.98:   {((best_corr >= 0.97) & (best_corr < 0.98)).sum()}")
print(f"    0.98 - 0.99:   {((best_corr >= 0.98) & (best_corr < 0.99)).sum()}")
print(f"    0.99 - 0.999:  {((best_corr >= 0.99) & (best_corr < 0.999)).sum()}")
print(f"    >= 0.999:      {(best_corr >= 0.999).sum()}")

# Histogram
lo, hi = float(best_corr.min()), float(best_corr.max())
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
rng = hi - lo if hi > lo else 1.0
n_bins = max(50, min(300, int(rng * 2000)))
axes[0].hist(best_corr, bins=n_bins, color="steelblue", edgecolor="none", alpha=0.85)
for thr, col in [(0.95, "gold"), (0.97, "orange"), (0.98, "red"), (0.999, "purple")]:
    axes[0].axvline(thr, color=col, lw=1.2, ls="--",
                    label=f"{thr}")
axes[0].set_xlabel("Best correlation with any OTHER distinct radiograph")
axes[0].set_ylabel("Count")
axes[0].set_title(f"Best-corr per distinct radiograph (N={N_distinct})")
axes[0].legend(fontsize=8, title="Thresholds")

# Zoomed on [0.90, 1.00]
mask = best_corr >= 0.90
axes[1].hist(best_corr[mask], bins=100, color="steelblue", edgecolor="none", alpha=0.85)
for thr, col in [(0.95, "gold"), (0.97, "orange"), (0.98, "red"), (0.999, "purple")]:
    axes[1].axvline(thr, color=col, lw=1.2, ls="--", label=f"{thr}")
axes[1].set_xlabel("Best correlation ≥ 0.90")
axes[1].set_title(f"{mask.sum()} radiographs with best_corr ≥ 0.90")
axes[1].legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "best_corr_distinct_radiographs.png", dpi=150)
plt.close(fig)
print(f"  Saved best_corr_distinct_radiographs.png")

# ── Sample pairs with difference images ──────────────────────────────────────
def find_pairs_in_band(lo_b, hi_b, n_pairs=3):
    seen = set()
    out = []
    for i in range(N_distinct):
        if len(out) >= n_pairs:
            break
        for j in range(i + 1, N_distinct):
            v = float(C[i, j])
            if lo_b <= v < hi_b and i not in seen and j not in seen:
                out.append((i, j, v))
                seen.add(i); seen.add(j)
                if len(out) >= n_pairs:
                    break
    return out


def compute_ssim(arr1, arr2):
    if not HAS_SSIM:
        return None
    h1, w1 = arr1.shape
    h2, w2 = arr2.shape
    if (h1, w1) != (h2, w2):
        arr2 = np.array(Image.fromarray(arr2).resize((w1, h1), Image.LANCZOS))
    try:
        return float(ssim_fn(arr1, arr2, data_range=255))
    except Exception:
        return None


bands = [
    (0.95, 0.97, "0.95-0.97"),
    (0.97, 0.98, "0.97-0.98"),
    (0.98, 0.99, "0.98-0.99"),
    (0.99, 0.999, "0.99-0.999"),
]

print("\n  Finding sample pairs and computing SSIM ...")
for lo_b, hi_b, label in bands:
    pairs = find_pairs_in_band(lo_b, hi_b, 3)
    if not pairs:
        print(f"  No pairs found in {label}")
        continue
    n = len(pairs)
    fig, axes = plt.subplots(n, 3, figsize=(10, n * 2.8))
    if n == 1:
        axes = axes[np.newaxis, :]
    for row, (i, j, v) in enumerate(pairs):
        mi, mj = rep_meta[i], rep_meta[j]
        ai, aj = rep_arrs[i], rep_arrs[j]
        # Align sizes for diff
        if ai.shape != aj.shape:
            aj_disp = np.array(Image.fromarray(aj).resize(
                (ai.shape[1], ai.shape[0]), Image.LANCZOS))
        else:
            aj_disp = aj
        diff = ai.astype(np.int16) - aj_disp.astype(np.int16)
        s = compute_ssim(ai, aj_disp)
        ssim_str = f"SSIM={s:.4f}" if s is not None else "SSIM=N/A"

        axes[row, 0].imshow(ai, cmap="gray", aspect="auto", vmin=0, vmax=255)
        axes[row, 0].set_title(
            f"E{mi['expert']} G{mi['grade']}\n{mi['fname']}", fontsize=7)
        axes[row, 0].axis("off")

        axes[row, 1].imshow(aj, cmap="gray", aspect="auto", vmin=0, vmax=255)
        axes[row, 1].set_title(
            f"E{mj['expert']} G{mj['grade']}\n{mj['fname']}\ncorr={v:.4f} {ssim_str}",
            fontsize=7)
        axes[row, 1].axis("off")

        abs_max = max(1, np.abs(diff).max())
        axes[row, 2].imshow(diff, cmap="RdBu_r", aspect="auto",
                            vmin=-abs_max, vmax=abs_max)
        axes[row, 2].set_title(
            f"Difference (max|Δ|={np.abs(diff).max()})", fontsize=7)
        axes[row, 2].axis("off")

    fig.suptitle(f"Near-duplicate pairs in band corr {label}\n"
                 "(left: image A, centre: image B, right: A−B difference)",
                 fontsize=10)
    fig.tight_layout()
    fname = f"nd_pairs_{label.replace('-', '_').replace('.', 'p')}.png"
    fig.savefig(OUT / fname, dpi=130)
    plt.close(fig)
    print(f"  Saved {fname}")
    for i, j, v in pairs:
        mi, mj = rep_meta[i], rep_meta[j]
        s = compute_ssim(rep_arrs[i], rep_arrs[j])
        ssim_str = f"{s:.4f}" if s is not None else "N/A"
        print(f"    corr={v:.4f} SSIM={ssim_str}  "
              f"E{mi['expert']}G{mi['grade']} {mi['fname']}"
              f"  <->  E{mj['expert']}G{mj['grade']} {mj['fname']}")

# ── Single-linkage groups of distinct radiographs at several thresholds ──────
print("\n  Single-linkage group sizes at several thresholds:")
for thr in [0.95, 0.97, 0.98, 0.99, 0.999]:
    adj = C >= thr
    visited = np.zeros(N_distinct, dtype=bool)
    groups = []
    for start in range(N_distinct):
        if visited[start]:
            continue
        comp = []; stack = [start]; visited[start] = True
        while stack:
            node = stack.pop(); comp.append(node)
            for nb in np.where(adj[node])[0]:
                if not visited[nb]:
                    visited[nb] = True; stack.append(nb)
        groups.append(comp)
    sizes = sorted([len(c) for c in groups], reverse=True)
    n_multi = sum(1 for s in sizes if s > 1)
    print(f"    thr={thr:.3f}: {len(groups)} groups, "
          f"multi={n_multi}, max={sizes[0]}, top-5={sizes[:5]}")

# ── Grade-2 group of near-duplicate distinct radiographs ─────────────────────
print("\n  Grade-2 near-duplicate group (from v5 largest CL group = 18 entries = 9 radiographs):")
# Find G2 radiographs with highest within-grade correlations
g2_indices = [i for i, m in enumerate(rep_meta) if m["grade"] == 2]
print(f"  Total distinct G2 radiographs: {len(g2_indices)}")

if len(g2_indices) > 1:
    g2_C = C[np.ix_(g2_indices, g2_indices)]
    # single-linkage at 0.98 within G2 only
    # g2_C is (len(g2_indices), len(g2_indices))
    adj98 = g2_C >= 0.98
    n_g2 = len(g2_indices)
    vis = np.zeros(n_g2, dtype=bool)
    g2_groups = []
    for start in range(n_g2):
        if vis[start]: continue
        comp_local = []; stack = [start]; vis[start] = True
        while stack:
            node = stack.pop(); comp_local.append(node)
            for nb in np.where(adj98[node])[0]:
                if not vis[nb]:
                    vis[nb] = True; stack.append(nb)
        # convert local indices to global (index into rep_meta / rep_arrs)
        comp_global = [g2_indices[k] for k in comp_local]
        g2_groups.append(comp_global)
    g2_sizes = sorted([(len(c), c) for c in g2_groups], reverse=True)
    print(f"  G2 near-duplicate groups at corr>=0.98 (single-linkage, among distinct radiographs): {len(g2_groups)}")
    print(f"  Largest G2 group: {g2_sizes[0][0]} distinct radiographs")

    # Show the largest G2 group
    largest_g2_group = g2_sizes[0][1]
    n_show = len(largest_g2_group)
    fig, axes = plt.subplots(
        (n_show + 2) // 3, 3,
        figsize=(12, ((n_show + 2) // 3) * 3.2))
    axes = np.array(axes).flatten()
    for ax_idx, ri in enumerate(largest_g2_group):
        m = rep_meta[ri]
        axes[ax_idx].imshow(rep_arrs[ri], cmap="gray", aspect="auto")
        axes[ax_idx].set_title(f"G{m['grade']} {m['fname']}", fontsize=8)
        axes[ax_idx].axis("off")
    for ax_idx in range(len(largest_g2_group), len(axes)):
        axes[ax_idx].axis("off")
    # Show pairwise correlations
    sub_corr = C[np.ix_(largest_g2_group, largest_g2_group)]
    off_diag = sub_corr[np.triu_indices(n_show, k=1)]
    fig.suptitle(
        f"Grade-2 near-duplicate group: {n_show} distinct radiographs\n"
        f"Internal corr: min={off_diag.min():.4f}, max={off_diag.max():.4f}, "
        f"mean={off_diag.mean():.4f}", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "g2_near_duplicate_group.png", dpi=130)
    plt.close(fig)
    print(f"  Saved g2_near_duplicate_group.png")
    print(f"  Internal pair corr: min={off_diag.min():.4f}, "
          f"max={off_diag.max():.4f}, mean={off_diag.mean():.4f}")
    for ri in largest_g2_group:
        m = rep_meta[ri]
        print(f"    G{m['grade']} {m['fname']}")

# ── Split the 33 v5 conflicting CL-groups into exact vs near-duplicate ────────
print("\n  Split of v5 conflicting CL-groups (33 total):")
# From our data: conflict_within contains within-expert conflicts (exact SHA basis)
# conflict_between contains between-expert (exact SHA basis)
# Near-duplicate conflicts = conflicts that arise ONLY because of 0.98 near-dup merging
# i.e., the conflicting grades came from DIFFERENT radiographs (different SHAs)
# that happened to be correlated >= 0.98

# Count:
n_exact_between = len(conflict_between)      # between-expert, exact SHA
n_exact_within = len(conflict_within)         # within-expert, exact SHA
# In v5, 33 conflicting CL-groups = groups where complete-linkage merged images
# with different grades. Some of these involve the same SHA (exact conflicts),
# others involve different SHAs that were merged by 0.98 correlation.
# Near-duplicate conflicts = 33 - (exact conflicts that ended up in those 33 groups)

# Count how many of the conflict_within + conflict_between radiographs
# were captured vs. how many conflicting CL-groups were pure near-dup conflicts
print(f"  Exact between-expert conflicts (different grade, same SHA across experts): "
      f"{n_exact_between}")
print(f"  Exact within-expert conflicts (same SHA, different grades in one expert): "
      f"{n_exact_within}")
print(f"  Total exact conflicts (SHA-based): {n_exact_between + n_exact_within}")
print(f"  v5 CL conflicting groups: 33")
print(f"  Groups attributable to exact conflicts (conservative lower bound): "
      f"{n_exact_between + n_exact_within}")
print(f"  Remainder = near-duplicate conflicts (images not identical but corr≥0.98, "
      f"different grades): {33 - (n_exact_between + n_exact_within)} (approximate)")
print(f"  Note: exact vs. near-dup split in the 33 CL-groups is approximate because")
print(f"  CL groups can mix exact and near-dup members. The exact-SHA approach used")
print(f"  for the primary definition cleanly separates these categories.")

# ── Save summary JSON ─────────────────────────────────────────────────────────
summary = {
    "n_entries": N_entries,
    "n_distinct_radiographs": N_distinct,
    "n_extra_e1": n_dup_e1,
    "n_extra_e2": n_dup_e2,
    "n_within_conflict_e1": len(within_conflict_e1),
    "n_within_conflict_e2": len(within_conflict_e2),
    "n_between_conflict": n_exact_between,
    "n_primary": len(primary),
    "primary_per_grade": {str(g): gp[g] for g in range(5)},
    "n_e1_sec": len(e1_sec),
    "n_e2_sec": len(e2_sec),
    "e1_sec_per_grade": {str(g): g1s[g] for g in range(5)},
    "e2_sec_per_grade": {str(g): g2s[g] for g in range(5)},
    "between_conflicts": [
        {"sha_tail": sha[-8:], "e1_grade": g1g, "e2_grade": g2g,
         "e1_fnames": [e["fname"] for e in e1e],
         "e2_fnames": [e["fname"] for e in e2e]}
        for sha, g1g, g2g, e1e, e2e in conflict_between
    ],
    "within_e1_conflicts": [
        {"sha_tail": sha[-8:],
         "entries": [(e["fname"], e["grade"]) for e in grp]}
        for sha, grp in within_conflict_e1.items()
    ],
    "within_e2_conflicts": [
        {"sha_tail": sha[-8:],
         "entries": [(e["fname"], e["grade"]) for e in grp]}
        for sha, grp in within_conflict_e2.items()
    ],
    "best_corr_distinct": {
        "min": float(best_corr.min()),
        "max": float(best_corr.max()),
        "mean": float(best_corr.mean()),
        "lt_0p90": int((best_corr < 0.90).sum()),
        "0p90_0p95": int(((best_corr >= 0.90) & (best_corr < 0.95)).sum()),
        "0p95_0p97": int(((best_corr >= 0.95) & (best_corr < 0.97)).sum()),
        "0p97_0p98": int(((best_corr >= 0.97) & (best_corr < 0.98)).sum()),
        "0p98_0p99": int(((best_corr >= 0.98) & (best_corr < 0.99)).sum()),
        "0p99_0p999": int(((best_corr >= 0.99) & (best_corr < 0.999)).sum()),
        "ge_0p999": int((best_corr >= 0.999).sum()),
    },
}
with open(OUT / "audit_v6_summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print("\n" + "=" * 65)
print("audit_external_v6.py COMPLETE")
print(f"Outputs in {OUT}")
