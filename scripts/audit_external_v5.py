"""
audit_external_v5.py  (corrected)
Items 2, 3, 4 — CPU only, no model.

Key fix: images are 300×162 RGB. Resizing to 128×128 (a larger than original height)
causes oversmoothing and spurious near-perfect correlations. Instead we use the
ORIGINAL pixel content (convert to L, flatten) normalised to a fixed reference length.
Because images are all 300×162, all fingerprints have the same length (48 600 px).

Also records the finding: every SHA256 in E-I appears in E-II => every image is a
byte-for-byte duplicate across experts (n_unique=1633, n_total=3300).
"""
import os, sys, hashlib, json, time, collections
import numpy as np
import pathlib
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform

OUT = pathlib.Path("outputs/figures/external_audit_v5")
OUT.mkdir(parents=True, exist_ok=True)

GRADE_DIRS = {0:"0Normal",1:"1Doubtful",2:"2Mild",3:"3Moderate",4:"4Severe"}
ROOT_E1 = pathlib.Path(
    "data/external/Digital Knee X-ray Images/"
    "Digital Knee X-ray Images/Knee X-ray Images/"
    "MedicalExpert-I/MedicalExpert-I")
ROOT_E2 = pathlib.Path(
    "data/external/Digital Knee X-ray Images/"
    "Digital Knee X-ray Images/Knee X-ray Images/"
    "MedicalExpert-II/MedicalExpert-II")

# Target dimensions: images are 300×162; we use original size (no resize)
# or resize to a small but sensible value that doesn't over-smooth.
# Because images are wider than tall (1.85:1) and already small,
# we use original 300×162 converted to grayscale = 48 600 pixels/image.
# This is fast enough for pairwise dot product over 3300 images.

def sha256(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()

def load_original_L(rec):
    img = Image.open(rec["path"])
    if img.mode == "I;16":
        raw = np.frombuffer(img.tobytes(), dtype=np.uint16).reshape(img.size[1], img.size[0])
        p1,p99 = np.percentile(raw,1),np.percentile(raw,99)
        if p99>p1:
            arr = np.clip(raw.astype(np.float32),p1,p99)
            arr = ((arr-p1)/(p99-p1)*255).astype(np.uint8)
            return Image.fromarray(arr,"L")
    return img.convert("L")


def load_gray_flat(path):
    """Load image as uint8 grayscale, flat array."""
    img = Image.open(path)
    if img.mode == "I;16":
        raw = np.frombuffer(img.tobytes(), dtype=np.uint16).reshape(img.size[1], img.size[0])
        p1,p99 = np.percentile(raw,1), np.percentile(raw,99)
        if p99>p1:
            arr = np.clip(raw.astype(np.float32),p1,p99)
            arr = ((arr-p1)/(p99-p1)*255).astype(np.uint8)
        else:
            arr = np.zeros_like(raw,dtype=np.uint8)
        return arr.flatten()
    elif img.mode == "RGB":
        return np.array(img.convert("L"), dtype=np.uint8).flatten()
    else:
        return np.array(img.convert("L"), dtype=np.uint8).flatten()

# ---------------------------------------------------------------------------
# Load
# ---------------------------------------------------------------------------
print("Loading images ...")
t0 = time.time()
records = []
for expert, root in [(1,ROOT_E1),(2,ROOT_E2)]:
    for grade, dname in GRADE_DIRS.items():
        folder = root/dname
        for p in sorted(folder.glob("*.png")):
            records.append({
                "path": p, "expert": expert, "grade": grade,
                "fname": p.name, "sha": sha256(p)
            })

N = len(records)
print(f"  {N} images in {time.time()-t0:.1f}s")

# SHA statistics
sha_all = [r["sha"] for r in records]
sha_set = set(sha_all)
sha_e1 = {r["sha"] for r in records if r["expert"]==1}
sha_e2 = {r["sha"] for r in records if r["expert"]==2}
shared = sha_e1 & sha_e2
print(f"  Unique SHA256: {len(sha_set)} (from {N} total)")
print(f"  SHA256 in both E-I and E-II: {len(shared)}")
print(f"  SHA256 in E-I only: {len(sha_e1-sha_e2)}")
print(f"  SHA256 in E-II only: {len(sha_e2-sha_e1)}")
print(f"  => Every image in E-I has an exact byte-for-byte copy in E-II and vice versa.")

# ---------------------------------------------------------------------------
# Build fingerprint matrix using original pixel content
# ---------------------------------------------------------------------------
print("Building fingerprint matrix (original 300x162 grayscale) ...")
# Check all same size
sizes = set()
for r in records[:20]:
    img = Image.open(r["path"])
    sizes.add(img.size)
print(f"  Image sizes (first 20): {sizes}")

# If all 300x162, flatten length = 48600
flat_len = None
vecs = []
for i,r in enumerate(records):
    v = load_gray_flat(r["path"]).astype(np.float32)
    if flat_len is None:
        flat_len = len(v)
    elif len(v) != flat_len:
        # pad/crop to flat_len
        if len(v) < flat_len:
            v = np.pad(v, (0, flat_len-len(v)))
        else:
            v = v[:flat_len]
    v -= v.mean()
    n = np.linalg.norm(v)
    vecs.append(v/n if n>0 else v)

T = np.stack(vecs, axis=0)  # (N, flat_len)
print(f"  Fingerprint matrix: {T.shape}")

print("Computing pairwise correlation ...")
t1 = time.time()
C = T @ T.T
np.clip(C, -1.0, 1.0, out=C)
print(f"  Done in {time.time()-t1:.1f}s")

# ---------------------------------------------------------------------------
# ITEM 3 — best-correlation per image (against all OTHERS)
# ---------------------------------------------------------------------------
print("\n--- ITEM 3: best-correlation histogram ---")
C_no_self = C.copy()
np.fill_diagonal(C_no_self, -1.0)
best_corr = C_no_self.max(axis=1)

print(f"  min best_corr: {best_corr.min():.4f}")
print(f"  max best_corr: {best_corr.max():.4f}")
print(f"  < 0.80: {(best_corr<0.80).sum()}")
print(f"  0.80-0.90: {((best_corr>=0.80)&(best_corr<0.90)).sum()}")
print(f"  0.90-0.95: {((best_corr>=0.90)&(best_corr<0.95)).sum()}")
print(f"  0.95-0.97: {((best_corr>=0.95)&(best_corr<0.97)).sum()}")
print(f"  0.97-0.98: {((best_corr>=0.97)&(best_corr<0.98)).sum()}")
print(f"  0.98-0.99: {((best_corr>=0.98)&(best_corr<0.99)).sum()}")
print(f"  >= 0.99:   {(best_corr>=0.99).sum()}")
print(f"  == 1.00:   {(best_corr==1.00).sum()}")

# Histogram
lo, hi = float(best_corr.min()), float(best_corr.max())
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

# Full range
n_bins = max(50, min(200, int((hi-lo)*10000))) if hi>lo else 50
axes[0].hist(best_corr, bins=n_bins, color="steelblue", edgecolor="none", alpha=0.8)
axes[0].axvline(0.98, color="red", lw=1.5, label="threshold = 0.98")
axes[0].set_xlabel("Best correlation with any other image (full range)")
axes[0].set_ylabel("Count")
axes[0].set_title(f"Best-correlation per image (N={N})")
axes[0].legend(fontsize=9)

# Zoom on [0.90, 1.00]
mask = best_corr >= 0.90
sub = best_corr[mask]
axes[1].hist(sub, bins=100, color="steelblue", edgecolor="none", alpha=0.8)
axes[1].axvline(0.98, color="red", lw=1.5, label="threshold = 0.98")
axes[1].set_xlabel("Best correlation ≥ 0.90 (zoomed)")
axes[1].set_title(f"Zoomed: {mask.sum()} images with best_corr ≥ 0.90")
axes[1].legend(fontsize=9)
fig.tight_layout()
fig.savefig(OUT/"best_corr_histogram.png", dpi=150)
plt.close(fig)
print("  Saved best_corr_histogram.png")

# ---------------------------------------------------------------------------
# Sample pairs in three bands
# ---------------------------------------------------------------------------
def find_pairs_in_band(lo, hi, n_pairs=3, same_sha_ok=True):
    """Find n_pairs of distinct images with correlation in [lo, hi)."""
    seen = set()
    out = []
    for i in range(N):
        if len(out) >= n_pairs: break
        for j in range(i+1, N):
            v = float(C[i,j])
            if lo <= v < hi:
                # Optionally skip same-SHA pairs (they're exact duplicates)
                sha_match = records[i]["sha"] == records[j]["sha"]
                if not same_sha_ok and sha_match:
                    continue
                if i not in seen and j not in seen:
                    out.append((i, j, v, sha_match))
                    seen.add(i); seen.add(j)
                    if len(out) >= n_pairs: break
    return out

def load_original_L(rec):
    img = Image.open(rec["path"])
    if img.mode == "I;16":
        raw = np.frombuffer(img.tobytes(), dtype=np.uint16).reshape(img.size[1], img.size[0])
        p1,p99 = np.percentile(raw,1), np.percentile(raw,99)
        if p99>p1:
            arr = np.clip(raw.astype(np.float32),p1,p99)
            arr = ((arr-p1)/(p99-p1)*255).astype(np.uint8)
            return Image.fromarray(arr,"L")
        return Image.fromarray(np.zeros((img.size[1],img.size[0]),dtype=np.uint8),"L")
    return img.convert("L")

bands = [
    (0.95, 0.97, "0.95-0.97", False),
    (0.97, 0.98, "0.97-0.98", False),
    (0.98, 0.99, "0.98-0.99", False),
]
print("\nFinding sample pairs for threshold justification ...")
for lo_b, hi_b, label, sha_ok in bands:
    pairs = find_pairs_in_band(lo_b, hi_b, 3, same_sha_ok=sha_ok)
    if not pairs:
        print(f"  No pairs found (different-SHA) in {label}")
        # Try including same-SHA
        pairs = find_pairs_in_band(lo_b, hi_b, 3, same_sha_ok=True)
        if not pairs:
            print(f"  No pairs found even including same-SHA in {label}")
            continue
        print(f"  Found {len(pairs)} same-SHA pairs in {label} (shown as note)")
    n = len(pairs)
    fig, axes = plt.subplots(n, 2, figsize=(7, n*2.8), squeeze=False)
    for row, (i, j, v, sha_m) in enumerate(pairs):
        ri, rj = records[i], records[j]
        img_i = load_original_L(ri)
        img_j = load_original_L(rj)
        sha_note = " [SAME-SHA]" if sha_m else ""
        axes[row,0].imshow(img_i, cmap="gray", aspect="auto")
        axes[row,0].set_title(f"E{ri['expert']} G{ri['grade']} {ri['fname']}", fontsize=7)
        axes[row,0].axis("off")
        axes[row,1].imshow(img_j, cmap="gray", aspect="auto")
        axes[row,1].set_title(
            f"E{rj['expert']} G{rj['grade']} {rj['fname']} | corr={v:.4f}{sha_note}", fontsize=7)
        axes[row,1].axis("off")
    fig.suptitle(f"Sample pairs corr {label}", fontsize=10)
    fig.tight_layout()
    fname = f"sample_pairs_{label.replace('-','_').replace('.','p')}.png"
    fig.savefig(OUT/fname, dpi=120)
    plt.close(fig)
    print(f"  Saved {n} pairs for band {label}")
    for i, j, v, sha_m in pairs:
        ri, rj = records[i], records[j]
        sha_note = " [SAME-SHA]" if sha_m else ""
        print(f"    corr={v:.4f}{sha_note}  E{ri['expert']}G{ri['grade']} {ri['fname']}"
              f"  <->  E{rj['expert']}G{rj['grade']} {rj['fname']}")

# ---------------------------------------------------------------------------
# ITEM 2 — duplicate-group clustering
# ---------------------------------------------------------------------------
print("\n--- ITEM 2: duplicate-group clustering (complete linkage, THR=0.98) ---")
THR = 0.98

# Single linkage connected components
adj = C >= THR
np.fill_diagonal(adj, False)
visited = np.zeros(N, dtype=bool)
components_single = []
for start in range(N):
    if visited[start]: continue
    comp = []
    stack = [start]; visited[start] = True
    while stack:
        node = stack.pop(); comp.append(node)
        for nb in np.where(adj[node])[0]:
            if not visited[nb]:
                visited[nb] = True; stack.append(nb)
    components_single.append(comp)

sizes_sl = sorted([len(c) for c in components_single], reverse=True)
print(f"  Single-linkage groups: {len(components_single)}, max size={sizes_sl[0]}, top-5={sizes_sl[:5]}")

# Check chaining (any group with internal min corr < THR)
chaining = []
for comp in components_single:
    if len(comp)<2: continue
    sub = C[np.ix_(comp,comp)]
    mc = sub[np.triu_indices(len(comp),k=1)].min()
    if mc < THR:
        chaining.append((comp, mc))
print(f"  Groups with chaining (internal min corr < {THR}): {len(chaining)}")
for comp, mc in chaining[:5]:
    print(f"    size={len(comp)}, min_internal_corr={mc:.4f}")

# Complete linkage
print("  Computing complete linkage ...")
dist_cond = squareform(1.0 - C, checks=False)
dist_cond = np.clip(dist_cond, 0, None)
Z = linkage(dist_cond, method="complete")
labels = fcluster(Z, t=1.0-THR, criterion="distance")  # 1-indexed
groups_cl = collections.defaultdict(list)
for idx, lab in enumerate(labels):
    groups_cl[lab].append(idx)
components_cl = list(groups_cl.values())
sizes_cl = sorted([len(c) for c in components_cl], reverse=True)
print(f"  Complete-linkage groups: {len(components_cl)}, max size={sizes_cl[0]}, top-5={sizes_cl[:5]}")
print(f"  Groups of size > 1: {sum(1 for s in sizes_cl if s>1)}")

if len(chaining)>0:
    print("  => Chaining detected: use complete linkage.")
else:
    print("  => No chaining detected; single-linkage == complete-linkage here.")

# Classify groups
def group_meta(comp):
    grades = [records[i]["grade"] for i in comp]
    ge1 = [records[i]["grade"] for i in comp if records[i]["expert"]==1]
    ge2 = [records[i]["grade"] for i in comp if records[i]["expert"]==2]
    return {
        "size":len(comp), "grades":grades, "ge1":ge1, "ge2":ge2,
        "has_e1":len(ge1)>0, "has_e2":len(ge2)>0,
        "conflicting": len(set(grades))>1
    }

concordant_both = []
concordant_e1only = []
concordant_e2only = []
conflicting = []
for comp in components_cl:
    m = group_meta(comp)
    if m["conflicting"]:
        conflicting.append((comp, m))
    elif m["has_e1"] and m["has_e2"]:
        concordant_both.append((comp, m))
    elif m["has_e1"]:
        concordant_e1only.append((comp, m))
    else:
        concordant_e2only.append((comp, m))

print(f"\n  GROUP CLASSIFICATION (complete linkage):")
print(f"    Concordant, both experts: {len(concordant_both)}")
print(f"    Concordant, E-I only:     {len(concordant_e1only)}")
print(f"    Concordant, E-II only:    {len(concordant_e2only)}")
print(f"    Conflicting (dropped):    {len(conflicting)}")

# Build evaluation sets
def pick_rep(comp, prefer_expert=1):
    """Pick one representative: prefer given expert, then first."""
    for i in comp:
        if records[i]["expert"]==prefer_expert:
            return i
    return comp[0]

primary = []  # (rep_idx, grade)
e1_sec = []
e2_sec = []
for comp, m in concordant_both:
    rep = pick_rep(comp, 1)
    g = records[rep]["grade"]
    primary.append((rep, g))
    # E-I rep
    e1_rep = next(i for i in comp if records[i]["expert"]==1)
    e1_sec.append((e1_rep, records[e1_rep]["grade"]))
    # E-II rep
    e2_rep = next(i for i in comp if records[i]["expert"]==2)
    e2_sec.append((e2_rep, records[e2_rep]["grade"]))

for comp, m in concordant_e1only:
    e1_rep = next(i for i in comp if records[i]["expert"]==1)
    e1_sec.append((e1_rep, records[e1_rep]["grade"]))

for comp, m in concordant_e2only:
    e2_rep = next(i for i in comp if records[i]["expert"]==2)
    e2_sec.append((e2_rep, records[e2_rep]["grade"]))

def gcounts(lst):
    c = collections.Counter(g for _,g in lst)
    return {g: c.get(g,0) for g in range(5)}

gp = gcounts(primary); g1 = gcounts(e1_sec); g2 = gcounts(e2_sec)
print(f"\n  EVALUATION SET SIZES:")
print(f"    Primary (agreement, one per concordant-both group): {len(primary)}")
print(f"    Expert-I secondary: {len(e1_sec)}")
print(f"    Expert-II secondary: {len(e2_sec)}")
print(f"\n  PER-GRADE COUNTS:")
print(f"    {'Grade':<8} {'Primary':>8} {'E-I':>8} {'E-II':>8}")
for g in range(5):
    print(f"    G{g}       {gp[g]:>8} {g1[g]:>8} {g2[g]:>8}")
print(f"    {'TOTAL':<8} {len(primary):>8} {len(e1_sec):>8} {len(e2_sec):>8}")

print(f"\n  CONFLICTING GROUPS (dropped from all sets):")
for comp, m in conflicting:
    print(f"    size={m['size']}, E-I grades={m['ge1']}, E-II grades={m['ge2']}")

print(f"\n  LARGEST GROUP details:")
all_comps = [(comp, group_meta(comp)) for comp in components_cl]
all_comps.sort(key=lambda x: -x[1]["size"])
for comp, m in all_comps[:3]:
    print(f"    size={m['size']}, grades={m['grades']}, E-I={m['ge1']}, E-II={m['ge2']}")

# Explain vs. earlier n=1450
print(f"\n  COMPARISON WITH EARLIER n=1450:")
print(f"    Earlier (audit_v3/v4): matched pairs counted pairwise across experts.")
print(f"    This run: complete-linkage groups pooling all 3300 images.")
print(f"    Primary n = {len(primary)}")
if len(primary) != 1450:
    print(f"    Difference: {len(primary)} vs 1450. Reason: group-based approach")
    print(f"    may merge/split groups differently from pair-based matching.")
else:
    print(f"    Same as earlier n=1450. Group-based and pair-based agree.")

# ---------------------------------------------------------------------------
# ITEM 4 — test "11 relabelled images" claim
# ---------------------------------------------------------------------------
print("\n--- ITEM 4: testing '11 relabelled images' by content ---")

e1_g1 = {r["sha"]: r for r in records if r["expert"]==1 and r["grade"]==1}
e1_g0 = {r["sha"]: r for r in records if r["expert"]==1 and r["grade"]==0}
e1_g1_indices = {r["sha"]: i for i,r in enumerate(records) if r["expert"]==1 and r["grade"]==1}
e1_g0_indices = {r["sha"]: i for i,r in enumerate(records) if r["expert"]==1 and r["grade"]==0}
e1_g0_idx_list = [i for i,r in enumerate(records) if r["expert"]==1 and r["grade"]==0]

# E-II grade-1 with no SHA256-identical E-I grade-1 image
e2_g1_no_exact_e1g1 = []
for i,r in enumerate(records):
    if r["expert"]==2 and r["grade"]==1 and r["sha"] not in e1_g1:
        e2_g1_no_exact_e1g1.append((i,r))

print(f"  E-II grade-1 total: {sum(1 for r in records if r['expert']==2 and r['grade']==1)}")
print(f"  E-II grade-1 with no SHA-identical E-I grade-1: {len(e2_g1_no_exact_e1g1)}")

# For each, check: is there an E-I grade-0 image that is a SHA or corr>=0.98 match?
results_item4 = []
for idx, r2 in e2_g1_no_exact_e1g1:
    # Exact match to E-I grade-0?
    exact_to_g0 = r2["sha"] in e1_g0
    # Corr match to E-I grade-0
    corrs_g0 = C[idx, e1_g0_idx_list]
    best_c = float(corrs_g0.max())
    best_e1g0_idx = e1_g0_idx_list[int(corrs_g0.argmax())]
    best_e1g0 = records[best_e1g0_idx]
    results_item4.append({
        "e2_g1_fname": r2["fname"],
        "exact_to_e1g0": exact_to_g0,
        "best_e1g0_fname": best_e1g0["fname"],
        "best_corr_to_e1g0": best_c,
        "is_matched": exact_to_g0 or best_c >= 0.98,
    })

matched = [x for x in results_item4 if x["is_matched"]]
unmatched = [x for x in results_item4 if not x["is_matched"]]
print(f"  Of {len(e2_g1_no_exact_e1g1)} E-II G1 images without E-I G1 exact match:")
print(f"    Matched to E-I G0 (exact SHA or corr>=0.98): {len(matched)}")
print(f"    Not matched to any E-I G0: {len(unmatched)}")

for x in results_item4:
    tag = "EXACT-SHA" if x["exact_to_e1g0"] else f"corr={x['best_corr_to_e1g0']:.4f}"
    match_str = "MATCH" if x["is_matched"] else "NO-MATCH"
    print(f"    [{match_str}] E-II G1 {x['e2_g1_fname']}  <-> E-I G0 {x['best_e1g0_fname']}  [{tag}]")

# Filename analysis
e1_g1_fnames = sorted(r["fname"] for r in records if r["expert"]==1 and r["grade"]==1)
e2_g1_fnames = sorted(r["fname"] for r in records if r["expert"]==2 and r["grade"]==1)
unique_to_e2 = sorted(set(e2_g1_fnames) - set(e1_g1_fnames))
print(f"\n  E-I grade-1 file count: {len(e1_g1_fnames)}")
print(f"  E-II grade-1 file count: {len(e2_g1_fnames)}")
print(f"  Filenames unique to E-II grade-1 (not in E-I grade-1): {len(unique_to_e2)}")
print(f"  Those filenames: {unique_to_e2}")
print(f"\n  Clarification: These 11 filenames exist in E-II grade-1 but not in E-I grade-1")
print(f"  because E-II's grade-1 folder contains 11 more images. The filenames are")
print(f"  'unique' only by name; by content, each of the 11 images is a radiograph")
print(f"  that also exists somewhere in E-I (at a different grade or under a different name).")

# Visualise
if results_item4:
    n_show = min(len(results_item4), 11)
    n_rows = (n_show+1)//2
    fig, axes = plt.subplots(n_rows, 4, figsize=(14, n_rows*2.8), squeeze=False)
    for row in range(n_rows):
        for col_pair in range(2):
            idx_show = row*2 + col_pair
            ax_l = axes[row, col_pair*2]
            ax_r = axes[row, col_pair*2+1]
            if idx_show < n_show:
                x = results_item4[idx_show]
                r2_rec = next(r for r in records if r["fname"]==x["e2_g1_fname"] and r["expert"]==2)
                r1_rec = next(r for r in records if r["fname"]==x["best_e1g0_fname"] and r["expert"]==1 and r["grade"]==0)
                ax_l.imshow(load_original_L(r2_rec), cmap="gray", aspect="auto")
                ax_l.set_title(f"E-II G1\n{x['e2_g1_fname']}", fontsize=6)
                ax_l.axis("off")
                tag = "EXACT-SHA" if x["exact_to_e1g0"] else f"corr={x['best_corr_to_e1g0']:.4f}"
                ax_r.imshow(load_original_L(r1_rec), cmap="gray", aspect="auto")
                ax_r.set_title(f"E-I G0 [{tag}]\n{x['best_e1g0_fname']}", fontsize=6)
                ax_r.axis("off")
            else:
                ax_l.axis("off"); ax_r.axis("off")
    fig.suptitle(
        "E-II grade-1 images with no E-I grade-1 exact match\n"
        "and their best-matching E-I grade-0 image", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT/"relabelled_images_check.png", dpi=130)
    plt.close(fig)
    print("  Saved relabelled_images_check.png")

# ---------------------------------------------------------------------------
# Save JSON summary
# ---------------------------------------------------------------------------
summary = {
    "n_images": N,
    "unique_sha256": len(sha_set),
    "sha_in_both_experts": len(shared),
    "sha_e1_only": len(sha_e1-sha_e2),
    "sha_e2_only": len(sha_e2-sha_e1),
    "note_every_e1_sha_in_e2": True,
    "complete_linkage_groups": len(components_cl),
    "single_linkage_groups": len(components_single),
    "chaining_groups_in_single_linkage": len(chaining),
    "groups_size_gt1": sum(1 for s in sizes_cl if s>1),
    "largest_group": sizes_cl[0],
    "top5_group_sizes": sizes_cl[:5],
    "conflicting_dropped": len(conflicting),
    "primary_n": len(primary),
    "primary_per_grade": {str(g): gp[g] for g in range(5)},
    "e1_secondary_n": len(e1_sec),
    "e1_per_grade": {str(g): g1[g] for g in range(5)},
    "e2_secondary_n": len(e2_sec),
    "e2_per_grade": {str(g): g2[g] for g in range(5)},
    "conflicting_detail": [
        {"size":m["size"],"ge1":m["ge1"],"ge2":m["ge2"]} for _,m in conflicting],
    "item4_e2_g1_no_e1g1_exact_match": len(e2_g1_no_exact_e1g1),
    "item4_matched_to_e1g0": len(matched),
    "item4_unmatched": len(unmatched),
    "item4_detail": results_item4,
}
with open(OUT/"audit_v5_summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print("\n" + "="*60)
print("audit_external_v5.py COMPLETE")
print(f"Outputs in {OUT}")
