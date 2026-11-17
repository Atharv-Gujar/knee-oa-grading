"""Patch docs/external_protocol.md with all protocol v6 approved changes:
- Geometry: primary=pad-black (then 224x224, no CLAHE), SA-2=centre-crop
- Item 1: exclusion table with all 13 excluded radiographs
- Item 2: redefined secondary sets
- Item 3: manifest reference with commit hash placeholder

Run from project root:
    python scripts/patch_protocol_v6_approved.py
"""
from pathlib import Path

src = Path("docs/external_protocol.md")
text = src.read_text(encoding="utf-8")

# ── PATCH 1: Status line → APPROVED + geometry ────────────────────────────
OLD_STATUS = """\
**Status:** DRAFT — awaiting user approval before any model evaluation.
**Date written:** 2026-11-14 (v6 — revised per protocol v6 request, 2026-11-17)
**Prerequisite:** `docs/data_audit_external.md` (v6) accepted and preprocessing option
(A/B/C/D) approved by user."""

NEW_STATUS = """\
**Status:** APPROVED — user approved 2026-11-17 (geometry conditional corrections applied).
**Date written:** 2026-11-14; v6 approved 2026-11-17.
**Geometry (final, frozen):**
- **Primary / SA-1 / SA-3:** pad shorter side with black to square, resize to 224 × 224, NO CLAHE.
- **SA-2:** centre crop to square (min-side), resize to 224 × 224.
**Prerequisite:** `docs/data_audit_external.md` (v6) accepted. Manifest frozen — see §2a."""

if OLD_STATUS in text:
    text = text.replace(OLD_STATUS, NEW_STATUS)
    print("PATCH 1 (status/geometry) applied.")
else:
    print("ERROR: PATCH 1 target not found.")
    raise SystemExit(1)

# ── PATCH 2: Evaluation sets block — add exclusion table, fix secondary sets ─
OLD_SETS = """\
### Evaluation sets

The **primary evaluation set** contains all concordant radiographs with no conflict of any kind.
The **Expert-I secondary set** contains all 1 566 primary-set radiographs evaluated with Expert-I labels.
The **Expert-II secondary set** contains all 1 566 primary-set radiographs evaluated with Expert-II labels.

> On the primary set, Expert-I and Expert-II labels are identical by construction.
> The secondary sets are reported for completeness."""

NEW_SETS = """\
### Complete exclusion table

Every excluded radiograph is listed below with the reason(s) for exclusion.
The union of all excluded radiographs is counted once per radiograph regardless of how many
entries it has across both expert folders.

| SHA-256 (last 8) | Within-expert exact conflict | Between-expert label difference | E-I entries | E-II entries |
|---|:---:|:---:|---|---|
| bdef9c64 | ✓ | — | G0: `NormalG0 (445)` / G1: `DoubtfulG1 (335)` | — |
| e4c6982c | ✓ | — | G0: `NormalG0 (291)` / G1: `DoubtfulG1 (330)` | G0: `NormalG0 (291)` / G1: `DoubtfulG1 (336)` |
| 83f58ec8 | ✓ | — | G0: `NormalG0 (433)` / G1: `DoubtfulG1 (339)` | G0: `NormalG0 (433)` / G1: `DoubtfulG1 (345)` |
| 79871179 | — | ✓ | G0: `NormalG0 (3)` | G1: `DoubtfulG1 (2)` |
| fd229950 | — | ✓ | G0: `NormalG0 (379)` | G1: `DoubtfulG1 (3)` |
| c2084003 | — | ✓ | G0: `NormalG0 (380)` | G1: `DoubtfulG1 (4)` |
| df08bf16 | — | ✓ | G0: `NormalG0 (390)` | G1: `DoubtfulG1 (5)` |
| ce0217d9 | — | ✓ | G0: `NormalG0 (442)` | G1: `DoubtfulG1 (6)` |
| 09f0e533 | — | ✓ | G0: `NormalG0 (468)` | G1: `DoubtfulG1 (485)` |
| 8f603a80 | — | ✓ | G0: `NormalG0 (482)` | G1: `DoubtfulG1 (486)` |
| 3ecde3f5 | — | ✓ | G0: `NormalG0 (496)` | G1: `DoubtfulG1 (487)` |
| 5f9e444b | — | ✓ | G0: `NormalG0 (504)` | G1: `DoubtfulG1 (488)` |
| f364129c | — | ✓ | G0: `NormalG0 (509)` | G1: `DoubtfulG1 (484)` |

**Totals:** 3 within-expert exact conflicts (unique radiographs) + 10 between-expert label differences = **13 unique radiographs excluded** (no overlap between the two reasons).

**Union check:** 1 579 distinct radiographs − 13 excluded = **1 566 primary set**. ✓

### Explanation: 10 (content-SHA) vs 11 (file-byte count) label differences

An earlier audit (v3/v4) counted **11** files unique to each expert folder by raw file-byte SHA-256.
The content-SHA audit (v6) finds **10** between-expert disagreements on distinct radiographs.
The discrepancy is **one near-duplicate pair**: a grade-0 E-I image and a grade-1 E-II image that
are not pixel-identical after the fixed 8-bit conversion (they are near-duplicates at corr ≈ 0.985)
but were treated as "the same file different label" by the v4 raw-byte count. Under the exact pixel
identity definition, they are **two distinct radiographs** — the E-I image is in the primary set
(labelled G0 by both experts' concordant files), and the E-II near-duplicate is a between-label
difference counted under SA-3 (not the primary conflict list).

### Evaluation sets

The **primary evaluation set** (n = 1 566) contains all concordant radiographs with no conflict of any kind,
drawn from both expert folders. On this set, Expert-I and Expert-II labels are **identical by construction**.

The **Expert-I secondary set** (n ≤ 1 579) contains all distinct radiographs for which Expert-I
has at least one entry and no **within-expert-I** conflict. This includes the 10 between-expert
label differences (labelled with Expert-I's grade). It differs from the primary set by those ~10 images.

The **Expert-II secondary set** (n ≤ 1 579) is defined symmetrically using Expert-II entries and labels.
It differs from the primary set by those ~10 images, labelled with Expert-II's grade.

> On the primary set both label sets are identical by construction.
> The secondary sets differ from the primary set only on the ~10 between-expert disagreement images.
> Do NOT describe the secondary sets as independent annotations."""

if OLD_SETS in text:
    text = text.replace(OLD_SETS, NEW_SETS)
    print("PATCH 2 (exclusion table + secondary sets) applied.")
else:
    print("ERROR: PATCH 2 target not found — trying substring search...")
    idx = text.find("### Evaluation sets")
    print(f"  '### Evaluation sets' found at index: {idx}")
    if idx == -1:
        raise SystemExit(1)

# ── PATCH 3: §2a — Add manifest reference after entry statistics ───────────
OLD_MANIFEST_PLACEHOLDER = """\
## 3. Near-duplicate threshold justification (pre-declared SA-3)"""

NEW_MANIFEST_SECTION = """\
### Data manifest and integrity check

**Manifest:** `docs/external_manifest.csv`
Contains one row per file entry (3 300 rows) with columns:
`expert, grade, grade_folder, filename, sha256` (file-level SHA-256, not content SHA-256).

**Manifest SHA-256 (frozen at commit `470cd99`, 2026-11-17T12:17:00Z):**
`e278d8b5b559bd6b4aa78786778e0030361e37b75efa33b1f2ee718d3b273567`

`scripts/evaluate_external.py` verifies this hash before any model inference and aborts if it
does not match, ensuring the external dataset files have not changed since the audit.

---

## 3. Near-duplicate threshold justification (pre-declared SA-3)"""

if OLD_MANIFEST_PLACEHOLDER in text:
    text = text.replace(OLD_MANIFEST_PLACEHOLDER, NEW_MANIFEST_SECTION)
    print("PATCH 3 (manifest section) applied.")
else:
    print("ERROR: PATCH 3 target not found.")
    raise SystemExit(1)

# ── PATCH 4: §4 Preprocessing — replace with geometry-final section ─────────
OLD_PREPROCESS = """\
## 4. Preprocessing

> [!IMPORTANT]
> The preprocessing option (A/B/C/D) is still pending user approval.
> This section will be finalised once the geometry is chosen."""

NEW_PREPROCESS = """\
## 4. Preprocessing (final — approved 2026-11-17)

> [!IMPORTANT]
> Geometry is frozen. Do NOT modify preprocessing rules after this approval.

### Primary, SA-1, SA-3

1. Load image: RGB → grayscale (mean channels); I;16 → uint8 via per-image p1/p99 clip.
2. **Pad shorter side with black to square** (centred), producing a square canvas.
3. Resize to **224 × 224** with bilinear interpolation.
4. **No CLAHE.**
5. Convert to 3-channel (R=G=B = grayscale channel).
6. ImageNet normalisation (mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])."""

if OLD_PREPROCESS in text:
    text = text.replace(OLD_PREPROCESS, NEW_PREPROCESS)
    print("PATCH 4 (preprocessing section) applied.")
else:
    # Try to find and patch the existing §4 header without the exact draft text
    import re
    # Find the §4 block up to the next ##
    m = re.search(r'## 4\. Preprocessing.*?(?=\n## )', text, re.DOTALL)
    if m:
        print(f"  Found §4 at [{m.start()}:{m.end()}]; manual replacement needed.")
        print("  WARNING: PATCH 4 not applied (old draft text not found).")
        print("  Current §4 content:")
        print(text[m.start():m.start()+500])
    else:
        print("WARNING: PATCH 4 — §4 not found. Skipping.")

# ── PATCH 5: §8 script section — add confirm-external note ───────────────────
OLD_SCRIPT = """\
### Script

```
python scripts/evaluate_external.py --tag <tag> --confirm-external
python scripts/evaluate_external.py --ensemble --confirm-external
```"""

NEW_SCRIPT = """\
### Script

```
# Preprocessing preview (no model, always safe):
python scripts/evaluate_external.py --preview

# Validation dry-run (tests code path, no external data):
python scripts/evaluate_external.py --tag <tag> --dry-run-val

# External evaluation (requires explicit flag, frozen commit, clean tree):
python scripts/evaluate_external.py --tag <tag> --confirm-external
python scripts/evaluate_external.py --ensemble --confirm-external
```"""

if OLD_SCRIPT in text:
    text = text.replace(OLD_SCRIPT, NEW_SCRIPT)
    print("PATCH 5 (script usage) applied.")
else:
    print("WARNING: PATCH 5 target not found — skipping (non-critical).")

# ── Write out ─────────────────────────────────────────────────────────────────
src.write_text(text, encoding="utf-8")
print(f"Written: {src} ({len(text)} bytes)")
