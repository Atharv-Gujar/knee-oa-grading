"""Patch docs/data_audit_external.md to v6 (exact-identity primary definition).

Run from project root:
    python scripts/patch_data_audit_v6.py
"""
from pathlib import Path

path = Path("docs/data_audit_external.md")
text = path.read_text(encoding="utf-8")

# ── PATCH 1: Grade-4 summary block (lines 44-45) ─────────────────────────────
OLD1 = (
    "Grade 4 is 206/1 650 = **12.5%** of the full dataset per expert.\n"
    "In the agreement subset (n = **1 325** after complete-linkage group-based"
    " deduplication and conflict exclusion; see §F and"
    " `docs/external_protocol.md §2`), grade 4 = 203/1 325 = **15.3%**."
    " The earlier figure of n = 1 450 (audit v3/v4) used pairwise matching;"
    " the corrected figure of **1 325** comes from complete-linkage clustering"
    " of all 3 300 original-resolution images at corr ≥ 0.98, which drops 33"
    " conflicting groups (vs the 14 pairs excluded previously)."
)
NEW1 = (
    "Grade 4 is 206/1 650 = **12.5%** of the total entry count per expert.\n"
    "\n"
    "> [!IMPORTANT]\n"
    "> Both the Expert-I and Expert-II folders contain the **same 1 579 distinct"
    " radiographs**\n"
    "> (determined by content SHA256 after the fixed 8-bit conversion;"
    " `scripts/audit_external_v6.py`).\n"
    "> The 1 650 entries per expert include 71 within-expert duplicate appearances.\n"
    "> The two label sets differ on **10 radiographs** (all G0 in the Expert-I"
    " label set, G1 in the Expert-II label set).\n"
    "> **This is not independent inter-rater agreement.** Do not describe the two"
    " label sets as\n"
    "> independent annotations. Do not write that \"Expert II reclassified\" images"
    " — state only\n"
    "> that \"the two label sets differ on these 10 radiographs\".\n"
    ">\n"
    "> Primary evaluation set n = **1 566** (exact pixel identity definition;"
    " see §6 and `docs/external_protocol.md §2`)."
    " Grade 4 = 206/1 566 = **13.2%** of the primary set."
)

if OLD1 in text:
    text = text.replace(OLD1, NEW1)
    print("PATCH 1 applied.")
else:
    print("ERROR: PATCH 1 target not found — check exact whitespace.")
    raise SystemExit(1)

# ── PATCH 2: Section 6 body ───────────────────────────────────────────────────
# Replace from the line after the heading through to (but not including) the ---
# separator before section 7.

OLD2 = (
    "### Definition (see `docs/external_protocol.md` §2 for the full protocol)\n"
    "\n"
    "All images across both experts are clustered into **duplicate groups** by"
    " pixel-verified content match using **complete linkage at normalised"
    " correlation ≥ 0.98**, computed on original 300 × 162 grayscale pixel"
    " content (not on thumbnails — resizing to 128 × 128 caused oversmoothing"
    " and spurious near-perfect correlations for unrelated images)."
    " See `scripts/audit_external_v5.py` for the implementation."
    " Each group may contain images from Expert-I, Expert-II, or both.\n"
    "\n"
    "- **Within-expert same-grade groups:** keep one representative.\n"
    "- **Cross-expert same-grade groups:** grade agrees → include in agreement subset.\n"
    "- **Any group with conflicting grades** (same image in two different grade"
    " folders, within or across experts): **excluded entirely**.\n"
    "- **Unresolvable groups** (ambiguous phash matches, impossible to verify"
    " uniquely): **excluded**.\n"
    "\n"
    "The 5 E-I cross-grade pairs and 4 E-II cross-grade pairs (some overlap"
    " the same radiograph) are excluded. The 9 expert disagreements (E-I G0 ↔"
    " E-II G1) are also excluded from the primary set.\n"
    "\n"
    "### Final evaluation set counts (complete-linkage groups, corrected;"
    " `scripts/audit_external_v5.py`)\n"
    "\n"
    "> This supersedes the earlier n = 1 450 (audit v3/v4). The corrected figure"
    " uses\n"
    "> complete-linkage clustering across all 3 300 original-resolution images.\n"
    "\n"
    "| Grade | n (primary agreement subset) |\n"
    "|-------|------------------------------|\n"
    "| 0 | 368 |\n"
    "| 1 | 426 |\n"
    "| 2 | 175 |\n"
    "| 3 | 153 |\n"
    "| 4 | 203 |\n"
    "| **Total** | **1 325** |\n"
    "\n"
    "Groups of size > 1: **1 358** (all groups)."
    " Largest group: 18 (all G2). Conflicting groups dropped: **33**.\n"
    "\n"
    "**Bootstrap unit:** duplicate group (not individual image)."
    " Images within the same group are resampled together."
    " This is equivalent to image-level bootstrap when all groups have size 1,"
    " but correctly handles retained within-expert same-grade duplicates if any"
    " remain after exclusion."
    " State explicitly: **there are no patient IDs; images from the same patient"
    " may appear as separate groups, so CIs may still be too narrow.**"
)

NEW2 = """\
### Definition (see `docs/external_protocol.md §2` for the full protocol)

Two file entries represent the **same radiograph** if and only if their pixel arrays are
identical after the fixed 8-bit conversion (content SHA256). Near-duplicates that are not
pixel-identical are **not** merged in the primary definition (they form SA-3).

Both expert folders contain the same **1 579 distinct radiographs**. The evaluation set
is built by grouping file entries by content SHA256 and classifying each radiograph:

- **Concordant**: Expert-I grade == Expert-II grade, no within-expert conflict → include in primary set.
- **Within-expert exact conflict** (same radiograph appears in ≥ 2 grade folders of one expert): **exclude**.
- **Between-expert label difference** (Expert-I grade ≠ Expert-II grade): **exclude**.

### Conflicts excluded

**Within-expert exact conflicts (3 unique radiographs, listed with all file entries):**

| Radiograph SHA (last 8) | Expert-I entry A | Grade | Expert-I entry B | Grade |
|-------------------------|------------------|-------|------------------|-------|
| …bdef9c64 | `NormalG0 (445).png` | 0 | `DoubtfulG1 (335).png` | 1 |
| …e4c6982c | `NormalG0 (291).png` | 0 | `DoubtfulG1 (330).png` | 1 |
| …83f58ec8 | `NormalG0 (433).png` | 0 | `DoubtfulG1 (339).png` | 1 |

Expert-II shares two of those same radiographs (…e4c6982c, …83f58ec8) under different filenames
(`DoubtfulG1 (336).png` and `DoubtfulG1 (345).png` respectively), producing 2 E-II within-expert
exact conflicts.

**Between-expert label differences (10 radiographs, all G0 in E-I label set, G1 in E-II label set):**

| Expert-I filename | Expert-II filename |
|-------------------|--------------------|
| `NormalG0 (3).png` | `DoubtfulG1 (2).png` |
| `NormalG0 (379).png` | `DoubtfulG1 (3).png` |
| `NormalG0 (380).png` | `DoubtfulG1 (4).png` |
| `NormalG0 (390).png` | `DoubtfulG1 (5).png` |
| `NormalG0 (442).png` | `DoubtfulG1 (6).png` |
| `NormalG0 (468).png` | `DoubtfulG1 (485).png` |
| `NormalG0 (482).png` | `DoubtfulG1 (486).png` |
| `NormalG0 (496).png` | `DoubtfulG1 (487).png` |
| `NormalG0 (504).png` | `DoubtfulG1 (488).png` |
| `NormalG0 (509).png` | `DoubtfulG1 (484).png` |

The two label sets differ on these 10 radiographs. This is **not** described as
"Expert II reclassified" images — only that the label sets differ.

### Final evaluation set counts (`scripts/audit_external_v6.py`)

> This supersedes all earlier figures (v3/v4 n = 1 450; v5 n = 1 325).
> The primary definition uses exact pixel identity, not correlation clustering.

| Grade | n (primary) | % |
|-------|-------------|---|
| 0 | 469 | 29.9 |
| 1 | 469 | 29.9 |
| 2 | 219 | 14.0 |
| 3 | 203 | 13.0 |
| 4 | 206 | 13.2 |
| **Total** | **1 566** | |

**Expert-I secondary set** = 1 566 (same radiographs, Expert-I label used).  
**Expert-II secondary set** = 1 566 (same radiographs, Expert-II label used).

**Bootstrap unit:** radiograph (content SHA256). No patient IDs available; CIs may be too narrow.\
"""

if OLD2 in text:
    text = text.replace(OLD2, NEW2)
    print("PATCH 2 applied.")
else:
    print("ERROR: PATCH 2 target not found — check exact whitespace.")
    # Print a debug snippet to help locate the issue
    import difflib
    # show first 200 chars of OLD2 vs what's in text
    idx = text.find("### Definition (see `docs/external_protocol.md`")
    if idx != -1:
        print("Found heading at index", idx)
        print("Text around it:", repr(text[idx:idx+300]))
    raise SystemExit(1)

# ── PATCH 3: §7 Limitations — update label-noise line ─────────────────────────
OLD3 = "- **Label noise** — 5 (E-I) / 4 (E-II) cross-grade duplicate pairs; excluded from evaluation.\n"
NEW3 = (
    "- **Label noise** — 3 E-I within-expert exact conflicts and 2 E-II"
    " within-expert exact conflicts (5 unique radiographs); 10 between-expert"
    " label differences; all excluded from the primary evaluation set.\n"
)
if OLD3 in text:
    text = text.replace(OLD3, NEW3)
    print("PATCH 3 applied.")
else:
    print("WARNING: PATCH 3 target not found — skipping (non-critical).")

# ── Write out ─────────────────────────────────────────────────────────────────
path.write_text(text, encoding="utf-8")
print(f"Written: {path} ({len(text)} bytes)")
