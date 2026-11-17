"""Investigate why best_corr is 0.9999 for all images."""
import numpy as np, pathlib, hashlib, collections
from PIL import Image

ROOT_E1 = pathlib.Path(
    "data/external/Digital Knee X-ray Images/"
    "Digital Knee X-ray Images/Knee X-ray Images/"
    "MedicalExpert-I/MedicalExpert-I")
ROOT_E2 = pathlib.Path(
    "data/external/Digital Knee X-ray Images/"
    "Digital Knee X-ray Images/Knee X-ray Images/"
    "MedicalExpert-II/MedicalExpert-II")
GRADE_DIRS = {0:"0Normal",1:"1Doubtful",2:"2Mild",3:"3Moderate",4:"4Severe"}
THUMB = 128

def load_thumb(path):
    img = Image.open(path)
    if img.mode == "I;16":
        raw = np.frombuffer(img.tobytes(), dtype=np.uint16).reshape(img.size[1], img.size[0])
        p1,p99 = np.percentile(raw,1), np.percentile(raw,99)
        if p99>p1:
            arr = np.clip(raw.astype(np.float32),p1,p99)
            arr = ((arr-p1)/(p99-p1)*255).astype(np.uint8)
        else:
            arr = np.zeros_like(raw,dtype=np.uint8)
        return Image.fromarray(arr,"L").resize((THUMB,THUMB), Image.LANCZOS)
    elif img.mode != "L":
        img = img.convert("L")
    return img.resize((THUMB,THUMB), Image.LANCZOS)

records = []
for expert,root in [(1,ROOT_E1),(2,ROOT_E2)]:
    for grade,dname in GRADE_DIRS.items():
        for p in sorted((root/dname).glob("*.png")):
            sha = hashlib.sha256(p.read_bytes()).hexdigest()
            records.append({"expert":expert,"grade":grade,"fname":p.name,"path":p,"sha":sha})

N = len(records)
sha_set = set(r["sha"] for r in records)
sha_e1 = set(r["sha"] for r in records if r["expert"]==1)
sha_e2 = set(r["sha"] for r in records if r["expert"]==2)
shared = sha_e1 & sha_e2
print(f"Total images: {N}")
print(f"Unique SHA256: {len(sha_set)}  (duplicates: {N - len(sha_set)})")
print(f"SHA256 in both experts: {len(shared)}")
print(f"SHA256 E-I only: {len(sha_e1-sha_e2)}")
print(f"SHA256 E-II only: {len(sha_e2-sha_e1)}")

# Check image actual dimensions
p0 = records[0]["path"]
img0 = Image.open(p0)
print(f"\nSample image[0]: {records[0]['fname']}, mode={img0.mode}, size={img0.size}")

p500 = records[500]["path"]
img500 = Image.open(p500)
print(f"Sample image[500]: {records[500]['fname']}, mode={img500.mode}, size={img500.size}")

# Compute thumb for two images known to be from different experts/grades
# and check direct correlation
def thumb_vec(path):
    arr = np.array(load_thumb(path), dtype=np.float32)
    v = arr.flatten() - arr.mean()
    n = np.linalg.norm(v)
    return v/n if n>0 else v

# Pick clearly different images: E1-G0 (1st) vs E2-G4 (last)
r_a = next(r for r in records if r["expert"]==1 and r["grade"]==0)
r_b = next(r for r in records if r["expert"]==2 and r["grade"]==4)
va = thumb_vec(r_a["path"])
vb = thumb_vec(r_b["path"])
corr_ab = float(np.dot(va,vb))
print(f"\nCorrelation between E1-G0 '{r_a['fname']}' and E2-G4 '{r_b['fname']}': {corr_ab:.6f}")
sha_match = r_a["sha"] == r_b["sha"]
print(f"SHA256 match: {sha_match}")

# Look at actual image dimensions for external images
dims = set()
for r in records[:20]:
    img = Image.open(r["path"])
    dims.add((img.mode, img.size))
print(f"\nDistinct (mode, size) in first 20 images: {dims}")

# Is the issue that images are very small (< THUMB) and thus become degenerate?
# Check the ACTUAL image content variance
arr0 = np.array(Image.open(records[0]["path"]))
arr500 = np.array(Image.open(records[500]["path"]))
print(f"\nImage[0] shape={arr0.shape}, unique_vals={len(np.unique(arr0))}, var={arr0.var():.2f}")
print(f"Image[500] shape={arr500.shape}, unique_vals={len(np.unique(arr500))}, var={arr500.var():.2f}")

# Try computing corr on a few known different images WITHOUT thumb resize
# using their actual raw pixels
def flat_corr(a, b):
    fa = a.astype(np.float32).flatten()
    fb = b.astype(np.float32).flatten()
    fa -= fa.mean(); fb -= fb.mean()
    na, nb = np.linalg.norm(fa), np.linalg.norm(fb)
    if na==0 or nb==0: return 0.0
    return float(np.dot(fa,fb)/(na*nb))

r_e1g0_1 = records[0]
r_e1g0_2 = records[1]
arr1 = np.array(Image.open(r_e1g0_1["path"]).convert("L"))
arr2 = np.array(Image.open(r_e1g0_2["path"]).convert("L"))
print(f"\nRaw corr between img[0] and img[1] (same expert same grade different image):")
print(f"  {flat_corr(arr1, arr2):.6f}")
print(f"  img[0]={r_e1g0_1['fname']}, img[1]={r_e1g0_2['fname']}")
print(f"  SHA match: {r_e1g0_1['sha']==r_e1g0_2['sha']}")

r_e1g4 = next(r for r in records if r["expert"]==1 and r["grade"]==4)
arr4 = np.array(Image.open(r_e1g4["path"]).convert("L"))
print(f"\nRaw corr between img[0] (E1 G0) and first E1-G4:")
print(f"  {flat_corr(arr1, arr4):.6f}")
print(f"  G0: {r_e1g0_1['fname']}  G4: {r_e1g4['fname']}")
