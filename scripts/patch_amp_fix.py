"""Fix two issues in evaluate_external.py:
1. BFloat16 error on CPU: autocast on CPU emits bfloat16 since PyTorch 2.x.
   Fix: disable AMP on CPU, and add .float() guard before .numpy() everywhere.
2. Remove import of unused yaml/cfg from main() after prior patch.
"""
import pathlib

src = pathlib.Path("scripts/evaluate_external.py")
text = src.read_text(encoding="utf-8")

FIXES = [
    # Fix 1a: collect_logits_external — disable AMP on CPU, add .float()
    (
        "    for start in range(0, len(items), batch_size):\n"
        "        batch_items = items[start:start + batch_size]\n"
        "        tensors = []\n"
        "        for item in batch_items:\n"
        "            gray = load_as_uint8(Path(item[\"path\"]))\n"
        "            rgb  = preprocess_fn(gray)\n"
        "            tensors.append(to_tensor(rgb))\n"
        "\n"
        "        batch_t = torch.tensor(np.stack(tensors)).to(device)\n"
        "        with torch.no_grad():\n"
        "            with torch.autocast(device_type=device.type, enabled=amp_enabled):\n"
        "                logits = model(batch_t)\n"
        "        all_logits.append(logits.cpu().numpy())",
        # replacement:
        "    # Disable AMP on CPU: PyTorch 2.x autocast on CPU emits bfloat16\n"
        "    # which cannot be converted to numpy directly.\n"
        "    _amp = amp_enabled and device.type == \"cuda\"\n"
        "    for start in range(0, len(items), batch_size):\n"
        "        batch_items = items[start:start + batch_size]\n"
        "        tensors = []\n"
        "        for item in batch_items:\n"
        "            gray = load_as_uint8(Path(item[\"path\"]))\n"
        "            rgb  = preprocess_fn(gray)\n"
        "            tensors.append(to_tensor(rgb))\n"
        "\n"
        "        batch_t = torch.tensor(np.stack(tensors)).to(device)\n"
        "        with torch.no_grad():\n"
        "            with torch.autocast(device_type=device.type, enabled=_amp):\n"
        "                logits = model(batch_t)\n"
        "        all_logits.append(logits.float().cpu().numpy())",
    ),
    # Fix 1b: dry_run_val — disable AMP on CPU, add .float()
    (
        "                with torch.autocast(device_type=device.type, enabled=True):\n"
        "                    out = model(imgs)\n"
        "                logits_list.append(out.cpu().numpy())",
        "                _amp_dv = device.type == \"cuda\"\n"
        "                with torch.autocast(device_type=device.type, enabled=_amp_dv):\n"
        "                    out = model(imgs)\n"
        "                logits_list.append(out.float().cpu().numpy())",
    ),
]

n = 0
for old, new in FIXES:
    if old in text:
        text = text.replace(old, new)
        n += 1
        print(f"Fix {n} applied.")
    else:
        print(f"Fix {n+1} NOT FOUND — checking first 60 chars in file...")
        idx = text.find(old[:50])
        print(f"  Substring found at index: {idx}")

src.write_text(text, encoding="utf-8")
print(f"Written: {src} ({n}/{len(FIXES)} fixes applied, {len(text)} bytes)")
