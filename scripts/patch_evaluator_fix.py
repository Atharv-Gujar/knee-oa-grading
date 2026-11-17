"""Fix evaluate_external.py: load per-tag config from run dir, fix get_dataloaders call."""
import pathlib

src = pathlib.Path("scripts/evaluate_external.py")
text = src.read_text(encoding="utf-8")

FIXES = [
    # Fix 1: _run_single_or_ensemble signature + model loading
    (
        "def _run_single_or_ensemble(\n"
        "    tags: list[str],\n"
        "    is_ensemble: bool,\n"
        "    all_sets: dict[str, list[dict]],\n"
        "    device,\n"
        "    cfg,\n"
        "    batch_size: int,\n"
        "    out_base: Path,\n"
        "    commit: str,\n"
        "    ts: str,\n"
        ") -> None:\n"
        "    import torch\n"
        "    import yaml\n"
        "    from scipy.special import softmax as sp_softmax\n"
        "\n"
        "    sys.path.insert(0, str(PROJECT_ROOT))\n"
        "    from src.models import create_model\n"
        "\n"
        "    # Load all models\n"
        "    models_T = []\n"
        "    for tag in tags:\n"
        "        verify_checkpoint(tag)\n"
        '        model = create_model(cfg)\n'
        '        ckpt  = torch.load(RUNS_DIR / tag / "best.pt", map_location=device)\n'
        '        state = ckpt.get("model_state_dict", ckpt)\n'
        "        model.load_state_dict(state)\n"
        "        model.to(device).eval()\n"
        "        T = load_temperature(tag)\n"
        "        models_T.append((model, T))",
        # replacement:
        "def _run_single_or_ensemble(\n"
        "    tags: list[str],\n"
        "    is_ensemble: bool,\n"
        "    all_sets: dict[str, list[dict]],\n"
        "    device,\n"
        "    batch_size: int,\n"
        "    out_base: Path,\n"
        "    commit: str,\n"
        "    ts: str,\n"
        ") -> None:\n"
        "    import torch\n"
        "    import yaml\n"
        "    from scipy.special import softmax as sp_softmax\n"
        "\n"
        "    sys.path.insert(0, str(PROJECT_ROOT))\n"
        "    from src.models import create_model\n"
        "\n"
        "    # Load all models (each with its own run-dir config)\n"
        "    models_T = []\n"
        "    for tag in tags:\n"
        "        verify_checkpoint(tag)\n"
        '        tag_cfg = yaml.safe_load((RUNS_DIR / tag / "config.yaml").read_text())\n'
        '        model = create_model(tag_cfg)\n'
        '        ckpt  = torch.load(RUNS_DIR / tag / "best.pt", map_location=device)\n'
        '        state = ckpt.get("model_state_dict", ckpt)\n'
        "        model.load_state_dict(state)\n"
        "        model.to(device).eval()\n"
        "        T = load_temperature(tag)\n"
        "        models_T.append((model, T))",
    ),
    # Fix 2: remove cfg= from call site
    (
        "    _run_single_or_ensemble(\n"
        "        tags=tags,\n"
        "        is_ensemble=is_ensemble,\n"
        "        all_sets=all_sets,\n"
        "        device=device,\n"
        "        cfg=cfg,\n"
        "        batch_size=args.batch_size,\n"
        "        out_base=out_base,\n"
        "        commit=commit,\n"
        "        ts=ts,\n"
        "    )",
        "    _run_single_or_ensemble(\n"
        "        tags=tags,\n"
        "        is_ensemble=is_ensemble,\n"
        "        all_sets=all_sets,\n"
        "        device=device,\n"
        "        batch_size=args.batch_size,\n"
        "        out_base=out_base,\n"
        "        commit=commit,\n"
        "        ts=ts,\n"
        "    )",
    ),
    # Fix 3: remove yaml/cfg load from main()
    (
        "    import torch\n"
        "    import yaml\n"
        '    with open(PROJECT_ROOT / "configs" / "base.yaml") as f:\n'
        "        cfg = yaml.safe_load(f)\n"
        '    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")\n'
        '    print(f"[DEVICE] {device}")\n'
        "\n"
        "    _run_single_or_ensemble(",
        "    import torch\n"
        '    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")\n'
        '    print(f"[DEVICE] {device}")\n'
        "\n"
        "    _run_single_or_ensemble(",
    ),
    # Fix 4: dry_run_val - fix dataloaders and model loading
    (
        '    with open(PROJECT_ROOT / "configs" / "base.yaml") as f:\n'
        "        cfg = yaml.safe_load(f)\n"
        "\n"
        '    _, val_loader, _ = get_dataloaders(cfg, data_root=str(PROJECT_ROOT / "data" / "raw"))\n'
        '    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")\n'
        '    print(f"[DEVICE] {device}")\n'
        "\n"
        "    all_scaled = []\n"
        "    for tag in tags:\n"
        "        model = create_model(cfg)\n"
        '        ckpt  = torch.load(RUNS_DIR / tag / "best.pt", map_location=device)\n'
        '        state = ckpt.get("model_state_dict", ckpt)\n'
        "        model.load_state_dict(state)",
        "    # Use first tag's config for dataloading; all share the same data setup\n"
        '    first_cfg = yaml.safe_load((RUNS_DIR / tags[0] / "config.yaml").read_text())\n'
        "    loaders   = get_dataloaders(first_cfg)\n"
        '    val_loader = loaders["val"]\n'
        '    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")\n'
        '    print(f"[DEVICE] {device}")\n'
        "\n"
        "    all_scaled = []\n"
        "    for tag in tags:\n"
        '        tag_cfg = yaml.safe_load((RUNS_DIR / tag / "config.yaml").read_text())\n'
        "        model = create_model(tag_cfg)\n"
        '        ckpt  = torch.load(RUNS_DIR / tag / "best.pt", map_location=device)\n'
        '        state = ckpt.get("model_state_dict", ckpt)\n'
        "        model.load_state_dict(state)",
    ),
]

n_applied = 0
for old, new in FIXES:
    if old in text:
        text = text.replace(old, new)
        n_applied += 1
        print(f"Fix {n_applied} applied.")
    else:
        print(f"Fix {n_applied+1} NOT FOUND — checking substring...")
        # debug: show first 60 chars of old
        idx = text.find(old[:40])
        print(f"  First 40 chars found at: {idx}")

src.write_text(text, encoding="utf-8")
print(f"Written: {src} ({len(text)} bytes), {n_applied}/{len(FIXES)} fixes applied.")
