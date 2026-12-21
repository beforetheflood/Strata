"""Frontend part of the layer-split session identity. Never read a user-supplied digest."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from strata_control import user_args


KEY = "STRATA_SPILL_FRONTEND_SHA256"


def _digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as src:
        for chunk in iter(lambda: src.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def configure(cfg, env, fallback_template):
    """Pass an identity to this child only. Missing input disables split spill, not inference."""
    env.pop(KEY, None)
    args = user_args.merge(cfg.get("args", []), user_args.capture(cfg))
    options = {g[0]: g[1:] for g in user_args.groups(args) if g}
    if any(options.get(k) == ["0"] for k in ("--conversation-cache-mib", "--conversation-spill-mib")):
        return
    # Same fallback as the engine. Do not hash a projector on launches
    # which cannot use spill in the first place.
    pack = options.get("--pack") or [""]
    if "--conversation-spill-dir" not in options and Path(pack[0]).parent.name != "packs":
        return
    root = cfg.get("tokenizer")
    if not root:
        return
    root = Path(root)
    files = {name: root / name for name in ("vocab.json", "merges.txt", "token_type.json")}
    if (root / "tokenizer.json").exists():
        files["tokenizer.json"] = root / "tokenizer.json"
    template = root / "chat_template.jinja"
    files["template"] = template if template.exists() else fallback_template
    vision = cfg.get("vision")
    preprocess = {}
    if isinstance(vision, dict) and vision.get("mmproj"):
        cwd = Path(cfg.get("cwd") or ".")
        files["projector"] = cwd / vision["mmproj"]
        for k in ("gpu", "max_tokens", "min_tokens"):
            if k in vision:
                preprocess[k] = vision[k]
    try:
        identities = {key: _digest(path) for key, path in files.items()}
    except OSError:
        return
    # Engine fingerprints cover weights, actual stage layout, RoPE, KV type
    # and drafter. Include numeric controls but not paths or cache budgets.
    numerical = {k: v for k, v in options.items() if k in {
        "--prefill", "--prompt-cache-every", "--deterministic", "--pcie-frac",
        "--pcie-mode", "--adapt-every", "--spec", "--draft-conf"}}
    switches = {k: v for k, v in env.items() if k.startswith((
        "STRATA_PREFILL_", "STRATA_PF_", "STRATA_SPEC_", "STRATA_QSA_",
        "STRATA_HC_", "STRATA_ROUTE_", "STRATA_ADAPT_", "STRATA_VERIFY_STAGING_"))}
    if preprocess:
        identities["picture_options"] = preprocess
    data = json.dumps([1, identities, numerical, switches], sort_keys=True, separators=(",", ":"))
    env[KEY] = hashlib.sha256(data.encode()).hexdigest()
