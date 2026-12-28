"""Frontend part of the SSD session identity. Never read a user-supplied digest."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from serve import dsv41_kind, hy4_kind, inkling_kind, muse_kind, nemochonk_kind
from strata_control import user_args


KEY = "STRATA_SPILL_FRONTEND_SHA256"


def _digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as src:
        for chunk in iter(lambda: src.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def configure(cfg, env, fallback_template, args=None):
    """Pass an identity to this child only. Missing input disables disk reuse, not inference."""
    env.pop(KEY, None)
    muse = muse_kind.is_muse(cfg)
    if args is None:
        args = (muse_kind.engine_args(cfg, announce=False) if muse and cfg.get("args") is not None else
                user_args.merge(cfg.get("args", []), user_args.capture(cfg)))
    options = {g[0]: g[1:] for g in user_args.groups(args) if g}
    q36 = cfg.get("arch") == "qwen35moe"
    ink = inkling_kind.is_inkling(cfg)
    ds4 = dsv41_kind.is_dsv41(cfg)
    hy4_gguf = cfg.get("arch") == "hy4-flash"
    native = ink or ds4 or hy4_gguf or hy4_kind.is_hy4(cfg) or nemochonk_kind.is_nemochonk(cfg)
    if native or muse:
        if ds4:
            if env.get("STRATA_DS4_SLOT_KEEP", "0") == "0" or env.get("STRATA_DS4_SLOT_CAP") == "0":
                return
        else:
            directory = ("--kv-spill-dir" if muse else
                         "--conversation-spill-dir" if hy4_gguf else "--conversation-cache-dir")
            if not options.get(directory):
                return
        # Without a key these native engines accept direct token-ID clients.
        # A failed server fingerprint must never fall back to that namespace.
        env[KEY] = "invalid"
    else:
        if q36 and not (options.get("--conversation-spill-dir") and options.get("--conversation-spill-mib")):
            return
        # Q36 uses its native slot ring, not the main engine's RAM cache.
        if options.get("--conversation-spill-mib") == ["0"] or (
                not q36 and options.get("--conversation-cache-mib") == ["0"]):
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
    cwd = Path(cfg.get("cwd") or ".")
    if ink and options.get("--vision"):
        files["vision"] = cwd / options["--vision"][0]
        preprocess["reader"] = (options.get("--vision-reader") or [env.get("STRATA_INK_VISION_READER", "auto")])[0]
    if ds4:
        for key in ("--engram-meta", "--mmproj", "--dspark-gguf", "--dspark"):
            value = (options.get(key) or [""])[0]
            if value and value not in ("auto", "on", "off", "none"):
                files[key] = cwd / value
    # Glimmer fingerprints the actual --mmproj file alongside its weights.
    reader = options.get("--mmproj") or (options.get("--vision") if not ds4 else None)
    if isinstance(vision, dict) and (reader if native or muse else vision.get("mmproj")):
        if not muse and not native:
            files["projector"] = cwd / vision["mmproj"]
        for k in ("gpu", "max_tokens", "min_tokens"):
            if k in vision:
                preprocess[k] = vision[k]
    try:
        identities = {key: _digest(path) for key, path in files.items()}
    except (OSError, ValueError):
        return
    # Engine fingerprints cover weights, actual stage layout, RoPE, KV type
    # and drafter. Include numeric controls but not paths or cache budgets.
    numerical = {k: v for k, v in options.items() if k in {
        "--prefill", "--prompt-cache-every", "--deterministic", "--pcie-frac",
        "--pcie-mode", "--adapt-every", "--spec", "--draft-conf"}}
    switches = {k: v for k, v in env.items() if k.startswith((
        "STRATA_PREFILL_", "STRATA_PF_", "STRATA_SPEC_", "STRATA_QSA_",
        "STRATA_HC_", "STRATA_ROUTE_", "STRATA_ADAPT_", "STRATA_VERIFY_STAGING_"))}
    if muse and "--prefill-chunk" in options:
        numerical["--prefill-chunk"] = options["--prefill-chunk"]
    if native:
        numerical.update({k: v for k, v in options.items() if k in {
            "--vision-mode", "--prefill-chunk", "--kv", "--chunk", "--draft", "--mtp"}})
    if q36:
        switches.update({k: v for k, v in env.items() if k.startswith("STRATA_Q36_")})
        numerical.update({k: v for k, v in options.items() if k in {
            "--chunk", "--kv", "--peer-device", "--expert-vram", "--hybrid-rows", "--mtp",
            "--cpu-threads", "--pool-workers", "--no-graph", "--batch-mtp"}})
    if preprocess:
        identities["picture_options"] = preprocess
    data = json.dumps([1, identities, numerical, switches], sort_keys=True, separators=(",", ":"))
    env[KEY] = hashlib.sha256(data.encode()).hexdigest()
