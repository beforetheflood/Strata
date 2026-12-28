"""Two separate CUDA processes, one synthetic prompt. Run inside a GPU allocation."""
import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import tempfile


async def request(args, root, restart):
    command = [args.engine, "--model", args.model, "--serve", "--kv-spill-dir", str(root),
               "--ctx", str(args.ctx), "--parallel", str(args.parallel), "--gpus", str(args.gpus)]
    if args.draft:
        command.extend(["--draft", args.draft])
    if args.mmproj:
        command.extend(["--mmproj", args.mmproj, "--image-cache-dir", str(root / "images")])
    if args.split_layer:
        command.extend(["--split-layer", str(args.split_layer)])
    # This client sends raw IDs without a tokenizer or template. Bind the
    # split fixture to its actual renderer instead of a production frontend.
    env = dict(os.environ, STRATA_SPILL_FRONTEND_SHA256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    ids = [100 + (i * 7) % 83 for i in range(args.tokens)]
    slot = args.parallel - 1 if restart and args.batch else 0
    fields = ["BGEN", str(slot)] if args.batch else ["GEN"]
    fields.extend([str(args.output), "temperature=0", "seed=42", "cache_prompt=1", "ignore_eos=1"])
    if args.image:
        fields.append("image=" + args.image)
        ids.insert(1, 200092)
    fields.append(",".join(map(str, ids)))
    p = await asyncio.create_subprocess_exec(*command, env=env, stdin=asyncio.subprocess.PIPE,
                                             stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
    result = {"slot": slot, "tokens": [], "resume": 0, "saved": False, "restored": False}
    try:
        while raw := await p.stdout.readline():
            line = raw.decode(errors="replace").strip()
            print(line, flush=True)
            if line.startswith("READY "):
                p.stdin.write((" ".join(fields) + "\n").encode())
                await p.stdin.drain()
            elif line.startswith("ERR"):
                raise RuntimeError(line)
            elif line.startswith("glimmer spill: saved "):
                result["saved"] = True
            elif line.startswith("glimmer spill: restored "):
                result["restored"] = True
            elif line.startswith(("T ", "BT ")):
                result["tokens"].append(int(line.split()[-1]))
            elif line.startswith("RESUME "):
                result["resume"] = int(line.split()[1])
            elif line.startswith("DONE "):
                result["prompt"] = int(line.split()[2])
                if not args.batch:
                    break
            elif line.startswith("BDONE ") or (line.startswith("BADM ") and line.endswith(" 0")):
                break
        else:
            raise RuntimeError(f"engine stopped before completion, exit={await p.wait()}")
        p.stdin.write(b"QUIT\n")
        rest, _ = await p.communicate()
        if rest:
            print(rest.decode(errors="replace"), flush=True)
        if p.returncode:
            raise RuntimeError(f"engine failed, exit={p.returncode}")
    finally:
        if p.returncode is None:
            p.kill()
            await p.wait()
    return result


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for opt in ("engine", "model", "draft", "mmproj", "image", "work"):
        parser.add_argument("--" + opt, required=opt in {"engine", "model", "work"})
    parser.add_argument("--parallel", type=int, default=1)
    parser.add_argument("--gpus", type=int, default=1)
    parser.add_argument("--split-layer", type=int)
    parser.add_argument("--ctx", type=int, default=4096)
    parser.add_argument("--tokens", type=int, default=513)
    parser.add_argument("--output", type=int, default=16)
    parser.add_argument("--batch", action="store_true")
    parser.add_argument("--timeout", type=int, default=240)
    args = parser.parse_args()
    if args.image and (not args.mmproj or args.batch or any(c.isspace() for c in args.image)):
        parser.error("images need --mmproj, GEN mode, and a path without whitespace")
    if args.gpus > 1 and args.parallel > 1:
        parser.error("Glimmer requires single-device paged batching")
    with tempfile.TemporaryDirectory(dir=args.work, prefix="glimmer-") as name:
        root = Path(name)
        cold, resumed = [await asyncio.wait_for(request(args, root, restart), args.timeout)
                         for restart in (False, True)]
        print(json.dumps({"cold": cold, "resumed": resumed}), flush=True)
        if (cold["resume"] or not cold["saved"] or not resumed["restored"] or
                resumed["resume"] != cold["prompt"] - 1 or resumed["prompt"] != cold["prompt"] or
                not cold["tokens"] or resumed["tokens"] != cold["tokens"]):
            raise RuntimeError("SSD save, replay boundary or greedy token mismatch")


if __name__ == "__main__":
    asyncio.run(main())
