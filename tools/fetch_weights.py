#!/usr/bin/env python3
"""Fetch a public HuggingFace model's files with the standard library.

Written for the Match 3 build host (Little PC WSL): downloads every
sibling of the named repo into the target dir, skipping files already
complete, with per-file retries. No auth (public, ungated repo).
Progress is appended to fetch.log in the target dir.
"""
import json
import os
import sys
import time
import urllib.request

REPO = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen2.5-VL-3B-Instruct"
DEST = sys.argv[2]
os.makedirs(DEST, exist_ok=True)
LOG = os.path.join(DEST, "fetch.log")


def log(msg: str) -> None:
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(LOG, "a") as fh:
        fh.write(line + "\n")


api = f"https://huggingface.co/api/models/{REPO}"
with urllib.request.urlopen(api, timeout=60) as r:
    meta = json.load(r)
files = [s["rfilename"] for s in meta["siblings"]
         if not s["rfilename"].startswith(".")]
log(f"{REPO}: {len(files)} files -> {DEST}")
for name in files:
    url = f"https://huggingface.co/{REPO}/resolve/main/{name}"
    out = os.path.join(DEST, name)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    for attempt in range(5):
        try:
            req = urllib.request.Request(url, method="HEAD")
            with urllib.request.urlopen(req, timeout=60) as r:
                size = int(r.headers.get("Content-Length") or 0)
            if size and os.path.exists(out) \
                    and os.path.getsize(out) == size:
                log(f"skip (complete) {name} {size/1e9:.2f} GB")
                break
            log(f"get {name} {size/1e9:.2f} GB (try {attempt+1})")
            tmp = out + ".part"
            done = os.path.getsize(tmp) if os.path.exists(tmp) else 0
            req = urllib.request.Request(url)
            if done:
                req.add_header("Range", f"bytes={done}-")
            with urllib.request.urlopen(req, timeout=120) as r, \
                    open(tmp, "ab") as fh:
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    fh.write(chunk)
            os.replace(tmp, out)
            log(f"done {name} {os.path.getsize(out)/1e9:.2f} GB")
            break
        except Exception as exc:  # noqa: BLE001
            log(f"retry {name}: {exc!r}")
            time.sleep(10)
    else:
        log(f"FAILED {name} after retries")
        sys.exit(1)
log("ALL FILES COMPLETE")
