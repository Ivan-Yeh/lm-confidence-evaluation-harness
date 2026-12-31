#!/usr/bin/env python3
"""Restore the packed results. Needs only the Python standard library (3.8+); nothing to install.

    python data_archive/unpack.py --list                         # units, sizes
    python data_archive/unpack.py --dest /hdd/ivny               # everything (24 GB); the scripts expect this location
    python data_archive/unpack.py --dest X --only 1_current      # one group, or any part of a unit name; repeatable
    python data_archive/unpack.py --dest X --path calibration_performance.csv   # only files whose path contains this text
    python data_archive/unpack.py --verify                       # checks the archives themselves, writes nothing

Checks every checksum. A file that already exists with the right content is kept; one with other content is reported and left alone unless --force."""
import argparse, collections, csv, hashlib, io, lzma, os, sys, tarfile, tempfile
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))


def sha(f):
    h = hashlib.sha256()
    with open(f, "rb") as s:
        for c in iter(lambda: s.read(2**22), b""): h.update(c)
    return h.hexdigest()


class Joined(io.RawIOBase):
    """The parts of one archive as a single stream."""
    def __init__(self, names): self.names, self.f = list(names), None
    def readable(self): return True
    def readinto(self, b):
        while True:
            if self.f is None:
                if not self.names: return 0
                self.f = open(self.names.pop(0), "rb")
            n = self.f.readinto(b)
            if n: return n
            self.f.close(); self.f = None


def read(name): 
    with open(os.path.join(HERE, name), newline="") as f: return list(csv.DictReader(f))


def one(t):
    """Extract from one archive: want = {member: [(target path, sha256), ...]}."""
    unit, parts, want, dest, force = t; problems, wrote, kept = [], 0, 0
    try:
        for f, h in parts:
            if not os.path.exists(f) or sha(f) != h: return unit, 0, 0, [f"{f}: missing or damaged (Git LFS pointer or incomplete clone?)"]
        todo = {}
        for m, L in want.items():
            keep = []
            for p, h in L:
                q = os.path.join(dest, p)
                if os.path.lexists(q) and os.path.isfile(q) and sha(q) == h: kept += 1
                elif os.path.lexists(q) and not force: problems.append(f"{p}: exists with other content, left alone")
                else: keep.append((q, h))
            if keep: todo[m] = keep
        if todo:
            with lzma.open(io.BufferedReader(Joined([f for f, _ in parts]), 2**20)) as z, tarfile.open(fileobj=z, mode="r|") as tar:
                for i in tar:
                    if i.name not in todo: continue
                    L = todo.pop(i.name); tmps = []
                    for q, _ in L:
                        os.makedirs(os.path.dirname(q), exist_ok=True); fd, n = tempfile.mkstemp(dir=os.path.dirname(q)); tmps.append((os.fdopen(fd, "wb"), n, q))
                    s, h = tar.extractfile(i), hashlib.sha256()
                    for c in iter(lambda: s.read(2**22), b""):
                        h.update(c)
                        for o, _, _ in tmps: o.write(c)
                    for (o, n, q), (_, want_h) in zip(tmps, L):
                        o.close()
                        if h.hexdigest() != want_h: os.remove(n); problems.append(f"{q}: checksum differs"); continue
                        os.chmod(n, 0o644); os.utime(n, (i.mtime, i.mtime)); os.replace(n, q); wrote += 1
                    if not todo: break
            problems += [f"{m}: not in the archive" for m in todo]
    except Exception as e: problems.append(f"{unit}: {e!r}")
    return unit, wrote, kept, problems


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--dest"); a.add_argument("--only", action="append", default=[]); a.add_argument("--path", action="append", default=[])
    a.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1)); a.add_argument("--force", action="store_true"); a.add_argument("--list", action="store_true"); a.add_argument("--verify", action="store_true")
    a = a.parse_args(); A = read("archives.csv"); F = read("files.csv"); parts = collections.defaultdict(list)
    for r in A: parts[r["unit"]].append((os.path.join(HERE, r["file"]), r["sha256"]))
    away = {u for u in parts if u.startswith("3_raw_gemma") and not any(os.path.exists(f) for f, _ in parts[u])}   # not on GitHub, see README.md
    if away: print("3_raw_gemma is not in this copy (it is not on GitHub, see README.md); skipping it")
    A = [r for r in A if r["unit"] not in away]; F = [r for r in F if r["stored_in"] not in away]; parts = {u: p for u, p in parts.items() if u not in away}
    if a.list:
        n = collections.Counter(r["unit"] for r in F)
        for u in parts:
            q = [r for r in A if r["unit"] == u]; print(f"{u:62s} {n[u]:5d} files {int(q[0]['unpacked_bytes'])/1e6:8.0f} MB, packed {sum(int(r['bytes']) for r in q)/1e6:6.1f} MB")
        return
    if a.verify:
        bad = [f for u in parts for f, h in parts[u] if not os.path.exists(f) or sha(f) != h]; print("\n".join(bad) or f"all {len(A)} archive files are intact"); sys.exit(bool(bad))
    if not a.dest: sys.exit("say where to unpack: --dest /hdd/ivny, or any empty folder")
    W = collections.defaultdict(lambda: collections.defaultdict(list)); total = 0; links = [r for r in F if r["bytes"] == "link"]
    for r in F:
        if r["bytes"] == "link" or (a.only and not any(x in r["unit"] for x in a.only)) or (a.path and not any(x in r["path"] for x in a.path)): continue
        W[r["stored_in"]][r["stored_as"]].append((r["path"], r["sha256"])); total += int(r["bytes"])
    if not W: sys.exit("nothing matches; see --list")
    os.makedirs(a.dest, exist_ok=True); s = os.statvfs(a.dest)
    if s.f_bavail * s.f_frsize < total * 1.05: sys.exit(f"not enough free space in {a.dest}: {total/1e9:.1f} GB needed")
    print(f"{sum(len(L) for w in W.values() for L in w.values())} files, {total/1e9:.2f} GB, from {len(W)} archives", flush=True); w = k = 0; bad = []
    with ProcessPoolExecutor(a.jobs) as ex:
        for u, x, y, p in ex.map(one, [(u, parts[u], {m: L for m, L in v.items()}, a.dest, a.force) for u, v in W.items()]):
            w += x; k += y; bad += p; print(f"  {u}: {x} written, {y} already there" + (f", {len(p)} PROBLEMS" if p else ""), flush=True)
    for r in links:   # recreated only when the target was unpacked
        q = os.path.join(a.dest, r["path"])
        if not os.path.lexists(q) and os.path.isdir(os.path.dirname(q)) and os.path.exists(os.path.join(os.path.dirname(q), r["sha256"])): os.symlink(r["sha256"], q)
    print(f"DONE: {w} written, {k} already there, {len(bad)} problems"); print("\n".join(bad)); sys.exit(bool(bad))


if __name__ == "__main__": main()
