#!/usr/bin/env python3
"""Pack the result folders of /hdd/ivny into archives small enough for GitHub. Needs only the Python standard library.

    python data_archive/pack.py --src /hdd/ivny            # rebuilds every archive, files.csv and archives.csv
    python data_archive/pack.py --src /hdd/ivny --check    # lists the units, what is left out, and possible secrets; writes nothing

Each unit (see UNITS) becomes <group>/<unit>.tar.xz. An archive over LIMIT is cut into .part00, .part01, ... Identical files are stored once.
files.csv: every file, its checksum, and the archive that holds it. archives.csv: every archive. unpack.py reads both."""
import argparse, collections, csv, hashlib, io, json, lzma, os, re, sys, tarfile
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
LIMIT = 48 * 2**20          # GitHub warns above 50 MB and refuses above 100 MB
V2 = "lc_prompt_v2"
# First match wins. (pattern on the path relative to --src, archive name). Order also decides which copy of a duplicate is the stored one.
UNITS = [
    (rf"{V2}/(?:[^/]+\.csv|followup/[^/]+\.csv|hedged_test/.*|appendix/(?:[^/]+\.csv|hedged_test/.*))$", "1_current/metric_summaries"),
    (rf"{V2}/appendix/direct_qa_in_domain_calibration/([^/]+)/", r"1_current/ralc_in_domain_final_metrics__\1"),
    (rf"{V2}/appendix/direct_qa_cross_domain_calibration/([^/]+)/", r"1_current/ralc_cross_domain_final_metrics__\1"),
    (rf"{V2}/direct_qa_in_domain_calibration/([^/]+)/", r"1_current/ralc_in_domain__\1"),
    (rf"{V2}/direct_qa_cross_domain_calibration/([^/]+)/", r"1_current/ralc_cross_domain__\1"),
    (rf"{V2}/results/([^/]+)/([^/]+)/", r"1_current/qa__\1__\2"),
    (rf"{V2}/before(?:30)?/", "1_current/original_answer_scores"),
    (rf"{V2}/scalar_baseline/", "1_current/scalar_baseline"),
    (rf"{V2}/followup/rescore/", "1_current/repeats_original_ralc_scalar"),
    (rf"{V2}/followup/hedged_rescore/", "1_current/repeats_hedged_qa"),
    (rf"{V2}/followup/regrade/", "1_current/correctness_regrades"),
    (rf"{V2}/followup/beta_rerun/rewrites_scores\.pkl$", "1_current/beta_guided_five_runs"),
    (rf"{V2}/followup/beta_rerun/", "1_current/beta_guided_raw_outputs"),
    (rf"{V2}/followup/beta_(?:grade|entail)/", "1_current/beta_guided_grades_entailment"),
    (rf"{V2}/(?:prompt_test|res|why_cross)/", "1_current/prompt_tests_and_side_checks"),
    (rf"{V2}/gemma_cache/", "1_current/gemma_answers"),
    (rf"{V2}/archive_unshuffled_promptA/direct_qa_", "2_superseded/first_rerun_unshuffled__calibration"),
    (rf"{V2}/archive_unshuffled_promptA/", "2_superseded/first_rerun_unshuffled__other"),
    (r"direct_qa_in_domain_calibration/", "2_superseded/april_in_domain"),
    (r"direct_qa_cross_domain_calibration/([^/]+)/", r"2_superseded/april_cross_domain__\1"),
    (r"direct_qa_in_domain_calibration_top_k_ablation/", "2_superseded/april_top_k_ablation"),
    (r"results/", "2_superseded/gemma_old_judge_prompt"),
    (r"together_batches/[^/]+/(\w)[^/]*\.(?:in|out)put\.jsonl$", r"3_raw_gemma/together_batches__\1"),
    (r"together_batches/", "3_raw_gemma/together_batches__other"),
]
# Not results: model weights, caches, work folders, job logs, and prompts that the scripts rebuild from the stored rewrites.
SKIP = re.compile(rf"(?:hf|{V2}/(?:hr|cache|tmp|hf_home|home|q|stage|srv|hold|claimed|logs|repo|followup/smoke|followup/beta_rerun/in|followup/beta_grade/in|archive_unshuffled_promptA/logs)|together_batches/[^/]+/logs)(?:/|$)")
SKIP_FILE = re.compile(r"(?:^|/)(?:\.DS_Store|log_\d+_\d+\.txt|[^/]*\.(?:tmp|part\d+|sock))$|followup/hedged_rescore/in\d\.pkl$")
SECRET = re.compile(rb"(?<![A-Za-z0-9_\-])(?:hf_[A-Za-z0-9]{30,}|tgp_v1_[A-Za-z0-9_\-]{20,}|sk-[A-Za-z0-9]{32,}|gh[pousr]_[A-Za-z0-9]{30,}|github_pat_\w{20,}|AKIA[A-Z0-9]{16})(?![A-Za-z0-9])|PRIVATE KEY-----|(?:org|user|proj)_CN[A-Za-z0-9]{16,}")
DROP = ("organization_id", "user_id", "project_id")   # account ids in the Together batch manifest


def content(src, p):
    """Bytes to store, or None for 'read the file itself'."""
    if re.match(r"together_batches/[^/]+/manifest\.json$", p):
        return json.dumps([{k: v for k, v in r.items() if k not in DROP} for r in json.load(open(f"{src}/{p}"))], indent=1).encode()


def look(t):
    src, p = t
    b = content(src, p); h = hashlib.sha256(); n = 0; hit = set(); last = b""
    with (io.BytesIO(b) if b is not None else open(f"{src}/{p}", "rb")) as f:
        while c := f.read(2**24):
            h.update(c); n += len(c); hit |= {m.group()[:6].decode() + "..." for m in SECRET.finditer(last + c)}; last = c[-200:]
    return p, n, h.hexdigest(), sorted(hit)


class Parts(io.RawIOBase):
    """Writes base, or base.part00, base.part01, ... when it grows past LIMIT."""
    def __init__(self, base): self.base, self.names, self.f, self.n = base, [], None, 0
    def writable(self): return True
    def write(self, b):
        b = memoryview(b).cast("B"); done = 0
        while done < len(b):
            if self.f is None or self.n == LIMIT:
                if self.f: self.f.close()
                self.names.append(f"{self.base}.part{len(self.names):02d}"); self.f = open(self.names[-1], "wb"); self.n = 0
            k = min(LIMIT - self.n, len(b) - done); self.f.write(b[done:done + k]); self.n += k; done += k
        return len(b)
    def finish(self):
        self.f.close()
        if len(self.names) == 1: os.replace(self.names[0], self.base); self.names = [self.base]
        return self.names


def pack(t):
    src, out, unit, paths = t
    os.makedirs(os.path.dirname(f"{out}/{unit}"), exist_ok=True); w = Parts(f"{out}/{unit}.tar.xz"); raw = 0
    filt = [{"id": lzma.FILTER_LZMA2, "preset": 9, "dict_size": 128 * 2**20}]
    # Similar files next to each other (same name, then folder): the compressor finds the repeats.
    with lzma.LZMAFile(w, "wb", filters=filt, check=lzma.CHECK_CRC64) as z, tarfile.open(fileobj=z, mode="w|", format=tarfile.PAX_FORMAT) as tar:
        for p in sorted(paths, key=lambda p: (os.path.basename(p), p)):
            b = content(src, p); s = os.stat(f"{src}/{p}"); i = tarfile.TarInfo(p); i.mtime = int(s.st_mtime); i.mode = 0o644
            i.size = s.st_size if b is None else len(b); raw += i.size
            with (open(f"{src}/{p}", "rb") if b is None else io.BytesIO(b)) as f: tar.addfile(i, f)
    r = []
    for f in w.finish(): r.append((os.path.relpath(f, out).replace(os.sep, "/"), os.path.getsize(f), hashlib.sha256(open(f, "rb").read()).hexdigest()))
    print(f"{unit}: {len(paths)} files, {raw/1e6:.0f} MB -> {sum(x[1] for x in r)/1e6:.1f} MB in {len(r)} file(s)", flush=True)
    return unit, len(paths), raw, r


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--src", default="/hdd/ivny"); a.add_argument("--out", default=HERE); a.add_argument("--jobs", type=int, default=12); a.add_argument("--check", action="store_true")
    a = a.parse_args(); os.nice(10); F, L, other = [], [], collections.Counter()
    for d, dirs, files in os.walk(a.src):
        r = os.path.relpath(d, a.src); r = "" if r == "." else r + "/"
        for x in list(dirs):
            if SKIP.match(r + x): dirs.remove(x); other["left out: " + r + x] += 1
            elif os.path.islink(f"{d}/{x}"): L.append((r + x, os.path.relpath(os.path.realpath(f"{d}/{x}"), d))); dirs.remove(x)
        for x in files:
            p = r + x
            if SKIP_FILE.search(p) or not os.path.isfile(f"{d}/{x}"): other["left out: work files"] += 1
            elif any(re.match(q, p) for q, _ in UNITS): F.append(p)
            else: other["NOT IN ANY UNIT: " + p] += 1
    for k, v in sorted(other.items()): print(k, f"({v})" if v > 1 else "")
    unit = lambda p: next((re.match(q, p).expand(u), i) for i, (q, u) in enumerate(UNITS) if re.match(q, p))
    with Pool(a.jobs) as pool: S = pool.map(look, [(a.src, p) for p in sorted(F, key=lambda p: -os.path.getsize(f"{a.src}/{p}"))], chunksize=1)
    bad = [(p, h) for p, _, _, h in S if h]
    for p, h in bad: print("POSSIBLE SECRET", p, h)
    S.sort(key=lambda r: (unit(r[0])[1], r[0])); home, G, rows = {}, collections.defaultdict(list), []
    for p, n, h, _ in S:
        if h not in home: home[h] = p; G[unit(p)[0]].append(p)
        rows.append((p, n, h, unit(p)[0], unit(home[h])[0], home[h]))
    print(f"{len(S)} files, {sum(r[1] for r in S)/1e9:.2f} GB; {len(home)} distinct; {len(G)} units", flush=True)
    if bad: sys.exit("Stopped: look at the possible secrets first.")
    if a.check: return
    with Pool(a.jobs) as pool: A = sorted(pool.imap_unordered(pack, [(a.src, a.out, u, v) for u, v in sorted(G.items(), key=lambda g: -sum(os.path.getsize(f"{a.src}/{p}") for p in g[1]))]))
    with open(f"{a.out}/files.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(["path", "bytes", "sha256", "unit", "stored_in", "stored_as"]); w.writerows(rows); w.writerows((p, "link", t, "", "", "") for p, t in sorted(L))
    with open(f"{a.out}/archives.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(["unit", "file", "bytes", "sha256", "files_inside", "unpacked_bytes"]); w.writerows((u, x, n, h, c, raw) for u, c, raw, r in A for x, n, h in r)
    print(f"ALL PACKED {sum(n for *_, r in A for _, n, _ in r)/1e6:.0f} MB")


if __name__ == "__main__": main()
