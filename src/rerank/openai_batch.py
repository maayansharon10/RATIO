"""Resumable driver for the OpenAI Batch API (/v1/chat/completions), used by the reranker (src/rerank/rerank.py) and
the silver filter (src/silver_filter/silver_filter.py).

Authentication: the official `openai` client, which reads the API key from the OPENAI_API_KEY environment variable.
The key is never read from a file, printed or written by this code.

Attempts. Attempt 1 (folder a1) sends every request. Attempt 2 (a2, the protocol's one retry) sends once more every
request whose attempt-1 reply is not usable (the caller's `ok` function: e.g. no parsable answer, or a reply stopped at
the token limit, finish_reason "length"). A request that got no model reply at all (an error line such as a 5xx or
batch_expired, or no line from an expired batch) has not used its attempt: it is sent again within the same attempt,
in up to ROUNDS rounds in all (folders a1, a1r1, a1r2; a2, a2r1, a2r2).

Money and duplicates. A batch is created only after checking that no batch with the same tag (label/round/file/sha256
of the input file, stored in the batch metadata) exists that did not fail, so a rerun or a lost state file cannot pay
for the same requests twice; an existing batch is adopted, polled and downloaded like any other. One drive per work
folder (a lock file). A batch that fails because the organization's enqueued-token limit is reached is resubmitted when
fewer batches are active; any other failure is resubmitted at most twice, then the run stops. A cancelled batch stops
the run and is never resubmitted. A completed batch must return one line per request.

Each round folder holds its input files, prepare.json, state.json (file and batch ids, statuses, sha256 of the
downloads) and the downloaded output and error files, so a rerun picks up where the last one stopped (exit code 3: time
is up, run the same command again). At the end the run's files are deleted from OpenAI's file storage (the local
copies stay).
"""
import hashlib
import json
import os
import socket
import sys
import time

ENDPOINT = "/v1/chat/completions"
ROUNDS = 3
TERMINAL = {"completed", "failed", "expired", "cancelled"}
META_KEY = "ratio_tag"


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def wjson(path, obj):
    tmp = path + f".tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def make_client():
    from openai import OpenAI
    if not os.environ.get("OPENAI_API_KEY"):
        sys.exit("set the OPENAI_API_KEY environment variable")
    return OpenAI(max_retries=6, timeout=900)


def _dump(obj):
    return obj.model_dump() if hasattr(obj, "model_dump") else dict(obj)


# --------------------------------------------------------------------------- lock (one drive per folder)
def take_lock(d):
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, "lock.json")
    try:
        fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        sys.exit(f"{p} exists: another drive may be running on {d}. Remove the file if none is.")
    with os.fdopen(fd, "w") as f:
        json.dump({"host": socket.gethostname(), "pid": os.getpid()}, f)
    return p


def release_lock(p):
    try:
        os.remove(p)
    except OSError:
        pass


# --------------------------------------------------------------------------- API calls
def find_batch(client, tag):
    """A batch of ours with this tag that did not fail, or None."""
    for b in client.batches.list(limit=100):  # the client pages through all batches
        if (b.metadata or {}).get(META_KEY) == tag and b.status != "failed":
            return b
    return None


def create_batch(client, file_id, tag):
    """Create a batch unless one with this tag exists. A create that may have reached the server is never repeated
    without checking for it first."""
    import openai
    for t in range(6):
        b = find_batch(client, tag)
        if b is not None:
            print(f"{tag}: batch {b.id} exists ({b.status}), adopting it", flush=True)
            return b
        try:
            return client.with_options(max_retries=0).batches.create(
                input_file_id=file_id, endpoint=ENDPOINT, completion_window="24h", metadata={META_KEY: tag})
        except openai.APIStatusError as e:
            if 400 <= e.status_code < 500 and e.status_code not in (408, 409, 429):
                raise
            print(f"{tag}: create failed (HTTP {e.status_code}), checking for it before trying again", flush=True)
        except openai.APIConnectionError:
            print(f"{tag}: create failed (connection), checking for it before trying again", flush=True)
        time.sleep(min(600, 30 * 2 ** t))
    sys.exit(f"{tag}: could not create the batch")


# --------------------------------------------------------------------------- rounds
def prepare(d, rows, per_file, settings):
    """Input files of one round (rows in order, per_file per file); an existing prepare.json must match."""
    os.makedirs(d, exist_ok=True)
    ids = [r["custom_id"] for r in rows]
    if len(set(ids)) != len(ids):
        sys.exit("a custom_id appears twice in the requests")
    want = {"settings": settings, "n": len(rows), "per_file": per_file, "ids_sha256": sha_bytes("\n".join(ids).encode())}
    pj = os.path.join(d, "prepare.json")
    if os.path.exists(pj):
        with open(pj) as f:
            have = json.load(f)
        if {k: have.get(k) for k in want} != json.loads(json.dumps(want)):
            sys.exit(f"{pj} was made from other requests or settings")
        return have
    files = {}
    for i in range(0, len(rows), per_file):
        name = f"input_{i // per_file:03d}.jsonl"
        p = os.path.join(d, name)
        with open(p + ".tmp", "w") as f:
            for r in rows[i:i + per_file]:
                f.write(json.dumps({"custom_id": r["custom_id"], "method": "POST", "url": ENDPOINT, "body": r["body"]}) + "\n")
        os.replace(p + ".tmp", p)
        files[name] = {"n": len(rows[i:i + per_file]), "sha256": sha_file(p)}
    want["files"] = files
    wjson(pj, want)
    return want


def n_active(st):
    return sum(1 for g in st["files"].values() if g.get("batch_id") and g.get("status") not in TERMINAL)


def run_round(client, d, label, cap, poll, deadline, start):
    """Submit, poll and download every input file of round folder d. Returns when all are downloaded."""
    with open(os.path.join(d, "prepare.json")) as f:
        prep = json.load(f)
    sp = os.path.join(d, "state.json")
    if os.path.exists(sp):
        with open(sp) as f:
            st = json.load(f)
    else:
        st = {"files": {}}
    st["max_active"] = max(1, min(st.get("max_active", start), cap))
    for name, f in prep["files"].items():
        st["files"].setdefault(name, {"n": f["n"], "sha256": f["sha256"], "failures": 0, "history": []})
    rnd = os.path.basename(d)
    if any(f.get("status") == "cancelled" for f in st["files"].values()):
        sys.exit(f"{rnd}: a batch was cancelled; nothing is resubmitted automatically")
    stopped = sorted(n for n, f in st["files"].items() if f["failures"] > 2)
    if stopped:  # a rerun must not pay for a file that already failed three times
        sys.exit(f"{rnd}: {', '.join(stopped)} failed three times; look at the errors in {sp}, "
                 "then reset its 'failures' there by hand to send it again")
    while True:
        for name, f in sorted(st["files"].items()):
            if f.get("batch_id") and not f.get("downloaded"):
                b = _dump(client.batches.retrieve(f["batch_id"]))
                f.update(status=b["status"], request_counts=b.get("request_counts"),
                         output_file_id=b.get("output_file_id"), error_file_id=b.get("error_file_id"),
                         errors=b.get("errors"))
            if f.get("status") == "failed":
                msg = json.dumps(f.get("errors") or {}, default=str)
                f["history"].append({"batch_id": f["batch_id"], "status": f["status"], "errors": msg})
                print(f"{rnd}/{name}: batch {f['batch_id']} failed: {msg[:500]}", flush=True)
                f.update(batch_id=None, status=None)
                if "token_limit" in msg or "nqueued token" in msg:
                    st["max_active"] = max(1, n_active(st))
                    print(f"enqueued-token limit: at most {st['max_active']} active batches for now", flush=True)
                else:
                    f["failures"] += 1
                    if f["failures"] > 2:
                        wjson(sp, st)
                        sys.exit(f"{rnd}/{name}: batch failed {f['failures']} times; stopping")
            elif f.get("status") in ("completed", "expired", "cancelled") and not f.get("downloaded"):
                lines = 0
                for key, fn in (("output_file_id", "out"), ("error_file_id", "err")):
                    if f.get(key):
                        p = os.path.join(d, f"{fn}_{name}")
                        content = client.files.content(f[key]).content
                        with open(p + ".tmp", "wb") as g:
                            g.write(content)
                        os.replace(p + ".tmp", p)
                        f[f"{fn}_sha256"] = sha_bytes(content)
                        lines += sum(1 for x in content.splitlines() if x.strip())
                f["lines"] = lines
                if f["status"] == "completed" and lines != f["n"]:
                    wjson(sp, st)
                    sys.exit(f"{rnd}/{name}: completed batch {f['batch_id']} returned {lines} lines for {f['n']} requests")
                f["downloaded"] = True
                print(f"{rnd}/{name}: {f['status']}, {f.get('request_counts')}", flush=True)
                if f["status"] == "cancelled":
                    wjson(sp, st)
                    sys.exit(f"{rnd}/{name}: batch {f['batch_id']} was cancelled; stopping (partial output kept)")
                st["max_active"] = min(cap, st["max_active"] + 1)
        active = n_active(st)
        for name, f in sorted(st["files"].items()):
            if f.get("batch_id") or f.get("downloaded"):
                continue
            if active >= st["max_active"]:
                break
            p = os.path.join(d, name)
            if sha_file(p) != f["sha256"]:
                sys.exit(f"{p} changed since it was prepared")
            if not f.get("file_id"):
                with open(p, "rb") as fh:
                    f["file_id"] = client.files.create(file=fh, purpose="batch").id
                wjson(sp, st)
            tag = f"{label}/{rnd}/{name}/{f['sha256'][:16]}"
            b = create_batch(client, f["file_id"], tag)
            f.update(batch_id=b.id, status=b.status, tag=tag)
            active += 1
            print(f"{rnd}/{name}: batch {b.id} ({f['n']} requests) {b.status}", flush=True)
            wjson(sp, st)
        wjson(sp, st)
        if all(f.get("downloaded") for f in st["files"].values()):
            return st
        if time.time() > deadline:
            print(f"{rnd}: time is up with batches still running; run the same command again to resume", flush=True)
            sys.exit(3)
        time.sleep(poll)


def read_round(d, expected=None):
    """custom_id -> {content, finish_reason, hit_limit, usage} (a model reply) or {error, usage: None}."""
    out = {}
    if not os.path.isdir(d):
        return out
    for fn in sorted(os.listdir(d)):
        if not (fn.startswith("out_") or fn.startswith("err_")) or fn.endswith(".tmp"):
            continue
        with open(os.path.join(d, fn)) as f:
            for line in f:
                if not line.strip():
                    continue
                o = json.loads(line)
                q = o["custom_id"]
                if expected is not None and q not in expected:
                    sys.exit(f"{d}/{fn}: custom_id {q} was not sent in this round")
                if q in out:
                    sys.exit(f"{q} has two lines in {d}")
                resp = o.get("response") or {}
                b = resp.get("body") or {}
                if resp.get("status_code") == 200 and b.get("choices"):
                    ch = b["choices"][0]
                    u = b.get("usage") or {}
                    out[q] = {"content": (ch.get("message") or {}).get("content") or "",
                              "finish_reason": ch.get("finish_reason"), "hit_limit": ch.get("finish_reason") == "length",
                              "request_id": resp.get("request_id"),
                              "usage": {"prompt_tokens": u.get("prompt_tokens", 0),
                                        "cached_tokens": (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
                                        "completion_tokens": u.get("completion_tokens", 0),
                                        "reasoning_tokens": (u.get("completion_tokens_details") or {}).get("reasoning_tokens", 0)}}
                else:
                    out[q] = {"hit_limit": False, "usage": None,
                              "error": o.get("error") or {"status_code": resp.get("status_code"), "body": b.get("error")}}
    return out


def replied(rec):
    return rec is not None and rec.get("usage") is not None


def attempt(client, rows, base, cfg, settings, deadline):
    """Rounds base, base+"r1", base+"r2": each sends the attempt's requests that have no model reply yet.
    Returns custom_id -> record, the round folders used, and the ids still without a reply."""
    merged, used, todo = {}, [], rows
    for k in range(ROUNDS):
        if not todo:
            break
        d = os.path.join(cfg["dir"], base if k == 0 else f"{base}r{k}")
        if client is None and not os.path.exists(os.path.join(d, "prepare.json")):
            sys.exit(f"{d} was never prepared: the run is not finished")
        prepare(d, todo, cfg["per_file"], settings)
        if client is None:
            sp = os.path.join(d, "state.json")
            if not os.path.exists(sp):
                sys.exit(f"{d} is not finished")
            with open(sp) as f:
                if not all(x.get("downloaded") for x in json.load(f)["files"].values()):
                    sys.exit(f"{d} is not finished")
        else:
            st = run_round(client, d, cfg["label"], cfg["max_active"], cfg["poll_seconds"], deadline, cfg["active_now"])
            cfg["active_now"] = st["max_active"]
        used.append(os.path.basename(d))
        res = read_round(d, {r["custom_id"] for r in todo})
        for r in todo:
            q = r["custom_id"]
            if q in res and (replied(res[q]) or q not in merged):
                merged[q] = res[q]
        todo = [r for r in todo if not replied(merged.get(r["custom_id"]))]
    return merged, used, [r["custom_id"] for r in todo]


def usage_totals(recs):
    t = {"requests_with_reply": 0, "prompt_tokens": 0, "cached_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0}
    for r in recs:
        if r and r.get("usage"):
            t["requests_with_reply"] += 1
            for k in ("prompt_tokens", "cached_tokens", "completion_tokens", "reasoning_tokens"):
                t[k] += r["usage"][k]
    return t


def drive(rows, ok, settings, workdir, label, per_file=1500, max_active=20, poll_seconds=300, max_hours=68,
          offline=False, check_model=None):
    """Run attempt 1 and, for the requests whose reply is not ok(record), attempt 2.

    rows: [{"custom_id": str, "body": chat-completions request body}]; ok: record -> bool.
    offline=True rebuilds the result from the downloaded files only (no API calls; every round must be finished).
    Returns (per-request {"first", "final", "retried"}, info dict)."""
    lock = take_lock(workdir)
    cfg = {"dir": workdir, "label": label, "per_file": per_file, "max_active": max_active,
           "poll_seconds": poll_seconds, "active_now": max_active}
    try:
        client = None
        if not offline:
            client = make_client()
            if check_model:
                client.models.retrieve(check_model)  # the key works and the model is served
        deadline = time.time() + 3600 * max_hours
        m1, used1, noreply1 = attempt(client, rows, "a1", cfg, settings, deadline)
        okf = lambda rec: replied(rec) and ok(rec)  # noqa: E731
        retry = [r for r in rows if not okf(m1.get(r["custom_id"]))]
        m2, used2, noreply2 = {}, [], []
        if retry:
            print(f"retrying {len(retry)} of {len(rows)} requests", flush=True)
            m2, used2, noreply2 = attempt(client, retry, "a2", cfg, settings, deadline)
        retry_ids = {r["custom_id"] for r in retry}
        out = {}
        for r in rows:
            q = r["custom_id"]
            first = m1.get(q)
            final = m2.get(q) if q in retry_ids else first
            out[q] = {"first": first, "final": final, "retried": q in retry_ids,
                      "first_ok": okf(first), "final_ok": okf(final)}
        states = {}
        for rnd in used1 + used2:
            with open(os.path.join(workdir, rnd, "state.json")) as f:
                states[rnd] = json.load(f)
        info = {"settings": settings, "label": label, "n_requests": len(rows), "rounds": {"a1": used1, "a2": used2},
                "retried": len(retry), "no_reply_after_attempt1_rounds": len(noreply1),
                "no_reply_after_retry": len(noreply2), "batches": states,
                "usage": {"a1": usage_totals(m1.values()), "a2": usage_totals(m2.values())},
                "built_offline": offline, "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
        if client is not None:
            deleted = 0
            for s in states.values():  # the run's files at OpenAI: inputs, outputs and errors (local copies stay)
                for f in s["files"].values():
                    for k in ("file_id", "output_file_id", "error_file_id"):
                        if f.get(k):
                            try:
                                client.files.delete(f[k])
                                deleted += 1
                            except Exception as e:  # noqa: BLE001  deletion is cleanup only
                                print(f"could not delete {f[k]}: {type(e).__name__}", flush=True)
            print(f"deleted {deleted} files from OpenAI's file storage", flush=True)
        return out, info
    finally:
        release_lock(lock)
