"""D7 Stage 7f: the ambiguity fix, in one Kaggle kernel (hindi-lm-d7f-ambfix, 2x T4).

    python -m finetune.stage7f                                    # the whole stage; a re-run continues
    python -m finetune.stage7f eval-amb --model main/best --split amb_dev --tag v1     # worker, one GPU
    python -m finetune.stage7f decode-test --model amb_1e-4/final --shard 0 --of 2   # worker, one GPU

Problem: one Roman spelling, two Hindi words (pita -> पिता father / पीता drinks). v1 (d7/main/best) picks
the frequent word, above all when the clue comes after the word. Numbers and rules: configs/ambiguity.yaml.

 0. Data, romanize-v2.1-amb1 (pairs repo): scan every v2 train shard for sentences with a target form
    as a whole word (4-20 words, >= 95% Devanagari, as Stage 7c); exact dedup; drop exact / MinHash
    near-duplicates of Dakshina dev + test, the chat set and amb_test. Per sense: amb_dev held out,
    training sentences capped, a rarer sense repeated; a group with a sense under min_usable_per_sense
    is dropped (reported). Senses balanced to max_sense_ratio. Target words take the group spelling with
    p force_p (amb_dev: always). Train = these pairs + replay_pairs drawn from the 600k romanize-v2.1
    train pairs; val_syn and dev_real are copied, so dev selection is unchanged. amb_test is written too.
 1. One finetune.sft run per LR from d7/main/best: 1 epoch, warmup, cosine to 10%. The first run logs
    a step-0 eval: v1's dev_real CER on the same eval plan.
 2. Pick (fixed before the run): among final weights with dev CER <= v1 x (1 + max_dev_cer_rel_increase),
    the highest amb_dev macro accuracy; ties -> lower dev CER. None eligible -> stop, nothing released.
    The other runs' weights are deleted; checkpoints-repo history is squashed after every run.
 3. Test, once, for the pick only: test_real + test_chat decoded (v1 reuses its Step 6 hypotheses);
    word-lookup baseline from the 600k train pairs; amb_test for v1, the pick and the lookup.
 4. Release gate (configs/ambiguity.yaml release_gate). Pass: release folder (identical-logits gate),
    examples.json = the Step 6 examples re-run + the showcase, model card, upload to the public repo.
Results: d7/stage7f_results/ in the checkpoints repo. stage7f.json holds aggregates: no test_chat
sentence leaves the private repos.
"""

import argparse
import copy
import gzip
import hashlib
import json
import multiprocessing as mp
import os
import random
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from data import dedup_minhash, hub
from data.config import config_hash, load_config
from data.hinglish import stage7c as s7c
from data.hinglish.ambiguity import (ForcedRomanizer, balance, check_amb_test, find_targets, form_pattern,
                                     load_groups, plan_sense, read_amb_test, score_sentence, summarize)
from data.hinglish.romanize import build_sampler, seeded_rng
from data.hinglish.sentences import classify, sentence_key, split_sentences
from data.normalize import normalize
from eval import translit_eval as te
from finetune.data import PairArrays
from finetune.sft import read_jsonl_gz
from finetune.stage7e import lr_name, squash_history
from finetune.translit import Transliterator, export_release, load_release, prompt_ids
from tokenizer.hinglish import DEFAULT_EXT, HinglishTokenizer, normalize_rom

ACFG_PATH = "configs/ambiguity.yaml"
SFT_CONFIG = "configs/sft_amb.yaml"
ACFG = load_config(ACFG_PATH)
HCFG = load_config(s7c.CONFIG)                      # configs/hinglish_data.yaml: generator, sentences, leakage
cfg = load_config(SFT_CONFIG)
REPO = cfg["checkpoint"]["hf_repo"]
ROOT = cfg["checkpoint"]["prefix_root"]             # d7/
PAIRS_REPO = cfg["data"]["hf_repo"]
BASE_PATH, BASE_REV = ACFG["data"]["base_path"], ACFG["data"]["base_revision"]
OUT_PATH = ACFG["data"]["out_path"]
RESULTS = ACFG["publish"]["results"]
PUBLIC_REPO = ACFG["publish"]["public_repo"]
STEP6 = "d7/step6_results"
TEST_SPLITS = ("test_real", "test_chat")
FORMS = {"raw": te.raw_dev, "normalized": te.norm_dev}
OUT = Path(os.environ.get("STAGE7F_OUT", "/kaggle/working/out/d7f"))
REL_DIR = Path(os.environ.get("STAGE7F_RELEASE", "/kaggle/working/release_v2"))
DL = Path("/kaggle/tmp/d7f_dl")
WORK = Path("/kaggle/tmp/d7f_work")
_M = {}                                             # read-only state for forked scan workers


def log(msg: str) -> None:
    print(f"[d7f {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=str) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def target_groups():
    return load_groups(ACFG, "groups")


def regression_groups():
    return load_groups(ACFG, "regression_groups")


# ---------------------------------------------------------------- HF state
def remote_files(prefix: str, repo=REPO, repo_type="model") -> list[str]:
    return hub.list_files(repo, prefix, repo_type=repo_type)


def remote_json(path: str) -> dict | list | None:
    if path not in remote_files(path.rsplit("/", 1)[0] + "/"):
        return None
    return json.loads(Path(hub.download(REPO, path, DL / "json", repo_type="model")).read_text())


def pairs_file(path_in_repo: str, revision: str) -> Path:
    return Path(hub.download(PAIRS_REPO, path_in_repo, DL / "pairs", revision=revision))


def publish(what: str) -> None:
    if OUT.exists():
        hub.upload_folder(REPO, OUT, RESULTS, repo_type="model", message=f"d7f results after {what}")


class State:
    """pipeline.json: data revision, report, runs, pick, scores; the latest copy is on HF."""

    def __init__(self) -> None:
        self.path = OUT / "pipeline.json"
        if self.path.exists():                            # subprocesses: the parent's latest state
            self.d = json.loads(self.path.read_text())
        else:                                             # a new kernel session: what was published
            self.d = remote_json(f"{RESULTS}/pipeline.json") or {"wall_s": {}}

    def __getitem__(self, k):
        return self.d.get(k)

    def set(self, **kw) -> None:
        self.d.update(kw)
        OUT.mkdir(parents=True, exist_ok=True)
        write_json(self.path, self.d)

    def add_wall(self, name: str, seconds: float) -> None:
        self.d["wall_s"][name] = round(self.d["wall_s"].get(name, 0) + seconds)
        self.set()


def sh(args: list[str], env: dict | None = None) -> int:
    log("$ " + " ".join(args))
    return subprocess.run(args, env=env).returncode


def sub(state: State, name: str, *args: str) -> None:
    """python -m finetune.stage7f <args> in a fresh process (frees the GPU afterwards)."""
    t0 = time.time()
    rc = sh([sys.executable, "-m", "finetune.stage7f", *args])
    state.add_wall(name, time.time() - t0)
    if rc != 0:
        publish(name)
        sys.exit(f"[d7f] {name} failed with exit code {rc}")


def stop(state: State, reason: str) -> None:
    state.set(stopped=reason)
    publish("stop")
    log(f"STOP: {reason}")
    sys.exit(2)


# ---------------------------------------------------------------- step 0: data
def _mine_shard(path_in_repo: str) -> dict:
    """Sentences of one v2 shard with a target form (whole word) that pass the Stage 7c candidate filter."""
    import pyarrow.parquet as pq

    name = path_in_repo.rsplit("/", 1)[-1].removesuffix(".parquet")
    local = Path(hub.download(_M["data_repo"], path_in_repo, WORK / "shards" / name))
    found = defaultdict(list)
    n = 0
    for batch in pq.ParquetFile(local).iter_batches(columns=["text"], batch_size=1000):
        for text in batch.column(0).to_pylist():
            if not _M["pattern"].search(text):
                continue
            for s in split_sentences(text):
                hits = find_targets(s, _M["pattern"], _M["exact"])
                if not hits or classify(s, _M["scfg"], _M["conv_words"]) is None:
                    continue
                n += 1
                for h in dict.fromkeys(hits):
                    found[h].append(s)
    local.unlink(missing_ok=True)
    rng = seeded_rng(_M["seed"], "mine", name)
    cap = _M["cap"]
    kept = {f"{rom}|{sense}": (rng.sample(v, cap) if len(v) > cap else v) for (rom, sense), v in sorted(found.items())}
    return {"name": name, "candidates": n, "found": {f"{r}|{s}": len(v) for (r, s), v in found.items()}, "kept": kept}


def _write_arrays(out_dir: Path, split: str, seqs: list[np.ndarray], prompt_lens: list[int]) -> None:
    """The Stage 7c array format (finetune/data.PairArrays) without a JSONL file."""
    lengths = np.array([len(x) for x in seqs], dtype=np.int64)
    offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    flat = np.concatenate(seqs).astype(np.int64)
    assert flat.max(initial=0) < 2 ** 16
    np.save(out_dir / f"{split}.ids.npy", flat.astype(np.uint16))
    np.save(out_dir / f"{split}.offsets.npy", offsets)
    np.save(out_dir / f"{split}.prompt_len.npy", np.array(prompt_lens, dtype=np.uint16))


def build_data(state: State) -> None:
    if state["data_revision"]:
        log(f"data: {OUT_PATH} pinned at {state['data_revision'][:10]}")
        return
    if f"{OUT_PATH}meta.json" in remote_files(OUT_PATH, PAIRS_REPO, "dataset"):
        rev = hub.get_api().dataset_info(PAIRS_REPO).sha
        meta = json.loads(pairs_file(f"{OUT_PATH}meta.json", rev).read_text())
        state.set(data_revision=rev, data=meta["stage7f"])
        log(f"data: {OUT_PATH} already uploaded; pinned at {rev[:10]}")
        return
    t0 = time.time()
    b, seed = ACFG["build"], ACFG["seed"]
    groups = target_groups()
    report = {"config_hash": config_hash(ACFG_PATH), "base": f"{BASE_PATH}@{BASE_REV}"}

    # amb_test: validated before anything else (a bad row stops the stage)
    all_groups = {**groups, **regression_groups()}
    amb_test = read_amb_test(ACFG["data"]["amb_test"])
    problems = check_amb_test(amb_test, all_groups)
    if problems:
        stop(state, f"amb_test has {len(problems)} problems: {problems[:5]}")
    shown = {s["rom"] for pair in ACFG["showcase"] for s in pair}
    missing = shown - {r["rom"] for r in amb_test}
    if missing:
        stop(state, f"showcase inputs not in amb_test: {sorted(missing)}")
    report["amb_test"] = {"sentences": len(amb_test), "by_group": dict(Counter(r["group"] for r in amb_test))}

    # base pairs: lexicon, eval sides for leakage, arrays for replay and the copied splits
    base_meta = json.loads(pairs_file(f"{BASE_PATH}meta.json", BASE_REV).read_text())
    table = json.loads(gzip.open(pairs_file(f"{BASE_PATH}lexicon.json.gz", BASE_REV), "rt", encoding="utf-8").read())
    sampler = build_sampler(s7c.lexicon_weights(table, HCFG))
    refs = []
    for split in ("dev_real", "test_real", "test_chat"):
        refs += [r["dev"] for r in read_jsonl_gz(pairs_file(f"{BASE_PATH}{split}.jsonl.gz", BASE_REV))]
    refs += [r["dev"] for r in amb_test]
    ref_keys = [sentence_key(normalize(x)) for x in refs]
    ref_key_set = set(ref_keys)
    lk = HCFG["leakage"]
    s7c._G.update(lk=lk, shingle=lk["shingle"], perms=dedup_minhash.make_permutations(lk["num_perm"], lk["seed"]))
    ref_index = s7c._ref_index(ref_keys)

    # 1. mine every v2 train shard
    m = ACFG["mining"]
    pattern, exact = form_pattern(groups)
    scfg = HCFG["sentences"]
    _M.update(pattern=pattern, exact=exact, scfg=scfg, data_repo=m["data_repo"], seed=seed, cap=m["per_shard_cap"],
              conv_words={normalize(w) for w in scfg["conversational_words"]})
    shards = [p for p in hub.list_files(m["data_repo"], m["train_prefix"]) if p.endswith(".parquet")]
    log(f"mining {len(shards)} v2 train shards with {m['workers']} workers for {len(exact)} forms")
    pools, found, candidates = defaultdict(list), Counter(), 0
    ctx = mp.get_context("fork")
    with ctx.Pool(m["workers"]) as pool:
        for k, res in enumerate(pool.imap_unordered(_mine_shard, shards), 1):
            candidates += res["candidates"]
            found.update(res["found"])
            for key, sents in res["kept"].items():
                pools[key].extend(sents)
            if k % 10 == 0 or k == len(shards):
                log(f"  {k}/{len(shards)} shards; {candidates:,} candidate sentences with a target word")
    report["mining"] = {"shards": len(shards), "candidates": candidates, "found_per_sense": dict(found),
                        "kept_per_sense_before_dedup": {k: len(v) for k, v in pools.items()}}

    # 2. exact dedup within each sense, leakage removal (exact + MinHash) against every eval set
    all_sents = sorted({s for v in pools.values() for s in v})
    keys = {s: sentence_key(s) for s in all_sents}
    with ctx.Pool(m["workers"]) as pool:
        sigs = s7c._parallel_signatures(pool, [keys[s] for s in all_sents])
    near = s7c._near_matches(sigs, ref_index)
    leaked = {s for s, nm in zip(all_sents, near) if nm or keys[s] in ref_key_set}
    report["leakage_removed"] = len(leaked)
    clean = {}
    for key, sents in sorted(pools.items()):
        seen, out = set(), []
        for s in sents:
            if s not in leaked and keys[s] not in seen:
                seen.add(keys[s])
                out.append(s)
        random.Random(f"{seed}:pool:{key}").shuffle(out)
        clean[key] = out

    # 3. plan: amb_dev first (disjoint from all training), drop thin groups, then training draws, balance
    plan, dropped = {}, {}
    for rom, g in groups.items():
        avail = {s: len(clean.get(f"{rom}|{s}", [])) for s in g.senses}
        thin = {s: n for s, n in avail.items() if n < b["min_usable_per_sense"]}
        if thin:
            dropped[rom] = {"available": avail, "reason": f"senses under min_usable_per_sense: {thin}"}
    kept = {rom: g for rom, g in groups.items() if rom not in dropped}
    if not kept:
        stop(state, f"every group was dropped: {dropped}")
    dev_keys, dev_sets = set(), {}
    for rom, g in kept.items():
        for s in g.senses:
            p = plan_sense(clean[f"{rom}|{s}"], b)
            dev_sets[rom, s] = [x for x in p["dev"] if keys[x] not in dev_keys]
            dev_keys.update(keys[x] for x in dev_sets[rom, s])
    used = set(dev_keys)
    for rom, g in kept.items():
        draws = {}
        for s in g.senses:
            rest = [x for x in clean[f"{rom}|{s}"] if keys[x] not in used]
            p = plan_sense(rest, {**b, "dev_per_sense": 0, "min_usable_per_sense": 0})
            draws[s] = p["train"]
            used.update(keys[x] for x, _ in p["train"])
            plan[rom, s] = {"available": len(clean[f"{rom}|{s}"]), "dev": len(dev_sets[rom, s]),
                            "unique_train": p.get("unique_train", 0), "repeats": p.get("repeats", 1)}
        for s, v in balance(draws, b["max_sense_ratio"]).items():
            plan[rom, s]["train_draws"] = len(v)
            plan[rom, s]["_draws"] = v
    report["groups_kept"] = sorted(kept)
    report["groups_dropped"] = dropped
    log(f"groups kept {sorted(kept)}; dropped {sorted(dropped)}")

    # 4. romanize + tokenize
    tok = HinglishTokenizer.load(DEFAULT_EXT)
    gen = HCFG["generator"]
    rom_train = ForcedRomanizer(sampler, gen, kept, ACFG["romanize"]["force_p"])
    rom_dev = ForcedRomanizer(sampler, gen, kept, 1.0)
    max_tokens = HCFG["splits"]["max_tokens"]
    amb_train, amb_dev, skipped = [], [], Counter()
    for (rom, s), p in sorted(plan.items()):
        for i, (dev, rep) in enumerate(p.pop("_draws")):
            r = rom_train.sentence(dev, seeded_rng(seed, "amb_train", rom, s, i, rep))
            ids, labels = tok.build_pair(r.rom, dev) if r.rom else ([], [])
            if not r.rom or len(ids) > max_tokens:
                skipped["train"] += 1
                continue
            amb_train.append(({"rom": r.rom, "dev": dev, "group": rom, "sense": s, "rep": rep,
                               "noise_level": r.noise_level}, ids, labels))
        for i, dev in enumerate(dev_sets[rom, s]):
            r = rom_dev.sentence(dev, seeded_rng(seed, "amb_dev", rom, s, i))
            ids, labels = tok.build_pair(r.rom, dev) if r.rom else ([], [])
            if not r.rom or len(ids) > max_tokens:
                skipped["dev"] += 1
                continue
            amb_dev.append(({"rom": r.rom, "dev": dev, "group": rom, "sense": s, "noise_level": r.noise_level},
                            ids, labels))
    report["plan"] = {f"{rom}|{s}": v for (rom, s), v in sorted(plan.items())}
    report["pairs"] = {"amb_train": len(amb_train), "amb_dev": len(amb_dev), "skipped": dict(skipped)}
    forced = Counter()
    for rec, _, _ in amb_train:
        for w in te.rom_words(rec["rom"]):
            if w in kept:
                forced[rec["group"]] += 1
    report["shared_spelling_occurrences_in_amb_train"] = dict(forced)

    # 5. replay from the original train pairs
    base_dir = pairs_file(f"{BASE_PATH}meta.json", BASE_REV).parent
    for ext in ("ids.npy", "offsets.npy", "prompt_len.npy"):
        pairs_file(f"{BASE_PATH}train.{ext}", BASE_REV)
    base_train = PairArrays(base_dir, "train")
    rng = np.random.default_rng(seed)
    replay = np.sort(rng.choice(len(base_train), size=min(b["replay_pairs"], len(base_train)), replace=False))
    seqs, plens = [], []
    for i in replay.tolist():
        ids, p = base_train.example(i)
        seqs.append(ids)
        plens.append(p)
    for _, ids, labels in amb_train:
        seqs.append(np.asarray(ids, dtype=np.int64))
        plens.append(len(ids) - sum(x != -100 for x in labels))
    report["train"] = {"pairs": len(seqs), "replay": len(replay), "amb": len(amb_train),
                       "amb_share": round(len(amb_train) / len(seqs), 4)}

    # 6. write: train (mixed), amb_train.jsonl.gz, amb_dev, amb_test, copied val_syn / dev_real, meta
    data_dir = WORK / "pairs" / OUT_PATH.rstrip("/")
    shutil.rmtree(data_dir, ignore_errors=True)
    data_dir.mkdir(parents=True)
    _write_arrays(data_dir, "train", seqs, plens)
    with gzip.open(data_dir / "amb_train.jsonl.gz", "wt", encoding="utf-8") as f:
        for k, (rec, ids, _) in enumerate(amb_train):
            f.write(json.dumps({"id": f"amb_train-{k:06d}", **rec, "n_tokens": len(ids)}, ensure_ascii=False) + "\n")

    def split_records(name, items):
        recs, tokd = [], []
        for k, (rec, ids, labels) in enumerate(items):
            p = len(ids) - sum(x != -100 for x in labels)
            recs.append({"id": f"{name}-{k:06d}", **rec, "n_tokens": len(ids), "prompt_len": p})
            tokd.append((ids, p))
        s7c.write_split(data_dir, name, recs, tokd)

    split_records("amb_dev", amb_dev)
    test_items = []
    for r in amb_test:
        ids, labels = tok.build_pair(r["rom"], r["dev"])
        test_items.append(({k: r[k] for k in ("rom", "dev", "group", "sense", "clue")}, ids, labels))
    split_records("amb_test", test_items)
    for split in ("val_syn", "dev_real"):
        for ext in ("ids.npy", "offsets.npy", "prompt_len.npy", "jsonl.gz"):
            shutil.copy(pairs_file(f"{BASE_PATH}{split}.{ext}", BASE_REV), data_dir / f"{split}.{ext}")

    # leakage + disjointness re-check on the written amb splits
    amb_keys = {"amb_train": [sentence_key(r["dev"]) for r, _, _ in amb_train],
                "amb_dev": [sentence_key(r["dev"]) for r, _, _ in amb_dev]}
    with ctx.Pool(m["workers"]) as pool:
        recheck = {}
        for name, ks in amb_keys.items():
            nm = s7c._near_matches(s7c._parallel_signatures(pool, ks), ref_index)
            recheck[name] = {"exact": sum(k in ref_key_set for k in ks), "near": sum(bool(x) for x in nm)}
    overlap = len(set(amb_keys["amb_train"]) & set(amb_keys["amb_dev"]))
    report["leakage_recheck"] = {"hits": recheck, "amb_train_amb_dev_overlap": overlap}
    if any(v["exact"] or v["near"] for v in recheck.values()) or overlap:
        stop(state, f"leakage in the Stage 7f splits: {report['leakage_recheck']}")

    pick_rng = random.Random(f"{seed}:samples")
    report["samples_amb_train"] = {f"{rom}|{s}": [{"rom": r["rom"], "dev": r["dev"]} for r in pick_rng.sample(
        [r for r, _, _ in amb_train if r["group"] == rom and r["sense"] == s],
        min(5, sum(1 for r, _, _ in amb_train if r["group"] == rom and r["sense"] == s)))]
        for (rom, s) in sorted(plan)}
    report["wall_s"] = round(time.time() - t0)
    meta = {**base_meta, "derived_from": f"{PAIRS_REPO}/{BASE_PATH}@{BASE_REV}", "stage7f": report}
    write_json(data_dir / "meta.json", meta)
    write_json(OUT / "stage7f_data.json", report)
    hub.upload_folder(PAIRS_REPO, data_dir, OUT_PATH.rstrip("/"), message=f"Stage 7f pairs {OUT_PATH}")
    rev = hub.get_api().dataset_info(PAIRS_REPO).sha
    state.set(data_revision=rev, data=report)
    state.add_wall("data", time.time() - t0)
    log(f"data uploaded: {OUT_PATH} @ {rev[:10]}; train {report['train']}")


# ---------------------------------------------------------------- workers (own process, one GPU)
def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model(spec: str, tok):
    """d7/<spec>/model.pt: main/best (v1) or <run>/final."""
    from model.surgery import load_finetuned
    path = hub.download(REPO, f"{ROOT}{spec}/model.pt", DL / spec.replace("/", "_"), repo_type="model")
    model, ckpt = load_finetuned(path, tok)
    model.cfg.attn_impl = "sdpa"
    return model, ckpt, Path(path)


def amb_split(state: State, split: str) -> tuple[list[dict], dict]:
    rev = state["data_revision"]
    meta = json.loads(pairs_file(f"{OUT_PATH}meta.json", rev).read_text())
    return read_jsonl_gz(pairs_file(f"{OUT_PATH}{split}.jsonl.gz", rev)), meta


def cmd_eval_amb(spec: str, split: str, tag: str) -> None:
    torch.manual_seed(ACFG["seed"])
    state = State()
    tok = HinglishTokenizer.load(DEFAULT_EXT)
    model, _, _ = load_model(spec, tok)
    records, meta = amb_split(state, split)
    t = Transliterator(model, tok, meta["decode_cap"], device())
    hyps = [t(r["rom"]).output for r in records]
    write_json(OUT / f"hyps_{split}_{tag}.json", hyps)
    log(f"eval-amb {spec} on {split}: {len(hyps)} sentences")


def test_records(split: str) -> list[dict]:
    return read_jsonl_gz(pairs_file(f"{BASE_PATH}{split}.jsonl.gz", BASE_REV))


def cmd_decode_test(spec: str, shard: int, of: int) -> None:
    torch.manual_seed(ACFG["seed"])
    tok = HinglishTokenizer.load(DEFAULT_EXT)
    model, _, _ = load_model(spec, tok)
    cap = json.loads(pairs_file(f"{BASE_PATH}meta.json", BASE_REV).read_text())["decode_cap"]
    t = Transliterator(model, tok, cap, device())
    for split in TEST_SPLITS:
        records = test_records(split)
        with open(OUT / f"hyps_{split}_{shard}.jsonl", "w") as f:
            for i in range(shard, len(records), of):
                r = t(records[i]["rom"])
                f.write(json.dumps({"i": i, "id": records[i]["id"], "hyp": r.output, "chunks": r.chunks},
                                   ensure_ascii=False) + "\n")
                if (i // of) % 500 == 0:
                    f.flush()
                    log(f"shard {shard}: {split} {i}/{len(records)}")


# ---------------------------------------------------------------- runs, scores, pick
def run_log(run: str) -> list[dict]:
    path = f"{ROOT}{run}/logs/{run}.jsonl"
    if path not in remote_files(f"{ROOT}{run}/logs/"):
        return []
    return read_jsonl(Path(hub.download(REPO, path, DL / "logs", repo_type="model")))


def sft(state: State, run: str, *args: str) -> dict:
    """One finetune.sft run over all GPUs (configs/sft_amb.yaml); returns its done.json."""
    d = remote_json(f"{ROOT}{run}/done.json")
    if d:
        log(f"{run}: already done")
        return d
    ngpu = max(1, torch.cuda.device_count())
    t0 = time.time()
    rc = sh([sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={ngpu}",
             "-m", "finetune.sft", "--config", SFT_CONFIG, "--run", run, "--data-revision", state["data_revision"],
             *args])
    state.add_wall(run, time.time() - t0)
    publish(run)
    d = remote_json(f"{ROOT}{run}/done.json")
    if d is None:
        sys.exit(f"[d7f] {run} stopped before the end (exit code {rc}); re-run the kernel to resume it")
    squash_history(run)
    return d


def amb_scores(state: State, spec: str, split: str, tag: str) -> dict:
    """Decode an amb split with a model (worker process) and keep the hypotheses in the state."""
    key = f"hyps_{split}_{tag}"
    if state[key] is None:
        sub(state, f"eval_{split}_{tag}", "eval-amb", "--model", spec, "--split", split, "--tag", tag)
        state.set(**{key: json.loads((OUT / f"{key}.json").read_text())})
    return state[key]


def score_amb(records: list[dict], hyps: list[str], groups: dict) -> list:
    return [score_sentence(r["rom"], r["dev"], h, groups) for r, h in zip(records, hyps, strict=True)]


def runs_and_pick(state: State) -> str:
    t = ACFG["train"]
    kept = {k: v for k, v in target_groups().items() if k in state["data"]["groups_kept"]}
    dev_recs, _ = amb_split(state, "amb_dev")
    v1_dev = summarize(score_amb(dev_recs, amb_scores(state, "main/best", "amb_dev", "v1"), kept), kept)
    runs = []
    for k, lr in enumerate(t["lrs"]):
        run = f"amb_{lr_name(lr)}"
        sft(state, run, "--phase", "B", "--init", t["init"], "--peak-lr", str(lr), "--epochs", str(t["epochs"]),
            "--warmup-steps", str(t["warmup_steps"]), "--eval-every", str(t["eval_every"]),
            "--save-every", str(t["save_every"]), *([] if k == 0 else ["--skip-step0-eval"]))
        runs.append(run)
    first = run_log(runs[0])
    step0 = next((r for r in first if r.get("type") == "val" and r["step"] == 0), None)
    if step0 is None:
        stop(state, f"no step-0 eval in {runs[0]}: v1's dev CER on this plan is unknown")
    v1_cer = step0["dev_cer"]
    limit = v1_cer * (1 + ACFG["selection"]["max_dev_cer_rel_increase"])
    cands = []
    for run, lr in zip(runs, t["lrs"]):
        done = remote_json(f"{ROOT}{run}/done.json")
        vals = [r for r in run_log(run) if r.get("type") == "val"]
        final = next(r for r in vals if r["step"] == done["step"])
        amb = summarize(score_amb(dev_recs, amb_scores(state, f"{run}/final", "amb_dev", run), kept), kept)
        cands.append({"run": run, "lr": lr, "step": done["step"], "dev_cer": final["dev_cer"],
                      "dev_wer": final["dev_wer"], "val_syn_loss": final["val_syn_loss"],
                      "dev_cer_by_step": {r["step"]: r["dev_cer"] for r in vals},
                      "amb_dev_macro": amb["macro"], "amb_dev_micro": amb["micro"], "amb_dev": amb,
                      "eligible": final["dev_cer"] <= limit})
    eligible = [c for c in cands if c["eligible"]]
    sel = {"v1_dev_cer": v1_cer, "dev_cer_limit": round(limit, 6), "v1_amb_dev": v1_dev,
           "candidates": cands, "rule": ACFG["selection"]}
    if not eligible:
        state.set(selection=sel)
        stop(state, f"no run keeps dev CER <= {limit:.4f} (v1 {v1_cer:.4f}): {[(c['run'], c['dev_cer']) for c in cands]}")
    pick = max(eligible, key=lambda c: (c["amb_dev_macro"], -c["dev_cer"]))["run"]
    state.set(selection={**sel, "pick": pick}, pick=pick)
    log(f"pick {pick}: " + ", ".join(f"{c['run']} dev {c['dev_cer']:.4f} amb {c['amb_dev_macro']}" for c in cands)
        + f" (v1 dev {v1_cer:.4f}, amb {v1_dev['macro']})")
    api = hub.get_api()
    for c in cands:                                       # keep only the pick's final/ weights
        for folder in ("best", "final"):
            if c["run"] == pick and folder == "final":
                continue
            try:
                api.delete_folder(f"{ROOT}{c['run']}/{folder}", repo_id=REPO, repo_type="model",
                                  commit_message=f"d7f: delete {c['run']}/{folder}")
            except Exception as e:  # noqa: BLE001 - absent on a re-run
                log(f"delete {c['run']}/{folder}: {type(e).__name__}")
    squash_history("stage7f pick")
    publish("pick")
    return pick


# ---------------------------------------------------------------- test (once) + gate
def test_hyps(state: State, pick: str) -> dict[str, list[dict]]:
    """The pick's test hypotheses: from HF if an earlier session uploaded them, else decoded now (once)."""
    names = {s: f"{RESULTS}/hyps_{s}_{pick}.jsonl" for s in TEST_SPLITS}
    have = set(remote_files(f"{RESULTS}/"))
    if all(n in have for n in names.values()):
        log("test hypotheses already on HF: reusing them, test is not decoded again")
        return {s: read_jsonl(Path(hub.download(REPO, n, DL / "hyps", repo_type="model"))) for s, n in names.items()}
    n_gpu = max(1, torch.cuda.device_count())
    t0 = time.time()
    procs = [subprocess.Popen([sys.executable, "-m", "finetune.stage7f", "decode-test", "--model", f"{pick}/final",
                               "--shard", str(k), "--of", str(n_gpu)],
                              env={**os.environ, "CUDA_VISIBLE_DEVICES": str(k)}) for k in range(n_gpu)]
    codes = [p.wait() for p in procs]
    if any(codes):
        sys.exit(f"[d7f] test decode workers failed: exit codes {codes}")
    out = {}
    for s in TEST_SPLITS:
        rows = sorted((r for k in range(n_gpu) for r in read_jsonl(OUT / f"hyps_{s}_{k}.jsonl")), key=lambda r: r["i"])
        assert [r["i"] for r in rows] == list(range(len(rows))), f"{s}: missing or duplicate hypotheses"
        path = OUT / f"hyps_{s}_{pick}.jsonl"
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        for k in range(n_gpu):
            (OUT / f"hyps_{s}_{k}.jsonl").unlink()
        hub.upload_file(REPO, path, names[s], repo_type="model", message=f"d7f: {s} hypotheses ({pick})")
        out[s] = rows
    state.add_wall("test_decode", time.time() - t0)
    return out


def evaluate(state: State, pick: str) -> dict:
    records = {s: test_records(s) for s in TEST_SPLITS}
    refs = {s: [r["dev"] for r in records[s]] for s in TEST_SPLITS}
    v2_rows = test_hyps(state, pick)
    v1_rows = {s: read_jsonl(Path(hub.download(REPO, f"{STEP6}/hyps_{s}.jsonl", DL / "step6", repo_type="model")))
               for s in TEST_SPLITS}
    train_path = pairs_file(f"{BASE_PATH}train.jsonl.gz", BASE_REV)
    with gzip.open(train_path, "rt", encoding="utf-8") as f:
        lex, lex_stats = te.build_lexicon((r["rom"], r["dev"]) for r in map(json.loads, f))
    table = te.lookup_table(lex)
    systems = {"v1": {s: [r["hyp"] for r in v1_rows[s]] for s in TEST_SPLITS},
               "v2": {s: [r["hyp"] for r in v2_rows[s]] for s in TEST_SPLITS},
               "lookup": {s: [te.baseline(r["rom"], table) for r in records[s]] for s in TEST_SPLITS}}
    tr = records["test_real"]
    parts = {"test_real": {"all": list(range(len(tr))),
                           "clean": [i for i, r in enumerate(tr) if r.get("contamination", "clean") == "clean"]},
             "test_chat": {"all": list(range(len(records["test_chat"])))}}
    stats = {n: {s: {f: te.sentence_stats(out[s], refs[s], fn) for f, fn in FORMS.items()} for s in TEST_SPLITS}
             for n, out in systems.items()}
    test = {n: {s: {p: {f: te.summarize(stats[n][s][f][idx]) for f in FORMS} for p, idx in parts[s].items()}
                for s in TEST_SPLITS} for n in systems}
    test["v2_minus_v1_ci95"] = {s: {p: {f: te.bootstrap(stats["v2"][s][f][idx], stats["v1"][s][f][idx])
                                        for f in FORMS} for p, idx in parts[s].items()} for s in TEST_SPLITS}
    amb_words = te.ambiguous_words(lex)                   # the Step 6 ambiguity slices, for v1 and v2
    step6_slices = {}
    for n in systems:
        hits = [te.ambiguity_hits(r["rom"], r["dev"], h, amb_words)
                for s in TEST_SPLITS for r, h in zip(records[s], systems[n][s])]
        step6_slices[n] = {k: v for k, v in te.slice_report(hits).items() if k != "per_word"}

    # amb_test: v1, v2, lookup; target groups (gate on the kept ones) and regression groups
    amb_recs, _ = amb_split(state, "amb_test")
    tg, rg = target_groups(), regression_groups()
    kept = {k: v for k, v in tg.items() if k in state["data"]["groups_kept"]}
    hyps = {"v1": amb_scores(state, "main/best", "amb_test", "v1"),
            "v2": amb_scores(state, f"{pick}/final", "amb_test", pick),
            "lookup": [te.baseline(r["rom"], table) for r in amb_recs]}
    amb = {}
    for n, h in hyps.items():
        scored_t, scored_r = score_amb(amb_recs, h, tg), score_amb(amb_recs, h, rg)
        amb[n] = {"targets": summarize(scored_t, tg), "kept_targets": summarize(scored_t, kept),
                  "regression": summarize(scored_r, rg),
                  "by_clue": {c: summarize([x for x, r in zip(scored_t, amb_recs) if r["clue"] == c], tg)["macro"]
                              for c in ("before", "after")}}
    amb_rows = [{"rom": r["rom"], "ref": r["dev"], "group": r["group"], "sense": r["sense"], "clue": r["clue"],
                 **{n: hyps[n][i] for n in hyps},
                 **{f"{n}_ok": all(x["correct"] for x in (score_sentence(r["rom"], r["dev"], hyps[n][i], {**tg, **rg})
                                                          or [{"correct": False}]))
                    for n in hyps}} for i, r in enumerate(amb_recs)]

    g = ACFG["release_gate"]
    nc = lambda n, s: test[n][s]["all"]["normalized"]["cer"]  # noqa: E731
    checks = {
        "test_real_cer": {"v1": nc("v1", "test_real"), "v2": nc("v2", "test_real"),
                          "ok": nc("v2", "test_real") <= nc("v1", "test_real") + g["test_real_cer_abs_increase"]},
        "test_chat_cer": {"v1": nc("v1", "test_chat"), "v2": nc("v2", "test_chat"),
                          "ok": nc("v2", "test_chat") <= nc("v1", "test_chat") + g["test_chat_cer_abs_increase"]},
        "amb_test_macro": {"v1": amb["v1"]["kept_targets"]["macro"], "v2": amb["v2"]["kept_targets"]["macro"],
                           "ok": (not g["amb_test_must_improve"])
                           or amb["v2"]["kept_targets"]["macro"] > amb["v1"]["kept_targets"]["macro"]},
        "regression_errors": {"v1": amb["v1"]["regression"]["errors"], "v2": amb["v2"]["regression"]["errors"],
                              "ok": amb["v2"]["regression"]["errors"]
                              <= amb["v1"]["regression"]["errors"] + g["regression_extra_errors"]},
    }
    gate = {"checks": checks, "pass": all(c["ok"] for c in checks.values()), "rule": g}
    log(f"release gate: {'PASS' if gate['pass'] else 'FAIL'} {checks}")
    return {"test": test, "parts_n": {s: {p: len(v) for p, v in parts[s].items()} for s in TEST_SPLITS},
            "lexicon": lex_stats, "step6_ambiguity_slices": step6_slices, "amb_test": amb, "amb_test_rows": amb_rows,
            "gate": gate, "_table": table}


# ---------------------------------------------------------------- release
def release(state: State, pick: str, ev: dict) -> dict:
    tok = HinglishTokenizer.load(DEFAULT_EXT)
    torch.set_num_threads(os.cpu_count() or 1)
    model_pt, ckpt, path = load_model(f"{pick}/final", tok)
    model_pt.eval()
    cap = json.loads(pairs_file(f"{BASE_PATH}meta.json", BASE_REV).read_text())["decode_cap"]
    step = ckpt.get("step") or (ckpt.get("info") or {}).get("step")
    source = {"checkpoint": f"hindi-lm-checkpoints/{ROOT}{pick}/final/model.pt", "sha256": sha256(path),
              "step": int(step) if isinstance(step, (int, float)) else None, "init": f"{ROOT}main/best (v1)",
              "pairs": f"{OUT_PATH}@{state['data_revision'][:10]}", "stage": "D7 Stage 7f (ambiguity fix)"}
    shutil.rmtree(REL_DIR, ignore_errors=True)
    export_release(copy.deepcopy(model_pt), tok, cap, REL_DIR, source)
    rel = load_release(REL_DIR, "cpu")
    tr = test_records("test_real")
    clean = [i for i, r in enumerate(tr) if r.get("contamination", "clean") == "clean"][:3]
    with torch.inference_mode():
        diffs = [float((model_pt(x)[0] - rel.model(x)[0]).abs().max())
                 for x in (torch.tensor([prompt_ids(tok, normalize_rom(tr[i]["rom"]))]) for i in clean)]
    if max(diffs) != 0.0:
        stop(state, f"release gate failed: max logit diff {max(diffs)} vs the .pt checkpoint")
    del model_pt
    torch.set_num_threads(1)

    step6_ex = remote_json(f"{STEP6}/step6_examples.json") or []
    examples = []
    for e in step6_ex:
        out = rel(e["rom"]).output
        st = te.sentence_stats([out], [e["ref"]], te.norm_dev)[0]
        examples.append({"category": e["category"], "rom": e["rom"], "ref": e["ref"], "hyp_cpu": out,
                         "cer_norm": round(float(st[0] / max(st[1], 1)), 4)})
    rows = {r["rom"]: r for r in ev["amb_test_rows"]}
    groups = {**target_groups(), **regression_groups()}
    showcase = []
    for k, pair in enumerate(ACFG["showcase"]):
        for s in pair:
            r = rows[s["rom"]]
            out = rel(s["rom"]).output
            g = groups[r["group"]]
            scored = score_sentence(s["rom"], r["ref"], out, {r["group"]: g}) or []
            showcase.append({"category": "showcase", "pair": k, "pairs_total": len(ACFG["showcase"]),
                             "rom": s["rom"], "ref": r["ref"], "meaning": s["meaning"],
                             "word": r["group"], "sense": r["sense"], "gloss": g.gloss.get(r["sense"]),
                             "hyp_cpu": out, "lookup": r["lookup"], "v1": r["v1"],
                             "model_ok": bool(scored) and all(x["correct"] for x in scored),
                             "lookup_ok": r["lookup_ok"], "v1_ok": r["v1_ok"]})
    for e in showcase:                                    # a pair is shown only if both sentences are right
        e["pair_ok"] = all(x["model_ok"] for x in showcase if x["pair"] == e["pair"])
    write_json(REL_DIR / "examples.json", examples + showcase)
    step6 = remote_json(f"{STEP6}/step6.json") or {}
    (REL_DIR / "README.md").write_text(model_card(state, pick, ev, showcase, source, step6.get("latency", {})))
    return {"source": source, "examples": examples, "showcase": showcase}


def _row(name: str, d: dict) -> str:
    x, r = d["normalized"], d["raw"]
    ci = x.get("cer_ci95", [None, None])
    return (f"| {name} | {x['n']:,} | **{x['cer']:.3f}** [{ci[0]:.3f}, {ci[1]:.3f}] | {x['wer']:.3f} | "
            f"{x['exact_match']:.3f} | {r['cer']:.3f} |")


def model_card(state: State, pick: str, ev: dict, showcase: list[dict], source: dict, latency: dict) -> str:
    t, amb = ev["test"], ev["amb_test"]
    data = state["data"]
    lat = latency.get("cpu_1_thread_test_chat", {})
    acc = lambda x: "—" if x is None else f"{x:.2f}"  # noqa: E731
    group_rows = []
    for rom, g in target_groups().items():
        for s in g.senses:
            v = {n: amb[n]["targets"]["groups"][rom]["senses"][s] for n in ("lookup", "v1", "v2")}
            group_rows.append(f"| `{rom}` → {s} ({g.gloss.get(s)}) | {v['v2']['n']} | {acc(v['lookup']['acc'])} | "
                              f"{acc(v['v1']['acc'])} | **{acc(v['v2']['acc'])}** |")
    shown = [s for s in showcase if s["pair_ok"]]
    show_rows = [f"| `{s['rom']}` | {s['lookup']} | {s['hyp_cpu']} | {s['meaning']} |" for s in shown]
    tr = data["train"]
    return f"""---
language:
- hi
tags:
- transliteration
- hinglish
- devanagari
- hindi
---

# Hinglish → Devanagari, 61M (trained from scratch) — v2

Turns Hindi typed in Latin letters into Devanagari, choosing between words that are typed the same way
by reading the whole sentence:

| input | word lookup | this model | meaning |
| --- | --- | --- | --- |
{chr(10).join(show_rows)}

(Minimal pairs from the hand-written test set, never trained on: the {len(shown) // 2} of {len(ACFG['showcase'])} pairs
this version gets right in both sentences. Full per-word accuracy is below.)

- A 61M-parameter LLaMA-style decoder, **pretrained from scratch** on 1.94B tokens of cleaned Hindi, then
  fine-tuned on 600k synthetic Hinglish → Devanagari pairs (v1), then on {tr['amb']:,} pairs targeting words with one
  Roman spelling and two Hindi words, mixed with {tr['replay']:,} of the original pairs (v2, this version).
- The tokenizer's Hindi pieces are unchanged. Latin input is one token per character; the output is masked to Devanagari.
- Code, data pipeline, training logs and evaluation: https://github.com/Prateek-Tiwari10/Hinglish-translit
- Not a `transformers` model. Load it with `finetune/translit.py` from the GitHub repo (below).

## Same spelling, different word

v1 picked the more frequent word, above all when the deciding clue comes after the word. v2 was trained on real
Hindi sentences containing both words, romanized to the shared spelling. Accuracy on a hand-written test set
(never trained on; {amb['v2']['targets']['occurrences']} occurrences):

| Roman word → Hindi word | n | word lookup | v1 | v2 |
| --- | --- | --- | --- | --- |
{chr(10).join(group_rows)}

- Mean over meanings: lookup {acc(amb['lookup']['targets']['macro'])}, v1 {acc(amb['v1']['targets']['macro'])}, **v2 {acc(amb['v2']['targets']['macro'])}**.
- Clue after the word: v1 {acc(amb['v1']['by_clue']['after'])} → v2 {acc(amb['v2']['by_clue']['after'])}; clue before: v1 {acc(amb['v1']['by_clue']['before'])} → v2 {acc(amb['v2']['by_clue']['before'])}.
- Groups trained: {', '.join(data['groups_kept'])}{'; dropped (too few sentences): ' + ', '.join(data['groups_dropped']) if data['groups_dropped'] else ''}.
- *main* (मैं/में) and *ki* (की/कि), learned by v1: {amb['v1']['regression']['errors']} → {amb['v2']['regression']['errors']} errors on the same test set.

## Results on the held-out test sets

Normalized scoring (NFC, nukta ignored, a final `।` ignored); 95% bootstrap CI over sentences.

| test set | n | CER [95% CI] | WER | exact | raw CER |
| --- | --- | --- | --- | --- | --- |
{_row("v2, Dakshina test, all", t["v2"]["test_real"]["all"])}
{_row("v2, Dakshina test, clean (not in pretraining)", t["v2"]["test_real"]["clean"])}
{_row("v2, chat sentences (private set)", t["v2"]["test_chat"]["all"])}
{_row("v1, Dakshina test, all", t["v1"]["test_real"]["all"])}
{_row("v1, chat sentences", t["v1"]["test_chat"]["all"])}
{_row("Word-lookup baseline, Dakshina all", t["lookup"]["test_real"]["all"])}
{_row("Word-lookup baseline, chat", t["lookup"]["test_chat"]["all"])}

- **CPU speed** (measured on v1; same architecture and decoding): {lat.get('p50_ms', float('nan')):.0f} ms median per chat
  sentence on one CPU thread (p95 {lat.get('p95_ms', float('nan')):.0f} ms), greedy with a KV cache.

## Use

```bash
git clone https://github.com/Prateek-Tiwari10/Hinglish-translit && cd Hinglish-translit
pip install torch sentencepiece safetensors huggingface_hub pyyaml numpy
```

```python
from huggingface_hub import snapshot_download
from finetune.translit import load_release

t = load_release(snapshot_download("{PUBLIC_REPO}"))
print(t("wo pita hai, isliye uska liver kharab hai").output)
```

## Limitations

- **Transliteration only.** Fine-tuning erased the base model's plain-Hindi ability (language-model loss on held-out
  Hindi rose from 2.79 to 8.75 in v1).
- **Ambiguity is fixed only for the trained words** ({', '.join(data['groups_kept'])}, plus *main* and *ki*). Other words
  with one spelling and two meanings can still get the more frequent word. The ambiguity test set is small and
  hand-written for this check.
- **Training pairs are synthetic** (real Hindi sentences romanized by a generator); test inputs are human-typed.
- **Contamination:** about 75% of Dakshina test sentences appear in the pretraining text, so results are also reported on the clean part.

## Files

`model.safetensors` (fp32, tied embeddings), `config.json` (architecture, decode settings, source checkpoint),
`tokenizer_ext.json` + `hi_unigram_10240.model` (tokenizer), `examples.json` (test examples and the showcase above).
Source: `{source["checkpoint"]}` (from `{source["init"]}`), sha256 `{source["sha256"][:16]}…`. v1 is the previous commit of this repo.
"""


# ---------------------------------------------------------------- the pipeline
def pipeline() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    state = State()
    state.set()
    if state["finished"]:
        log(f"Stage 7f already finished at {state['finished']}; nothing to do")
        return
    if cfg["data"]["path"] != OUT_PATH:
        sys.exit(f"[d7f] {SFT_CONFIG} data.path {cfg['data']['path']!r} != {ACFG_PATH} data.out_path {OUT_PATH!r}")
    build_data(state)
    publish("data")
    pick = state["pick"] or runs_and_pick(state)
    ev = evaluate(state, pick)
    table = ev.pop("_table")
    del table
    result = {"config": ACFG, "config_hash": config_hash(ACFG_PATH), "data": state["data"],
              "data_revision": state["data_revision"], "selection": state["selection"], "pick": pick,
              **{k: v for k, v in ev.items() if k != "amb_test_rows"},
              "release": {"repo": PUBLIC_REPO, "status": "not released (gate failed)", "commit": None}}
    write_json(OUT / "amb_test_rows.json", ev["amb_test_rows"])     # hand-written sentences only: no test_chat
    if ev["gate"]["pass"]:
        rel = release(state, pick, ev)
        result["release"].update(source=rel["source"], showcase=rel["showcase"], status="pending")
        write_json(OUT / "stage7f.json", result)
        publish("before release")                     # the numbers are safe on HF even if publishing fails
        try:
            api = hub.get_api()
            info = hub._retry(lambda: api.upload_folder(folder_path=str(REL_DIR), repo_id=PUBLIC_REPO,
                                                        repo_type="model",
                                                        commit_message=f"v2: D7 Stage 7f ambiguity fix ({pick}/final)"),
                              "upload release")
            commit = getattr(info, "oid", None) or api.model_info(PUBLIC_REPO).sha
            result["release"].update(status="published", commit=commit,
                                     files=sorted(p.name for p in REL_DIR.iterdir()))
            log(f"release published: {PUBLIC_REPO}@{commit}")
        except Exception as e:  # noqa: BLE001 - the release folder stays in the kernel output
            result["release"]["status"] = f"failed: {type(e).__name__}: {e}"
            log(f"release upload FAILED ({type(e).__name__}); folder kept in {REL_DIR}")
    write_json(OUT / "stage7f.json", result)
    state.set(finished=time.strftime("%Y-%m-%d %H:%M:%S"), release=result["release"]["status"])
    publish("all")
    log(f"Stage 7f finished: gate {'PASS' if ev['gate']['pass'] else 'FAIL'}; release {result['release']['status']}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("cmd", nargs="?", default="pipeline", choices=["pipeline", "eval-amb", "decode-test"])
    p.add_argument("--model")
    p.add_argument("--split", choices=["amb_dev", "amb_test"])
    p.add_argument("--tag")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--of", type=int, default=1)
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.cmd == "eval-amb":
        cmd_eval_amb(args.model, args.split, args.tag)
    elif args.cmd == "decode-test":
        cmd_decode_test(args.model, args.shard, args.of)
    else:
        pipeline()


if __name__ == "__main__":
    main()
