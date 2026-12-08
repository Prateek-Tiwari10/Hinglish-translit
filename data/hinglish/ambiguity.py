"""D7 Stage 7f: ambiguity groups, the forced-spelling romanizer, sense-level scoring, data planning.

A group is one Roman spelling shared by two Hindi words (senses): pita -> पिता (father) / पीता (drinks).
Scoring counts only positions where the Roman word is the group's spelling and the reference word is
one of its forms; the hypothesis is right there if a word-level alignment pairs that reference word
with a hypothesis word of the same sense (so कहां for कहाँ counts as right).

Pure Python (no model, no HF): tests/test_ambiguity.py covers every rule. Numbers: configs/ambiguity.yaml.
"""

import math
import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from data.config import REPO_ROOT
from data.hinglish.romanize import Romanizer
from data.normalize import normalize
from eval.translit_eval import dev_words, edge_strip, matched_ref_positions, rom_words, word_key

CLUES = ("before", "after", "mixed")
_DEV_LETTER = "\u0900-\u0963\u0966-\u097f\u200c\u200d"     # Devanagari block minus the dandas, plus ZWNJ / ZWJ


@dataclass(frozen=True)
class Group:
    rom: str
    senses: dict            # canonical form -> tuple of forms (spelling variants of that word)
    gloss: dict             # canonical form -> English meaning

    @property
    def sense_of(self) -> dict[str, str]:
        """word_key(form) -> canonical form."""
        return {word_key(f): s for s, forms in self.senses.items() for f in forms}


def load_groups(acfg: dict, key: str = "groups") -> dict[str, Group]:
    """{roman spelling: Group} from configs/ambiguity.yaml (forms NFC-normalized)."""
    out = {}
    for rom, g in (acfg.get(key) or {}).items():
        senses = {unicodedata.normalize("NFC", s): tuple(unicodedata.normalize("NFC", f) for f in forms)
                  for s, forms in g["senses"].items()}
        gloss = {unicodedata.normalize("NFC", s): m for s, m in (g.get("gloss") or {}).items()}
        out[rom] = Group(rom, senses, gloss)
    return out


def form_index(groups: dict[str, Group]) -> dict[str, tuple[str, str]]:
    """word_key(form) -> (group spelling, canonical sense), over all groups."""
    out = {}
    for g in groups.values():
        for k, s in g.sense_of.items():
            if k in out and out[k] != (g.rom, s):
                raise ValueError(f"form {k!r} is in two groups: {out[k]} and {(g.rom, s)}")
            out[k] = (g.rom, s)
    return out


def form_pattern(groups: dict[str, Group]) -> tuple[re.Pattern, dict[str, tuple[str, str]]]:
    """(regex of every form as a whole Devanagari word, form -> (group spelling, sense)), for the corpus scan.

    A match may not touch another Devanagari letter or sign (so कम never matches inside कमरा or काम);
    spaces, punctuation and dandas are boundaries. Forms are matched as written (NFC).
    """
    exact = {}
    for g in groups.values():
        for s, forms in g.senses.items():
            for f in forms:
                exact[f] = (g.rom, s)
    alts = "|".join(re.escape(f) for f in sorted(exact, key=len, reverse=True))
    return re.compile(f"(?<![{_DEV_LETTER}])(?:{alts})(?![{_DEV_LETTER}])"), exact


def find_targets(text: str, pattern: re.Pattern, exact: dict[str, tuple[str, str]]) -> list[tuple[str, str]]:
    """(group spelling, sense) of every whole-word form match in text, in order."""
    return [exact[m.group(0)] for m in pattern.finditer(text)]


def target_senses(text: str, index: dict[str, tuple[str, str]]) -> list[tuple[str, str]]:
    """(group spelling, sense) of every target word in a Devanagari sentence, in order."""
    out = []
    for tok in text.split():
        hit = index.get(word_key(edge_strip(tok)))
        if hit:
            out.append(hit)
    return out


# ---------------------------------------------------------------- romanization
class ForcedRomanizer(Romanizer):
    """The Stage 7c romanizer, except that a target word takes its group's spelling with p force_p.

    Otherwise the word is spelled as usual (shortcuts -> lexicon -> rules); noise is applied after, as
    for every word. A forced spelling is reported with source "shortcut": it is a chat spelling table entry.
    """

    def __init__(self, lexicon, generator_cfg: dict, groups: dict[str, Group], force_p: float) -> None:
        super().__init__(lexicon, generator_cfg)
        self.force = {k: rom for k, (rom, _) in form_index(groups).items()}
        self.force_p = force_p

    def word(self, unit, rng):
        rom = self.force.get(word_key(unit))
        if rom is not None and (self.force_p >= 1.0 or rng.random() < self.force_p):
            return rom, "shortcut"
        return super().word(unit, rng)


# ---------------------------------------------------------------- scoring
def _canon(words: list[str], sense_of: dict[str, str]) -> list[str]:
    """Comparison keys: a target form becomes <its sense>, any other word its word_key."""
    out = []
    for w in words:
        k = word_key(w)
        s = sense_of.get(k)
        out.append(f"<{s}>" if s else k)
    return out


def score_sentence(rom: str, ref: str, hyp: str, groups: dict[str, Group]) -> list[dict] | None:
    """One record per scored position (group, sense, position, correct); None if rom and ref do not align."""
    rw, refw = rom_words(rom), dev_words(ref)
    if len(rw) != len(refw):
        return None
    sense_of = {k: s for g in groups.values() for k, s in g.sense_of.items()}
    hits = matched_ref_positions(_canon(refw, sense_of), _canon(dev_words(hyp), sense_of))
    out = []
    for i, w in enumerate(rw):
        g = groups.get(w)
        if g is None:
            continue
        sense = g.sense_of.get(word_key(refw[i]))
        if sense is not None:
            out.append({"group": w, "sense": sense, "position": i, "correct": i in hits})
    return out


def summarize(scored: list[list[dict] | None], groups: dict[str, Group]) -> dict:
    """Accuracy per group and sense; macro = mean over senses (of `groups`) that occur; micro = pooled.

    scored: score_sentence outputs, one per sentence (None = not aligned, counted in `unaligned`).
    """
    per = defaultdict(lambda: [0, 0])
    unaligned = 0
    for recs in scored:
        if recs is None:
            unaligned += 1
            continue
        for r in recs:
            if r["group"] in groups:
                per[r["group"], r["sense"]][0] += 1
                per[r["group"], r["sense"]][1] += r["correct"]
    out_groups = {}
    for rom, g in groups.items():
        senses = {s: {"n": per[rom, s][0], "correct": per[rom, s][1],
                      "acc": round(per[rom, s][1] / per[rom, s][0], 4) if per[rom, s][0] else None,
                      "gloss": g.gloss.get(s)} for s in g.senses}
        n = sum(v["n"] for v in senses.values())
        c = sum(v["correct"] for v in senses.values())
        out_groups[rom] = {"n": n, "correct": c, "errors": n - c, "acc": round(c / n, 4) if n else None,
                           "senses": senses}
    accs = [v["acc"] for g in out_groups.values() for v in g["senses"].values() if v["acc"] is not None]
    n = sum(g["n"] for g in out_groups.values())
    c = sum(g["correct"] for g in out_groups.values())
    return {"sentences": len(scored), "unaligned": unaligned, "occurrences": n, "correct": c, "errors": n - c,
            "micro": round(c / n, 4) if n else None,
            "macro": round(sum(accs) / len(accs), 4) if accs else None, "groups": out_groups}


# ---------------------------------------------------------------- data planning
def plan_sense(sentences: list[str], bcfg: dict) -> dict:
    """Split one sense's (already shuffled) unique sentences into amb_dev and training draws.

    amb_dev: the first dev_per_sense sentences, if at least min_dev_pool exist. Training: the next
    cap_per_sense; a sense with fewer than min_per_sense is repeated (repeat index r gives a new
    romanization) up to repeat_max times each, capped at min_per_sense draws.
    """
    n = len(sentences)
    if n < bcfg["min_usable_per_sense"]:
        return {"available": n, "dropped": True, "dev": [], "train": []}
    n_dev = bcfg["dev_per_sense"] if n >= bcfg["min_dev_pool"] else 0
    dev, rest = sentences[:n_dev], sentences[n_dev:n_dev + bcfg["cap_per_sense"]]
    reps = 1
    if 0 < len(rest) < bcfg["min_per_sense"]:
        reps = min(bcfg["repeat_max"], math.ceil(bcfg["min_per_sense"] / len(rest)))
    train = [(s, r) for r in range(reps) for s in rest]
    if reps > 1:
        train = train[:max(len(rest), bcfg["min_per_sense"])]
    return {"available": n, "dropped": False, "dev": dev, "train": train, "unique_train": len(rest), "repeats": reps}


def balance(train: dict[str, list], max_ratio: float) -> dict[str, list]:
    """Trim each sense's draws to at most max_ratio x the smallest sense's draws (order kept)."""
    smallest = min(len(v) for v in train.values())
    limit = max(smallest, math.floor(smallest * max_ratio))
    return {s: v[:limit] for s, v in train.items()}


# ---------------------------------------------------------------- the hand-written test set
def read_amb_test(path: str | Path) -> list[dict]:
    """Rows of data/hinglish/amb_test.txt: rom | dev | group | sense | clue ('#' lines are comments)."""
    path = Path(path) if Path(path).is_absolute() else REPO_ROOT / path
    rows = []
    for ln, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        parts = [p.strip() for p in line.split("|")]
        if len(parts) != 5:
            raise ValueError(f"{path}:{ln}: expected 5 fields 'rom | dev | group | sense | clue', got {len(parts)}")
        rom, dev, group, sense, clue = parts
        rows.append({"line": ln, "rom": rom, "dev": normalize(dev), "group": group,
                     "sense": unicodedata.normalize("NFC", sense), "clue": clue})
    return rows


def check_amb_test(rows: list[dict], groups: dict[str, Group]) -> list[str]:
    """Problems in the test set: unknown group / clue, rom and dev not aligned 1:1, no scored position,
    or a scored position whose reference sense differs from the row's sense (unless sense is 'mixed')."""
    problems = []
    for r in rows:
        where = f"line {r['line']} ({r['rom']!r})"
        g = groups.get(r["group"])
        if g is None:
            problems.append(f"{where}: unknown group {r['group']!r}")
            continue
        if r["clue"] not in CLUES:
            problems.append(f"{where}: clue {r['clue']!r} not in {CLUES}")
        if r["sense"] != "mixed" and r["sense"] not in g.senses:
            problems.append(f"{where}: sense {r['sense']!r} not in group {r['group']!r}")
        scored = score_sentence(r["rom"], r["dev"], r["dev"], {r["group"]: g})
        if scored is None:
            problems.append(f"{where}: {len(rom_words(r['rom']))} Roman words vs {len(dev_words(r['dev']))} Hindi words")
            continue
        if not scored:
            problems.append(f"{where}: no '{r['group']}' word with a {r['group']} form in the reference")
        elif r["sense"] != "mixed" and any(x["sense"] != r["sense"] for x in scored):
            problems.append(f"{where}: reference senses {[x['sense'] for x in scored]} != row sense {r['sense']!r}")
        elif r["sense"] == "mixed" and len({x["sense"] for x in scored}) < 2:
            problems.append(f"{where}: sense 'mixed' but only {[x['sense'] for x in scored]} in the reference")
    return problems
