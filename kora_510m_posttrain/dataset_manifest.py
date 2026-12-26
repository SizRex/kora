"""Offline data contracts. Fail closed on missing splits, licenses or lexical leaks."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

from posttrain_common import BOS, END, SPECIAL, digest, sha256_file

PERMISSIVE = frozenset(("MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "CC-BY-4.0"))
# Local inputs are normalized JSONL. Dataset revisions and attribution travel with the run.
RECIPE = {
    "gsm8k": dict(dataset="openai/gsm8k", config="main", license="MIT",
                  revision="740312add88f781978c0658806c59bc2815b9866", split="train"),
    "mbpp": dict(dataset="google-research-datasets/mbpp", config="full", license="CC-BY-4.0",
                 revision="4bb6404fdc6cacfda99d4ac4205087b89d32030c", split="train"),
    "numina": dict(dataset="project-numina/NuminaMath-CoT", config="default", license="Apache-2.0",
                   revision="9d8d210c9f6a36c8f3cd84045668c9b7800ef517", split="train"),
    **{f"owned-{license_id}": dict(dataset="first-party", license=license_id, split="train")
       for license_id in sorted(PERMISSIVE)},
}
EVALUATION = {
    "humaneval": dict(dataset="openai/human-eval", license="MIT", rows=164),
    "mbpp": dict(dataset="google-research-datasets/mbpp", license="CC-BY-4.0", rows=500),
    "gsm8k": dict(dataset="openai/gsm8k", license="MIT", rows=1319),
    "arc_easy": dict(dataset="allenai/ai2_arc/ARC-Easy", license="CC-BY-SA-4.0", rows=2376),
    "arc_challenge": dict(dataset="allenai/ai2_arc/ARC-Challenge", license="CC-BY-SA-4.0", rows=1172),
}


def jsonl(path):
    with Path(path).open(encoding="utf-8-sig") as src:
        for i, line in enumerate(src, 1):
            if line.strip():
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError(f"Expected an object at row {i}")
                yield row


def tokens(s):
    return re.findall(r"\w+", unicodedata.normalize("NFKC", s).casefold())


def fingerprint(words):
    return hashlib.sha256(" ".join(words).encode("utf-8")).hexdigest()


def grams(words):
    return (tuple(words[i:i + 13]) for i in range(len(words) - 12))


def prompt_text(row):
    if isinstance(row, str):
        return row
    if row.get("messages"):
        return "\n".join(m["content"] for m in row["messages"] if m["role"] == "user")
    for key in ("prompt", "question", "problem", "text"):
        if isinstance(row.get(key), str) and row[key].strip():
            return row[key]
    raise ValueError("Missing or empty prompt")


def fields_to_scan(row):
    prompt = prompt_text(row)
    yield prompt
    if isinstance(row, str):
        return
    for m in row.get("messages", []):
        if m.get("role") != "system":
            yield m["content"]
    for field in ("prompt", "text", "question", "problem", "starter", "response", "code", "test",
                  "test_setup_code", "solution", "canonical_solution", "answer"):
        if isinstance(row.get(field), str):
            yield row[field]
    for key in ("test_list", "tests", "challenge_test_list"):
        yield from row.get(key) or []
    if isinstance(row.get("choices"), dict):
        for choice in row["choices"]["text"]:
            yield prompt + " " + choice


class Exclusions:
    def __init__(self):
        self.hashes, self.index, self.mbpp = {}, {}, set()

    def add(self, name, row):
        words = tokens(prompt_text(row))
        if not words:
            raise ValueError("Empty held-out prompt")
        self.hashes[fingerprint(words)] = name
        for field in fields_to_scan(row):
            for gram in grams(tokens(field)):
                self.index[gram] = name
        if name == "mbpp" and not isinstance(row, str) and "task_id" in row:
            self.mbpp.add(str(row["task_id"]))

    def match(self, row):
        if (isinstance(row, dict) and row.get("source") == "mbpp"
                and str(row.get("task_id")) in self.mbpp):
            return "mbpp", "task_id"
        for field in fields_to_scan(row):
            words = tokens(field)
            sha = fingerprint(words)
            if sha in self.hashes:
                return self.hashes[sha], "sha256"
            for gram in grams(words):
                if gram in self.index:
                    return self.index[gram], "13gram"
        return None


def decontam_check(training, heldout):
    """Report exact normalized prompt SHA-256 and contiguous 13-token intersections."""
    if isinstance(heldout, Exclusions):
        guard = heldout
    else:
        guard = Exclusions()
        if not isinstance(heldout, dict):
            heldout = {"heldout": heldout}
        for name, rows in heldout.items():
            for row in rows:
                guard.add(name, row)
    counts, examples, total = Counter(), [], 0
    for i, row in enumerate(training):
        total += 1
        match = guard.match(row)
        if match:
            source, kind = match
            counts[kind] += 1
            if len(examples) < 20:
                examples.append(dict(index=i, benchmark=source, match=kind))
    return dict(checked=total, leaks=sum(counts.values()), reasons=dict(counts), examples=examples,
                heldout_prompts=len(guard.hashes), heldout_13grams=len(guard.index),
                normalization="NFKC+casefold+alnum_words", ngram=13)


def read_holdout(root, *, mini=False):
    root, guard, sets, manifest = Path(root), Exclusions(), {}, {}
    for name in (*EVALUATION, "natural"):
        path = root / f"{name}.jsonl"
        rows = list(jsonl(path))
        spec = EVALUATION.get(name)
        if not rows or (spec and not mini and len(rows) != spec["rows"]):
            raise ValueError(f"Missing or incomplete held-out split {name}")
        seen = set()
        for row in rows:
            if row.get("split", "test") != "test":
                raise ValueError(f"Non-test example in {name}")
            key = str(row.get("task_id", row.get("id", fingerprint(tokens(prompt_text(row))))))
            if key in seen:
                raise ValueError(f"Duplicate held-out ID in {name}")
            seen.add(key)
            if spec and row.get("license", spec["license"]) != spec["license"]:
                raise ValueError(f"Held-out license mismatch for {name}")
            if not spec and (row.get("license") not in PERMISSIVE or not row.get("text", "").strip()):
                raise ValueError("Natural text needs a permissive license and nonempty text")
            guard.add(name, row)
        sets[name] = rows
        manifest[name] = dict(rows=len(rows), sha256=sha256_file(path), split="test",
                              license=spec["license"] if spec else sorted({r["license"] for r in rows}),
                              dataset=spec["dataset"] if spec else "natural")
    return sets, guard, manifest


def validate_license(row, split="train"):
    source = row.get("source")
    recipe = RECIPE.get(source)
    if (recipe is None or row.get("license") not in PERMISSIVE or recipe["license"] != row["license"]
            or row.get("split") != split):
        raise ValueError("Unapproved source, license or split")
    if recipe["dataset"] != "first-party":
        allowed_splits = (recipe["split"], "validation")
        if row.get("revision") != recipe["revision"] or split not in allowed_splits:
            raise ValueError("Unpinned dataset revision or disallowed split")
    if source == "mbpp" and "task_id" not in row:
        raise ValueError("MBPP requires the upstream task ID")
    return source


def training_data(args, *, validation=None):
    _, guard, heldout = read_holdout(args.holdout, mini=args.mini_fixtures)
    report = dict(heldout=heldout, heldout_sha256=digest(heldout), mini_fixtures=args.mini_fixtures)
    result = {}
    for split, path in (("validation", validation), ("train", args.train)):
        if path is None:
            continue
        rows = list(jsonl(path))
        if not rows:
            raise ValueError(f"Empty {split} input")
        counts, seen = Counter(), set()
        for row in rows:
            counts[validate_license(row, split)] += 1
            words = tokens(prompt_text(row))
            key = fingerprint(words)
            if not words or key in seen:
                raise ValueError(f"Empty or duplicate prompt in {split}")
            seen.add(key)
            if "allowed_ids" in row and not args.mini_fixtures:
                raise ValueError("Constrained fixture actions are forbidden for real data")
        check = decontam_check(rows, guard)
        if check["leaks"]:
            raise ValueError(f"Contamination in {split}: {json.dumps(check, sort_keys=True)}")
        report[split] = dict(sha256=sha256_file(path), rows=len(rows), contamination=check,
                             sources={k: dict(RECIPE[k], split=split, rows=v) for k, v in counts.items()})
        if split == "validation":
            for row in rows:
                guard.add("validation", row)
        result[split] = rows
    return result, report


class Codec:
    """Bind all eight single-ID delimiters to the actual ByteLevel BPE vocabulary."""

    def __init__(self, path, config, *, mini=False):
        self.sha256 = sha256_file(path)
        self.vocab = config.vocab
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        self.fixture = payload.get("format") == "mini-ascii-v1"
        if mini and (config.d != 64 or config.layers != 5
                     or (config.vocab != 128 if self.fixture else config.vocab not in (128, 32768))):
            raise ValueError("Only the production mini proxy can use fixtures")
        if self.fixture:
            if not mini or payload.get("special") != list(SPECIAL):
                raise ValueError("Fixture tokenizer outside the CPU qualification profile")
            self.alphabet = list(SPECIAL) + [chr(i) for i in range(32, 127)] + ["\n", "\t"]
            self.alphabet.extend(payload.get("extra", []))
            if len(set(self.alphabet)) != len(self.alphabet) or len(self.alphabet) > self.vocab:
                raise ValueError("Invalid fixture vocabulary")
            self.lookup = {s: i for i, s in enumerate(self.alphabet)}
        else:
            from tokenizers import Tokenizer
            from eval_510m import tokenizer_bytes
            tokenizer_bytes(path, config.vocab)
            self.tokenizer = Tokenizer.from_file(str(path))
            if self.tokenizer.get_vocab_size() != self.vocab:
                raise ValueError("Unexpected added vocabulary rows")
            for idx, token in enumerate(SPECIAL):
                if self.tokenizer.encode(token, add_special_tokens=False).ids != [idx]:
                    raise ValueError("Non-atomic chat control ID")
        for sample in ("line 1\nline 2", " x += 2"):
            if self.decode(self.encode(sample)) != sample:
                raise ValueError("Tokenizer does not preserve chat content")

    def encode(self, text):
        if not isinstance(text, str) or any(t in text for t in SPECIAL[:6]):
            raise ValueError("Role, boundary and stop controls cannot be embedded in content")
        if self.fixture:
            ids = [self.lookup[c] for c in text]
        else:
            ids = self.tokenizer.encode(text, add_special_tokens=False).ids
        if any(i < 6 or i >= self.vocab for i in ids):
            raise ValueError("Content encoded a reserved control ID")
        return ids

    def decode(self, ids):
        if self.fixture:
            return "".join(self.alphabet[i] if 0 <= i < len(self.alphabet) else "?" for i in ids)
        return self.tokenizer.decode(list(ids), skip_special_tokens=False)


def conversation(codec, messages, *, generate=False):
    """Return tokens and a target-side mask, before the one-position label shift."""
    ids, mask = [BOS], [False]
    expected = "user"
    for i, message in enumerate(messages):
        role = message["role"]
        if role == "system" and i == 0:
            pass
        elif role == expected:
            expected = "assistant" if role == "user" else "user"
        else:
            raise ValueError("Require alternating user and assistant turns after an optional system")
        body = codec.encode(message["content"])
        if not body:
            raise ValueError("Empty message")
        ids.extend([SPECIAL.index(f"<|{role}|>"), *body, END])
        mask.extend([False] + [role == "assistant"] * (len(body) + 1))
    if generate:
        if expected != "assistant":
            raise ValueError("Generation must follow a user turn")
        ids.append(SPECIAL.index("<|assistant|>"))
        mask.append(False)
    elif expected != "user" or not any(mask):
        raise ValueError("Supervised conversations must end in an assistant answer")
    return ids, mask


def prompt_ids(codec, row):
    messages = row.get("messages")
    if messages is None:
        messages = ([dict(role="system", content=row["system"])] if row.get("system") else [])
        messages.append(dict(role="user", content=prompt_text(row)))
    return conversation(codec, messages, generate=True)[0]


if __name__ == "__main__":
    print(json.dumps(dict(training=RECIPE, heldout=EVALUATION), indent=2, sort_keys=True))
