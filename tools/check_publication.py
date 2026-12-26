"""Check publishable Git files, decoded JSON strings, PNG metadata and Markdown links offline."""

from __future__ import annotations

import json
import posixpath
import re
import struct
import subprocess
import sys
import zlib
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

try:
    from github_slugger import GithubSlugger
    from markdown_it import MarkdownIt
except ModuleNotFoundError as exc:
    raise SystemExit(
        f"Missing optional dependency ({exc.name}) required for Markdown anchor verification. "
        "Install with: pip install markdown-it-py==4.4.0 github-slugger==0.0.3"
    ) from exc

ROOT = Path(__file__).resolve().parents[1]
RULES = {
    "Cyrillic": re.compile(r"[\u0400-\u04ff]"),
    # A drive is a single letter, not the last letter of an HTTP(S) scheme.
    "drive paths": re.compile(r"(?<![A-Za-z0-9_])[A-Za-z]:[\\/]"),
    "emails": re.compile(r"\b[\w.%+-]{1,64}@[a-zA-Z0-9.-]{1,253}\.[a-zA-Z]{2,}\b"),
    "credential patterns": re.compile(
        r"(?i)\b(?:gh[pousr]_[\w-]{24,}|github_pat_[\w-]{20,}|AKIA[A-Z0-9]{16}|sk-[\w-]{20,}"
        r"|hf_[a-z0-9]{24,}|AIza[0-9a-z_-]{35}|xox[baprs]-[a-z0-9-]{25,}"
        r"|eyJ[\w-]{10,}\.[\w-]{10,}\.[\w-]{10,}|Bearer [a-z0-9._=-]{15,})"
        r"|-----BEGIN (?:OPENSSH |RSA |EC |DSA |ENCRYPTED )?PRIVATE KEY-----"
        r"|\b(?:api[_-]?key|client[_-]?secret|auth[_-]?token|password|access[_-]?token|"
        r"aws[_-]?secret[_-]?access[_-]?key)[\"']?\s*[:=]\s*[\"'][\w+/_.=!-]{10,}[\"']"
    ),
}


class References(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []
        self.anchors = set()

    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        for key in ("id", "name"):
            if values.get(key):
                self.anchors.add(values[key])
        for key in ("href", "src"):
            if values.get(key):
                self.links.append(values[key])
        if values.get("srcset"):
            self.links.extend(item.split()[0] for item in values["srcset"].split(",") if item.strip())


def parse_markdown(text):
    """Parse reference links, inline markup, HTML pictures and GFM tables, excluding code."""
    parser = MarkdownIt("commonmark", {"html": True}).enable("table")
    document = References()
    slugger = GithubSlugger()
    heading = False
    for node in parser.parse(text):
        if node.type == "heading_open":
            heading = True
        elif node.type == "heading_close":
            heading = False
        elif node.type == "html_block":
            document.feed(node.content)
        elif node.type == "inline":
            title = []
            for part in node.children:
                if part.type == "html_inline":
                    document.feed(part.content)
                elif part.type in ("text", "code_inline"):
                    title.append(part.content)
                elif part.type in ("image", "link_open"):
                    document.links.append(part.attrGet("src" if part.type == "image" else "href"))
            if heading:
                document.anchors.add(slugger.slug("".join(title)))
    document.close()
    return document


def png_text(raw):
    if not raw.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("invalid PNG signature")
    i = 8
    while i < len(raw):
        n = struct.unpack_from(">I", raw, i)[0]
        tag = raw[i + 4:i + 8]
        end = i + 8 + n
        if zlib.crc32(raw[i + 4:end]) != struct.unpack_from(">I", raw, end)[0]:
            raise ValueError("bad PNG CRC")
        data = raw[i + 8:end]
        if tag in (b"tEXt", b"zTXt", b"iTXt"):
            key, value = data.split(b"\0", 1)
            yield key.decode("latin-1")
            if tag == b"iTXt":
                compressed = value[0]
                language, title, value = value[2:].split(b"\0", 2)
                yield title.decode("utf-8")
                if compressed:
                    value = zlib.decompress(value)
                yield value.decode("utf-8")
            else:
                if tag == b"zTXt":
                    value = zlib.decompress(value[1:])
                yield value.decode("latin-1")
        i = end + 4
        if tag == b"IEND" and i == len(raw):
            return
    raise ValueError("missing PNG end")


def unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def json_text(obj):
    if isinstance(obj, dict):
        for key, value in obj.items():
            yield key
            yield from json_text(value)
    elif isinstance(obj, list):
        for value in obj:
            yield from json_text(value)
    elif isinstance(obj, str):
        yield obj


def published_files():
    raw = subprocess.check_output(
        ["git", "--no-optional-locks", "ls-files", "-z", "--cached", "--others", "--exclude-standard"], cwd=ROOT
    )
    return {path for path in raw.decode("utf-8").split("\0") if path and (ROOT / path).is_file()}


def check(files):
    problems = []
    docs = {}
    paths = set(files)
    counts = dict.fromkeys(RULES, 0)
    for name in sorted(files):
        path = ROOT / name
        paths.update(p.as_posix() for p in Path(name).parents)
        raw = path.read_bytes()
        if path.suffix.lower() == ".png":
            text = "\n".join(png_text(raw))
        else:
            text = raw.decode("utf-8")
            if path.suffix.lower() == ".json":
                obj = json.loads(text, object_pairs_hook=unique)
                json.dumps(obj, allow_nan=False)
                # The serialized backslash of a newline after a Python label is not a drive.
                decoded = "\n".join(json_text(obj))
                text = re.sub(r"\\[nrtbf]", " ", text) + "\n" + decoded
            elif path.suffix.lower() == ".md":
                docs[name] = parse_markdown(text)
        for label, pattern in RULES.items():
            if pattern.search(name) or pattern.search(text):
                counts[label] += 1
                problems.append(f"{name}: {label}")
    relative, anchors = 0, 0
    for name, doc in docs.items():
        for link in doc.links:
            target = urlsplit(link)
            if target.scheme or target.netloc:
                continue
            relative += 1
            dest = posixpath.normpath(posixpath.join(posixpath.dirname(name), unquote(target.path))) if target.path else name
            if dest not in paths:
                problems.append(f"{name}: broken path {link}")
            if target.fragment:
                anchors += 1
                page = dest if dest in docs else posixpath.join(dest, "README.md")
                if page not in docs or unquote(target.fragment) not in docs[page].anchors:
                    problems.append(f"{name}: broken anchor {link}")
    print(f"{len(files)} publishable files, {len(docs)} Markdown documents, "
          f"{relative} relative links including {anchors} fragments")
    print(", ".join(f"{label}={n}" for label, n in counts.items()))
    for problem in problems:
        print(problem, file=sys.stderr)
    print(f"{'FAIL' if problems else 'PASS'} publication scan, {len(problems)} issues")
    return int(bool(problems))


if __name__ == "__main__":
    sys.exit(check(published_files()))
