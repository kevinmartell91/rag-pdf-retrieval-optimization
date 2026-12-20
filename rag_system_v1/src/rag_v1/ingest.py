"""Ingest a folder of markdown articles into a validated, heading-aware corpus.

Each article must look like:

    ---
    title: Working offline
    access: public          # or: staff
    ---
    # Working offline
    Intro text...
    ## Section heading
    Section text...

The sources are already markdown, so there is no parsing step. Ingestion
validates the files, keeps the heading structure (every section knows its
article title and heading), and carries the access label onto every section
so restricted content can be filtered out before retrieval.
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml

ACCESS_LEVELS = ("public", "staff")
# Which access labels each reader role may see.
ROLE_CAN_SEE = {
    "public": {"public"},
    "staff": {"public", "staff"},
}

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RAW_DIR = PACKAGE_ROOT / "data" / "raw"
DEFAULT_OUT = PACKAGE_ROOT / "data" / "processed" / "documents.jsonl"

_FRONTMATTER = re.compile(r"\A---\n(.*?)\n---\n(.*)\Z", re.S)
_H1 = re.compile(r"^# (.+?)\s*$", re.M)
_H2 = re.compile(r"^## (.+?)\s*$", re.M)


class IngestError(ValueError):
    """Raised when one or more source files fail validation."""


@dataclass
class Section:
    section_id: str  # "<doc_id>#<slug>", stable across runs
    doc_id: str
    title: str  # article title
    heading: str | None  # "## " heading, None for the intro before the first one
    heading_path: list[str]  # [title] or [title, heading]
    access: str
    text: str  # section body, without its heading line


@dataclass
class Document:
    doc_id: str  # "<collection>/<file stem>"
    title: str
    access: str
    source: str  # path relative to the raw data folder
    text: str  # full markdown body, starting with the "# " heading
    sections: list[Section] = field(default_factory=list)


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "section"


def parse_document(path: Path, raw_dir: Path) -> Document:
    """Parse and validate one markdown file. Raises IngestError on any problem."""
    rel = path.relative_to(raw_dir).as_posix()
    raw = path.read_text(encoding="utf-8").replace("\r\n", "\n")

    match = _FRONTMATTER.match(raw)
    if not match:
        raise IngestError(f"{rel}: missing '---' front matter")
    meta = yaml.safe_load(match.group(1)) or {}
    body = match.group(2).strip() + "\n"

    title = str(meta.get("title", "")).strip()
    access = str(meta.get("access", "")).strip()
    problems = []
    if not title:
        problems.append("front matter has no title")
    if access not in ACCESS_LEVELS:
        problems.append(f"access must be one of {ACCESS_LEVELS}, got {access!r}")
    h1s = _H1.findall(body)
    if not body.startswith("# "):
        problems.append("body must start with a '# ' heading")
    if len(h1s) != 1:
        problems.append(f"expected exactly one '# ' heading, found {len(h1s)}")
    elif h1s[0] != title:
        problems.append(f"'# {h1s[0]}' does not match title {title!r}")
    if problems:
        raise IngestError(f"{rel}: " + "; ".join(problems))

    doc_id = rel.removesuffix(".md")
    doc = Document(doc_id=doc_id, title=title, access=access, source=rel, text=body)
    doc.sections = split_sections(doc)
    if not doc.sections:
        raise IngestError(f"{rel}: no text under the headings")
    return doc


def split_sections(doc: Document) -> list[Section]:
    """Split an article on its '## ' headings. Intro text becomes its own section."""
    after_h1 = doc.text.split("\n", 1)[1] if "\n" in doc.text else ""
    parts = _H2.split(after_h1)
    # parts = [intro, heading1, text1, heading2, text2, ...]
    chunks: list[tuple[str | None, str]] = [(None, parts[0])]
    chunks += list(zip(parts[1::2], parts[2::2]))

    sections: list[Section] = []
    seen: dict[str, int] = {}
    for heading, text in chunks:
        text = text.strip()
        if not text:
            continue
        slug = slugify(heading) if heading else "intro"
        seen[slug] = seen.get(slug, 0) + 1
        if seen[slug] > 1:
            slug = f"{slug}-{seen[slug]}"
        sections.append(
            Section(
                section_id=f"{doc.doc_id}#{slug}",
                doc_id=doc.doc_id,
                title=doc.title,
                heading=heading,
                heading_path=[doc.title] + ([heading] if heading else []),
                access=doc.access,
                text=text,
            )
        )
    return sections


def load_corpus(raw_dir: Path = DEFAULT_RAW_DIR) -> list[Document]:
    """Load every *.md file under raw_dir. Reports all invalid files at once."""
    raw_dir = Path(raw_dir)
    paths = sorted(raw_dir.rglob("*.md"))
    if not paths:
        raise IngestError(f"no markdown files found under {raw_dir}")
    docs, errors = [], []
    for path in paths:
        try:
            docs.append(parse_document(path, raw_dir))
        except IngestError as exc:
            errors.append(str(exc))
    if errors:
        raise IngestError(f"{len(errors)} invalid file(s):\n" + "\n".join(errors))
    return docs


def visible_to(docs: list[Document], role: str) -> list[Document]:
    """Documents a reader with this role may see. Unknown roles see nothing."""
    allowed = ROLE_CAN_SEE.get(role, set())
    return [d for d in docs if d.access in allowed]


def write_jsonl(docs: list[Document], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for doc in docs:
            f.write(json.dumps(asdict(doc), ensure_ascii=False) + "\n")


def read_jsonl(path: Path = DEFAULT_OUT) -> list[Document]:
    docs = []
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            data = json.loads(line)
            data["sections"] = [Section(**s) for s in data["sections"]]
            docs.append(Document(**data))
    return docs


def summarize(docs: list[Document]) -> str:
    sections = [s for d in docs for s in d.sections]
    words = sum(len(d.text.split()) for d in docs)
    by_access = {a: sum(d.access == a for d in docs) for a in ACCESS_LEVELS}
    return (
        f"{len(docs)} documents ({', '.join(f'{n} {a}' for a, n in by_access.items())}), "
        f"{len(sections)} sections, {words} words"
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)

    docs = load_corpus(args.raw_dir)
    write_jsonl(docs, args.out)
    print(f"Ingested {summarize(docs)} -> {args.out}")


if __name__ == "__main__":
    main()
