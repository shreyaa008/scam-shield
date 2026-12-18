"""Stage 3: load the knowledge base and cut it into chunks.

Why chunk? A whole document is too long and too mixed to match one question well.
A chunk of about 100-200 words is focused enough that its embedding means one thing.
Chunk size and overlap are tuned in eval_rag.py: pick them with numbers, not feelings.
"""
from pathlib import Path

from .. import config


def clean_line(line: str) -> str:
    """Turn markdown into plain sentences, so chunks read well and embed well.

    '## Warning signs'  ->  'Warning signs:'
    '- A threat.'       ->  'A threat.'   (bullets get a full stop if they have none)
    """
    stripped = line.strip()
    if stripped.startswith("## "):
        return stripped[3:].strip() + ":"
    if stripped.startswith("- "):
        item = stripped[2:].strip()
        return item if item.endswith((".", "!", "?")) else item + "."
    return stripped


def parse_document(path: Path) -> dict:
    """Read one markdown file: first '# ' line is the title, 'Source:' line is the source."""
    title, source, got_title = path.stem, "", False
    body_lines = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not got_title and line.startswith("# "):
            title, got_title = line[2:].strip(), True
        elif line.lower().startswith("source:"):
            source = line.split(":", 1)[1].strip()
        else:
            body_lines.append(clean_line(line))
    return {
        "doc_id": path.stem,
        "title": title,
        "source": source,
        "text": "\n".join(body_lines).strip(),
    }


def parse_sections(text: str) -> dict[str, list[str]]:
    """Split a cleaned document into {heading: [sentences]}, using the 'Heading:' lines that
    clean_line() made from '## Heading'. Text before the first heading is ignored."""
    sections: dict[str, list[str]] = {}
    current = None
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.endswith(":") and line.count(":") == 1 and len(line) < 45:
            current = line[:-1]
            sections[current] = []
        elif current is not None:
            sections[current].append(line)
    return sections


def load_documents(kb_dir: Path = config.KB_DIR) -> list[dict]:
    paths = sorted(Path(kb_dir).glob("*.md"))
    if not paths:
        raise FileNotFoundError(f"No .md files found in {kb_dir}")
    return [parse_document(p) for p in paths]


def chunk_words(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split text into pieces of chunk_size words; neighbours share `overlap` words.

    Overlap stops a sentence that sits on a boundary from being cut in half and lost.
    """
    words = text.split()
    if not words:
        return []
    step = max(chunk_size - overlap, 1)
    chunks = []
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start : start + chunk_size]))
        if start + chunk_size >= len(words):
            break
    return chunks


def make_chunks(documents: list[dict], chunk_size: int, overlap: int) -> list[dict]:
    """Turn documents into chunk records. The title is added to the text of every chunk,
    so a chunk from the middle of a document still carries its topic."""
    records = []
    for doc in documents:
        for position, piece in enumerate(chunk_words(doc["text"], chunk_size, overlap)):
            records.append(
                {
                    "chunk_id": f"{doc['doc_id']}#{position}",
                    "doc_id": doc["doc_id"],
                    "title": doc["title"],
                    "source": doc["source"],
                    "position": position,
                    "body": piece,  # the chunk without the title, used when showing it to people
                    "text": f"{doc['title']}. {piece}",
                }
            )
    return records
