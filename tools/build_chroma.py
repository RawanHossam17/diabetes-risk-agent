"""
build_chroma.py - reads the PDFs in data/docs/, cleans them, chunks them,
embeds them and saves the ChromaDB collection to artifacts/chroma_db/.

Run from the project root:
    python tools/build_chroma.py --dry-run                  # extract + chunk only (no DB)
    python tools/build_chroma.py --dry-run --grep "126 mg/dL"   # inspect matching chunks
    python tools/build_chroma.py                            # build / rebuild the database
    python tools/build_chroma.py --verify                   # rebuild + 3 sanity queries
"""
import argparse
import re
import sys
from collections import Counter
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter
from vector_tool import COLLECTION, DB_DIR, get_client, get_embedder  # shared settings + helpers

try:
    import pymupdf  # PyMuPDF >= 1.24.3
except ImportError:
    import fitz as pymupdf

DOCS_DIR = Path(__file__).resolve().parent.parent / "data" / "docs"
SKIP = ("walkthrough", "guideline")  # project-instruction PDFs, not health content

# filename keyword -> topic (first match wins; anything else is "overview")
TOPICS = {
    "tests___diagnosis": "screening",
    "symptoms_of": "symptoms",
    "risk-test": "risk_factors",
    "type_2": "risk_factors",
    "on-your-way": "prevention",
    "fact_sheet": "complications",
}

# browser print headers/footers, page counters and website menu text
NOISE = re.compile(
    r"^(\d{1,2}/\d{1,2}/\d{2,4},.*|https?://\S+.*|\d+\s*/\s*\d+|\d{1,2}"
    r"|MENU|Regions|English|Regions English|Donate|KEEP READING|Continued on next page)$",
    re.I,
)
JUNK = re.compile(r"[\ue000-\uf8ff\x00-\x08\x0b\x0c\x0e-\x1f]|\?utm_source=\S+")


def clean(raw: str) -> str:
    """Drop noise lines and re-join hard-wrapped lines of one text block."""
    lines = (" ".join(l.split()) for l in JUNK.sub("", raw).splitlines())
    return " ".join(l for l in lines if l and not NOISE.match(l))


def table_rows(page):
    """Rebuild PDF tables as 'Header: value; Header: value' rows so thresholds keep
    their meaning. Returns (texts, bboxes); on any problem returns ([], [])."""
    texts, boxes = [], []
    try:
        for t in page.find_tables().tables:
            rows = [[" ".join((c or "").split()) for c in r] for r in t.extract()]
            if len(rows) < 2:
                continue
            lines = ["; ".join(f"{h}: {c}" if h else c for h, c in zip(rows[0], r) if c) for r in rows[1:]]
            texts.append("Table. " + " | ".join(l for l in lines if l))
            boxes.append(t.bbox)
    except Exception:
        return [], []
    return texts, boxes


def inside(b, boxes) -> bool:
    """True if text block b lies mostly inside one of the table boxes."""
    area = max((b[2] - b[0]) * (b[3] - b[1]), 1e-6)
    return any(
        max(0, min(b[2], x1) - max(b[0], x0)) * max(0, min(b[3], y1) - max(b[1], y0)) / area > 0.5
        for x0, y0, x1, y1 in boxes
    )


def build_chunks():
    pdfs = [p for p in sorted(DOCS_DIR.glob("*.pdf")) if not any(k in p.name.lower() for k in SKIP)]
    if not pdfs:
        sys.exit(f"No health PDFs found in {DOCS_DIR}")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=450, chunk_overlap=60, keep_separator="end",
        separators=["\n\n", "\n", " | ", ". ", "; ", " ", ""],
    )
    texts, metas, ids, seen = [], [], [], set()
    for pdf in pdfs:
        topic = next((t for k, t in TOPICS.items() if k in pdf.stem.lower()), "overview")
        safe = re.sub(r"\W+", "_", pdf.stem)[:40]
        with pymupdf.open(str(pdf)) as doc:
            for n, page in enumerate(doc, start=1):  # chunk per page -> every chunk has a page number
                tables, boxes = table_rows(page)
                blocks = page.get_text("blocks", sort=True)
                parts = [clean(b[4]) for b in blocks if b[6] == 0 and not inside(b, boxes)] + tables
                for i, chunk in enumerate(splitter.split_text("\n\n".join(p for p in parts if p))):
                    key = re.sub(r"\W+", "", chunk.lower())
                    too_numeric = sum(c.isalpha() for c in chunk) / max(len(chunk), 1) < 0.5
                    if len(chunk) < 60 or too_numeric or key in seen:  # tiny, number tables, duplicates
                        continue
                    seen.add(key)
                    cid = f"{safe}__p{n:02d}__{i:03d}"
                    texts.append(chunk)
                    ids.append(cid)
                    metas.append({"source_file": pdf.name, "topic": topic, "page": n, "chunk_id": cid})
    return texts, metas, ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="extract + chunk only, no DB")
    ap.add_argument("--grep", help="with --dry-run: only show chunks containing this text")
    ap.add_argument("--preview", type=int, default=5, help="chunks to print with --dry-run")
    ap.add_argument("--verify", action="store_true", help="run sanity queries after build")
    args = ap.parse_args()

    texts, metas, ids = build_chunks()
    for name, n in Counter(m["source_file"] for m in metas).items():
        print(f"{n:4d} chunks  {name}")
    sizes = [len(t) for t in texts]
    print(f"[build_chroma] {len(texts)} chunks | length min={min(sizes)} avg={sum(sizes)//len(sizes)} max={max(sizes)}")

    if args.dry_run:
        hits = [(t, m) for t, m in zip(texts, metas) if not args.grep or args.grep.lower() in t.lower()]
        print(f"[build_chroma] matching chunks: {len(hits)}")
        for t, m in hits[: args.preview]:
            print(f"\n--- {m['source_file']} p{m['page']} [{m['topic']}] ({len(t)} chars)\n{t}")
        return

    DB_DIR.mkdir(parents=True, exist_ok=True)
    client = get_client()
    try:  # idempotent rebuild
        client.delete_collection(COLLECTION)
    except Exception:
        pass
    col = client.create_collection(COLLECTION, embedding_function=get_embedder(), metadata={"hnsw:space": "cosine"})
    col.add(documents=texts, metadatas=metas, ids=ids)
    print(f"[build_chroma] stored {col.count()} vectors in {DB_DIR}")

    if args.verify:
        from vector_tool import search_diabetes_docs

        for q in ["What HbA1c level means prediabetes?",
                  "How much exercise per week prevents type 2 diabetes?",
                  "What are the symptoms of type 1 diabetes in children?"]:
            print(f"\nQ: {q}\n{search_diabetes_docs(q, top_k=2)}")


if __name__ == "__main__":
    main()
