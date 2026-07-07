import argparse
import io
import json
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import faiss
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.indexing.index_metadata import build_index_sidecar_metadata, get_index_metadata_path


def load_embedding_export(input_zip: Path) -> tuple[np.ndarray, list[dict], dict]:
    with zipfile.ZipFile(input_zip, "r") as zf:
        manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
        records = [
            json.loads(line)
            for line in zf.read("records.jsonl").decode("utf-8").splitlines()
            if line.strip()
        ]
        embeddings = np.load(io.BytesIO(zf.read("embeddings.npy"))).astype("float32")

    if embeddings.ndim != 2:
        raise ValueError(f"Expected a 2D embeddings array, got shape {embeddings.shape}")
    if len(records) != embeddings.shape[0]:
        raise ValueError(
            f"Record count and embedding count differ: {len(records)} vs {embeddings.shape[0]}"
        )
    return embeddings, records, manifest


def load_chunk_counts(chunked_reports_dir: Path) -> dict[str, int]:
    counts = {}
    for report_path in sorted(chunked_reports_dir.glob("*.json")):
        report = json.loads(report_path.read_text(encoding="utf-8"))
        counts[report["metainfo"]["sha1_name"]] = len(report["content"]["chunks"])
    return counts


def write_faiss_indexes(
    embeddings: np.ndarray,
    records: list[dict],
    manifest: dict,
    chunked_reports_dir: Path,
    output_dir: Path,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    chunk_counts = load_chunk_counts(chunked_reports_dir)
    rows_by_doc: dict[str, list[tuple[int, int]]] = defaultdict(list)

    for row_idx, record in enumerate(records):
        rows_by_doc[record["doc_id"]].append((int(record["chunk_idx"]), row_idx))

    summary = {
        "output_dir": str(output_dir),
        "reports": 0,
        "vectors": 0,
        "dimension": int(embeddings.shape[1]),
    }

    for doc_id, chunk_rows in sorted(rows_by_doc.items()):
        chunk_rows.sort(key=lambda item: item[0])
        expected_count = chunk_counts.get(doc_id)
        if expected_count is None:
            raise ValueError(f"Embedding export contains {doc_id}, but no matching chunked report exists")
        if len(chunk_rows) != expected_count:
            raise ValueError(
                f"{doc_id} has {len(chunk_rows)} embeddings, expected {expected_count} chunks"
            )
        if [chunk_idx for chunk_idx, _ in chunk_rows] != list(range(expected_count)):
            raise ValueError(f"{doc_id} chunk indices are incomplete or out of order")

        row_indices = [row_idx for _, row_idx in chunk_rows]
        report_embeddings = np.ascontiguousarray(embeddings[row_indices], dtype="float32")
        if not manifest.get("normalize_embeddings", False):
            faiss.normalize_L2(report_embeddings)

        index = faiss.IndexFlatIP(report_embeddings.shape[1])
        index.add(report_embeddings)

        index_path = output_dir / f"{doc_id}.faiss"
        faiss.write_index(index, str(index_path))

        metadata = build_index_sidecar_metadata(
            source_report_sha1=doc_id,
            chunk_count=expected_count,
        )
        metadata.update(
            {
                "embedding_provider": "colab",
                "embedding_model": manifest.get("embedding_model"),
                "embedding_dimension": int(report_embeddings.shape[1]),
                "normalize_embeddings": True,
                "faiss_metric": "inner_product",
                "faiss_index_type": "IndexFlatIP",
            }
        )
        get_index_metadata_path(index_path).write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        summary["reports"] += 1
        summary["vectors"] += int(index.ntotal)

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert Colab embedding export into per-report FAISS indexes.")
    parser.add_argument("--input-zip", type=Path, required=True)
    parser.add_argument(
        "--chunked-reports-dir",
        type=Path,
        default=Path("data/test_set/databases/chunked_reports"),
    )
    
    args = parser.parse_args()

    embeddings, records, manifest = load_embedding_export(args.input_zip)
    summary = write_faiss_indexes(
        embeddings=embeddings,
        records=records,
        manifest=manifest,
        chunked_reports_dir=args.chunked_reports_dir,
        output_dir=args.output_dir,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
