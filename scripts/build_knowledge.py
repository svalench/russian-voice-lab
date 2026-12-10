"""Build/update the offline ALUTECH vector database and inspect actual retrieval."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from voice_lab.knowledge import KnowledgeIndex, build_index

parser = argparse.ArgumentParser()
parser.add_argument("--query", action="append", default=[])
parser.add_argument("--rebuild", action="store_true")
args = parser.parse_args()
if args.rebuild or not args.query:
    print(json.dumps(build_index(), ensure_ascii=False), flush=True)
if args.query:
    index = KnowledgeIndex()
    for query in args.query:
        print(json.dumps({"query": query, **index.search(query)}, ensure_ascii=False), flush=True)
