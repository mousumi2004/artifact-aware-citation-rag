from __future__ import annotations

import argparse
import json
from pathlib import Path

from artifact_rag.evaluate import run_evaluation
from artifact_rag.storage import DEFAULT_DB_PATH


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="eval/questions.sample.json")
    parser.add_argument("--db", default=str(DEFAULT_DB_PATH))
    parser.add_argument("--out", default="eval/results.json")
    args = parser.parse_args()

    result = run_evaluation(Path(args.dataset), Path(args.db))
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=2))


if __name__ == "__main__":
    main()
