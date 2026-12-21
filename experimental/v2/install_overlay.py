"""Install the optional v2 experiment in a disposable checkout, without overwriting files."""
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Only report conflicts and new files")
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    dst = Path.cwd().resolve()
    for name in ("world/sail_jepa.py", "scripts/sail_peer_closedloop.py",
                 "scripts/collect_sail_ranking.py", "scripts/sail_peer_extended_replay.py"):
        if not (dst/name).is_file():
            parser.error(f"Missing {name}. Run at the root of a disposable v1 paper checkout.")
    root = here / "overlay"
    entries = [(p, dst / p.relative_to(root)) for p in sorted(root.rglob("*"))
               if p.is_file() and p.suffix in {".md", ".py"}]
    entries.append((here/"tack-design.json", dst/"runs/sail-v2-20261219/tack-pairs/design.json"))
    pending = []
    for src, out in entries:
        if not out.resolve().is_relative_to(dst) or out.is_symlink():
            parser.error(f"Unexpected destination {out}")
        if out.exists():
            if out.read_bytes() != src.read_bytes():
                parser.error(f"Conflicting destination {out}. No files written.")
        else:
            pending.append((src, out))
    if args.check:
        print(f"Preflight passed. {len(pending)} files to add.")
        return
    for src, out in pending:
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("xb") as target:
            target.write(src.read_bytes())
    print(f"Added {len(pending)} files. {len(entries)-len(pending)} already matched.")


if __name__ == "__main__":
    main()
