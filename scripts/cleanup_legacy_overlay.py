"""Remove redundant original files only if an archived byte-identical copy exists."""
from argparse import ArgumentParser
from pathlib import Path
import hashlib

ROOT = Path(__file__).resolve().parents[1]
OVERLAY = ("agents/guest_aware.py", "agents/strategic_dqn_v090.py",
           "env/guest_aware_env.py", "gameplay/controller.py", "gameplay/integrated.py")

def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="Remove matching copies; default is dry-run.")
    args = parser.parse_args()
    for relative in OVERLAY:
        original = ROOT / relative
        archive = ROOT / "archive" / "legacy_overlay" / relative
        if not original.exists():
            print(f"Already absent: {relative}")
        elif original.is_symlink() or not original.is_file() or not archive.is_file() or archive.is_symlink():
            print(f"Skipped (not a regular archived file): {relative}")
        elif digest(original) != digest(archive):
            print(f"Skipped (locally changed): {relative}")
        elif args.apply:
            original.unlink()
            print(f"Removed redundant copy: {relative}")
            try:
                original.parent.rmdir()
            except OSError:
                pass
        else:
            print(f"Would remove: {relative}")
    if not args.apply:
        print("Dry-run only. Rerun with --apply to remove matching original files.")

if __name__ == "__main__":
    main()
