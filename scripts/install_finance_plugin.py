"""Install only the bundled read-only plugin into the existing Mac OpenRCT2 folder."""
import argparse
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = Path.home() / 'Library/Application Support/OpenRCT2/plugin'

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plugin-dir', type=Path, default=DEFAULT)
    p.add_argument('--overwrite', action='store_true')
    p.add_argument('--integrated', action='store_true')
    args = p.parse_args()
    src = ROOT / ('plugins/rl_integrated_telemetry.js' if args.integrated else 'plugins/rl_economic_telemetry.js')
    dst = args.plugin_dir.expanduser() / "rl_economic_telemetry.js"
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and not args.overwrite:
        if dst.read_bytes() == src.read_bytes():
            print('Already installed:', dst)
            return
        p.error(f'{dst} exists with different content. Use --overwrite after backing it up.')
    if dst.exists() and dst.read_bytes() != src.read_bytes():
        backup = dst.with_suffix(".js.bak")
        if not backup.exists(): shutil.copy2(dst, backup)
    shutil.copy2(src, dst)
    print('Installed:', dst)
    print('Close all OpenRCT2 instances before starting an economic benchmark.')

if __name__ == '__main__': main()
