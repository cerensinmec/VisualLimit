"""Run extracted research stages in original notebook order, sharing state."""
import argparse
import json
import os
from pathlib import Path
from IPython.display import display

ROOT = Path(__file__).resolve().parent

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--through', type=int, default=71)
    parser.add_argument('--project-dir', type=Path, default=Path('/content/drive/MyDrive/VisualLimit'))
    parser.add_argument('--list', action='store_true')
    args = parser.parse_args()
    stages = json.loads((ROOT / 'stage_manifest.json').read_text(encoding='utf8'))
    if args.list:
        for stage in stages:
            print(stage['section'], stage['path'])
        return
    os.environ['VISUALLIMIT_PROJECT_DIR'] = str(args.project_dir.resolve())
    namespace = {'__name__': '__main__', 'display': display}
    for stage in stages:
        if stage['section'] > args.through:
            break
        path = ROOT / stage['path']
        print(f"Running {path.relative_to(ROOT)}", flush=True)
        namespace['__file__'] = str(path)
        exec(compile(path.read_text(encoding='utf8'), str(path), 'exec'), namespace)

if __name__ == '__main__':
    main()
