"""
Fix leading-space issues caused by patch tool artifact.
Run this if you see 'IndentationError: unexpected indent' on the first line.

Usage:
    python scripts/fix_indent.py

Or as a one-liner on AutoDL (no upload needed):
    python -c "import os;root='/root/autodl-tmp/fabric-defect-detection';[exec('for d,_,fs in os.walk(root):\\n for f in fs:\\n  if f.endswith((\".py\",\".yaml\",\".md\",\".txt\")):\\n   fp=os.path.join(d,f)\\n   with open(fp) as h:ls=h.readlines()\\n   if ls and ls[0].startswith(\" \"):\\n    with open(fp,\"w\") as h:h.writelines(l[1:] if l.startswith(\" \") else l for l in ls)\\n    print(f\"Fixed: {fp}\")') for _ in [0]];print('Done')"
"""

import os
import sys
from pathlib import Path


def fix_file(filepath):
    """Strip one leading space from every line if the file starts with a space."""
    with open(filepath, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    if not lines or not lines[0].startswith(' '):
        return False  # No leading-space artifact

    fixed = []
    for line in lines:
        fixed.append(line[1:] if line.startswith(' ') else line)

    with open(filepath, 'w', encoding='utf-8') as f:
        f.writelines(fixed)
    return True


def main():
    root = Path(__file__).resolve().parent.parent

    extensions = ('.py', '.yaml', '.yml', '.md', '.txt')
    count = 0

    for filepath in root.rglob('*'):
        if filepath.suffix in extensions and filepath.is_file():
            # Skip hidden / venv / __pycache__ and .git
            parts = filepath.relative_to(root).parts
            if any(p.startswith(('.', '_')) for p in parts):
                continue
            if fix_file(filepath):
                rel = filepath.relative_to(root)
                print(f'  Fixed: {rel}')
                count += 1

    print(f'\nFixed {count} file(s).')
    if count == 0:
        print('No files needed fixing.')


if __name__ == '__main__':
    main()
