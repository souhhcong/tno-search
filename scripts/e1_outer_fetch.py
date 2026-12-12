"""Cache whole public E1 exposures without using candidate information."""
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from field_search import Field

def main():
    f = Field.__new__(Field)
    f.root = Path('data/e1_followup')
    f.raw = f.root/'raw'
    f.raw.mkdir(parents=True, exist_ok=True)
    base = Path('data/v6/e1_epochs')
    jobs = []
    for key, im, mask, _ in json.loads((base/'raw/plan.json').read_text()):
        headers = json.loads((base/f'inventory/{key}_hdr.json').read_text())
        for kind, meta in [('dqm', mask), ('img', im)]:
            need = []
            for i, h in enumerate(headers[1:], 1):
                ext = h['EXTNAME']
                path = f.path(key, ext, kind)
                cached = base/'raw'/path.name
                if cached.exists() and not path.exists():
                    path.symlink_to(cached.resolve())
                if not path.exists():
                    need.append((i, ext))
            size = 20 if kind == 'img' else 60
            for j in range(0, len(need), size):
                jobs.append((key, kind, meta['md5sum'], need[j:j+size]))
    print(len(jobs), 'requests', flush=True)
    with ThreadPoolExecutor(8) as pool:
        for i, _ in enumerate(pool.map(lambda args: f.retrieve(*args), jobs)):
            print(i+1, 'complete', flush=True)

if __name__ == '__main__':
    main()
