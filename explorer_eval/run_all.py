"""Run 3_evaluation.ipynb (Parts 0-G) and then extra scripts on Explorer, without Colab.

Every code cell runs in ONE shared namespace, exactly like Run All in Colab. Colab-only lines
(google.colab, drive.mount, !pip, display) are removed or replaced, and D points to --data.

Usage (from the synthlogs folder on Explorer):
    venv/bin/python run_all.py --data "$PWD/data" --nb 3_evaluation.ipynb --extras extras.py
"""
import argparse, json, os, re, sys, time, traceback

ap = argparse.ArgumentParser()
ap.add_argument('--data', required=True, help='folder with the same content as Drive synthlogs/data')
ap.add_argument('--nb', default='3_evaluation.ipynb')
ap.add_argument('--extras', nargs='*', default=[], help='python files run after the notebook, same namespace')
ap.add_argument('--skip-notebook', action='store_true', help='only run --extras (they must not need notebook variables)')
args = ap.parse_args()

DATA = os.path.abspath(args.data)
assert os.path.exists(f'{DATA}/windows_splits.parquet'), f'windows_splits.parquet not found in {DATA}'
os.environ.setdefault('MPLBACKEND', 'Agg')


def clean(src: str) -> str:
    """Remove Colab-only lines and point D at the cluster data folder."""
    out = []
    for line in src.split('\n'):
        s = line.strip()
        if s.startswith(('!', '%')) or 'google.colab' in s or 'drive.mount' in s or 'files.download' in s:
            out.append(re.match(r'\s*', line).group(0) + 'pass  # removed for Explorer: ' + s[:60])
            continue
        if re.match(r'\s*D\s*=\s*[\'"]/content/drive', line):
            line = f"D = {DATA!r}"
        if re.match(r'\s*RAW\s*=\s*[\'"]/content', line):
            line = f"RAW = {os.path.join(DATA, '_raw_tmp')!r}"
        out.append(line)
    return '\n'.join(out)


ns = {'__name__': '__main__', 'display': lambda x: print(x.to_string() if hasattr(x, 'to_string') else x)}
t_all = time.time()

if not args.skip_notebook:
    nb = json.load(open(args.nb))
    cells = [(i, ''.join(c['source'])) for i, c in enumerate(nb['cells']) if c['cell_type'] == 'code']
    for i, src in cells:
        head = src.strip().split('\n')[0][:90]
        print(f'\n########## cell {i}: {head}', flush=True)
        t0 = time.time()
        try:
            exec(compile(clean(src), f'<cell {i}>', 'exec'), ns)
        except Exception:
            traceback.print_exc()
            print(f'!!!!!!!!!! cell {i} FAILED - stopping. Fix the error above and resubmit.', flush=True)
            sys.exit(1)
        print(f'---------- cell {i} done in {(time.time() - t0) / 60:.1f} min', flush=True)

for f in args.extras:
    print(f'\n########## extra script: {f}', flush=True)
    t0 = time.time()
    try:
        exec(compile(open(f).read(), f, 'exec'), ns)
    except Exception:
        traceback.print_exc()
        print(f'!!!!!!!!!! {f} FAILED', flush=True)
        sys.exit(1)
    print(f'---------- {f} done in {(time.time() - t0) / 60:.1f} min', flush=True)

print(f'\nALL DONE in {(time.time() - t_all) / 3600:.2f} h. Results are in {DATA}/eval/', flush=True)
