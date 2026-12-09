"""Run the 9 notebooks in order (outputs are saved inside each notebook).

Usage:  python run_all.py
"""
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient

folder = Path(__file__).resolve().parent / 'notebooks'
for path in sorted(folder.glob('0*.ipynb')):
    print('Running', path.name, '...', flush=True)
    nb = nbformat.read(path, as_version=4)
    try:
        NotebookClient(nb, timeout=3600, kernel_name='python3',
                       resources={'metadata': {'path': str(folder)}}).execute()
    except Exception:
        nbformat.write(nb, path)
        print(f'FAILED in {path.name}. Open it to see the error.', file=sys.stderr)
        raise
    nbformat.write(nb, path)
print('\nAll done. Now run:  streamlit run app.py')
