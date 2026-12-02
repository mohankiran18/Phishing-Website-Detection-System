"""Validate and execute safe, non-training research notebooks."""
import ast, json, sys
from pathlib import Path
import nbformat
from nbclient import NotebookClient
ROOT=Path(__file__).resolve().parents[1]
folders=ROOT/'research_notebooks'
paths=sorted(folders.rglob('*.ipynb'))
assert len(paths)==8, f'expected 8 notebooks, found {len(paths)}'
for path in paths:
    raw=json.loads(path.read_text(encoding='utf-8'))
    nb=nbformat.reads(json.dumps(raw),as_version=4)
    nbformat.validate(nb)
    if '00_reference_implementation' in str(path):
        assert all(not c.get('outputs') for c in nb.cells if c.cell_type=='code')
        continue
    for cell in nb.cells:
        if cell.cell_type=='code': compile(cell.source,f'{path.name}:cell','exec')
print('JSON, nbformat, and new notebook Python syntax checks passed for',len(paths),'notebooks')
if '--execute' in sys.argv:
    for path in paths:
        if '00_reference_implementation' in str(path): continue
        nb=nbformat.read(path,as_version=4)
        NotebookClient(nb,timeout=240,kernel_name='python3',resources={'metadata':{'path':str(path.parent)}}).execute()
        nbformat.write(nb,path)
        print('Executed:',path.relative_to(ROOT))
