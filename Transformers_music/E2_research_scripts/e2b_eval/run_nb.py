import sys, time, nbformat
from nbclient import NotebookClient
src, dst, cwd = sys.argv[1:4]
nb = nbformat.read(src, as_version=4)
t = time.time()
client = NotebookClient(nb, timeout=3600, kernel_name='e2b', resources={'metadata': {'path': cwd}})
try:
    client.execute()
    print('OK', round(time.time() - t), 's')
finally:
    nbformat.write(nb, dst)
    for i, c in enumerate(nb.cells):
        for o in c.get('outputs', []):
            if o.get('output_type') == 'error':
                print('ERROR in cell', i, o['ename'], o['evalue']); print('\n'.join(o['traceback'])[-3000:])
