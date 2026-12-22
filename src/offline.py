"""Process-level barriers for saved-statistic replay and verification."""
import hashlib
import importlib.abc
import json
from pathlib import Path
import sys

BLOCKED = {'torch','sklearn','pytabkit','xrfm','joblib','pickle','requests','urllib','http','ftplib'}

class NoEstimators(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in BLOCKED:
            raise RuntimeError('Estimator, checkpoint or network imports are disabled in replay')
        return None

def install():
    """Block network connections, subprocesses and estimator/checkpoint imports."""
    sys.meta_path.insert(0,NoEstimators())
    def audit(event,args):
        if event.startswith(('socket.','subprocess.','os.system','os.exec','os.spawn')):
            raise RuntimeError('Network and process execution are disabled in replay')
        if event=='open' and isinstance(args[0],(str,bytes)):
            suffix=Path(args[0].decode() if isinstance(args[0],bytes) else args[0]).suffix.lower()
            if suffix in {'.pt','.pth','.pkl','.pickle','.joblib','.ckpt'}:
                raise RuntimeError('Model checkpoint access is disabled in replay')
    sys.addaudithook(audit)

def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def verify_inputs(root):
    root=Path(root)
    expected=json.loads((root/'manifest.json').read_text())
    found={p.name for p in root.iterdir() if p.is_file() and p.name!='manifest.json'}
    if found!=set(expected['files']):raise ValueError('Missing or unexpected immutable replay input')
    for name,entry in expected['files'].items():
        p=root/name
        if p.is_symlink() or p.stat().st_size!=entry['bytes'] or sha256(p)!=entry['sha256']:
            raise ValueError('Changed replay input: '+name)
    return len(expected['files'])
