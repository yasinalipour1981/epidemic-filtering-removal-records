"""numba does not notice when a function in another file has changed.  Compiled files older than kernels.py or fit.py are removed here."""
import glob, os
D = os.path.dirname(os.path.abspath(__file__)); T = max(os.path.getmtime(os.path.join(D, f)) for f in ('kernels.py', 'fit.py'))
for f in glob.glob(os.path.join(D, '__pycache__', '*.nb?')):
    try:
        if not os.path.basename(f).startswith('kernels') and os.path.getmtime(f) < T: os.remove(f)
    except OSError: pass                         # another process was faster
