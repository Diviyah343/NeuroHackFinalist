import scipy.io as sio
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

m = sio.loadmat('DREAMER.mat', squeeze_me=True)
D = m.get('DREAMER', None)
if D is None:
    print('DREAMER not found')
    raise SystemExit(1)

found = None
path = []

def recurse(obj, p):
    # Allow deeper recursion depth for nested structures
    if len(p) > 25:
        return None
    # Numeric ndarray 2D
    try:
        arr = np.array(obj)
    except Exception:
        arr = None
    if isinstance(arr, np.ndarray):
        # debug: report ndarrays we encounter
        try:
            print('Visiting path', ''.join(p), '-> ndarray shape', arr.shape, 'dtype', arr.dtype)
        except Exception:
            pass
    if isinstance(arr, np.ndarray) and np.issubdtype(arr.dtype, np.number) and arr.ndim == 2 and arr.shape[0] > 10 and 2 <= arr.shape[1] <= 128:
        return arr, p
    # handle numpy object arrays
    if isinstance(obj, np.ndarray) and obj.dtype == object:
        for i, el in enumerate(obj.ravel()):
            res = recurse(el, p + [f'[{i}]'])
            if res:
                return res
    # single-element ndarray wrapper
    if isinstance(obj, np.ndarray) and obj.size == 1 and not np.issubdtype(obj.dtype, np.number):
        try:
            el = obj.item()
            return recurse(el, p + ['(item)'])
        except Exception:
            pass
    # structured numpy.void or recarray
    if getattr(obj, 'dtype', None) and getattr(obj, 'dtype', None).names:
        for name in obj.dtype.names:
            try:
                val = obj[name]
                res = recurse(val, p + [f'.{name}'])
                if res:
                    return res
            except Exception:
                continue
    # lists/tuples
    if isinstance(obj, (list, tuple)):
        for i, el in enumerate(obj):
            res = recurse(el, p + [f'[{i}]'])
            if res:
                return res
    return None

res = recurse(D, ['DREAMER'])
if not res:
    print('No 2D numeric array found in any nested object (depth-limited).')
    raise SystemExit(2)
arr, p = res
print('Found array at path', ''.join(p), 'shape', arr.shape)
# Plot
plt.figure(figsize=(10,4))
t = np.arange(arr.shape[0])
for ch in range(min(6, arr.shape[1])):
    offset = ch * (np.nanmax(arr) - np.nanmin(arr)) * 0.12
    plt.plot(t, arr[:, ch] + offset, label=f'Ch {ch}')
plt.legend(); plt.title(f'Auto-detected EEG at {"".join(p)}'); plt.xlabel('Sample'); plt.ylabel('Amplitude (offset)'); plt.tight_layout(); plt.savefig('eeg_plot.png')
print('Saved eeg_plot.png')
