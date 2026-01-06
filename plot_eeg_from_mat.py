import scipy.io as sio
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt



m = sio.loadmat('DREAMER.mat', squeeze_me=True)
if 'DREAMER' not in m:
    print('DREAMER key not found in .mat')
    raise SystemExit(1)
D = m['DREAMER']
if isinstance(D, np.ndarray) and D.size == 1:
    el = D.item()
else:
    el = D




names = getattr(D, 'dtype', None).names
if names is None:
    print('No dtype names on DREAMER container; aborting')
    raise SystemExit(2)

# Find Data field
if 'Data' not in names:
    print('No Data field present; names:', names)
    raise SystemExit(3)

data = el[names.index('Data')]
print('Data field type', type(data), 'shape', np.array(data).shape)

found = None
# Iterate subjects/trials to find first 2D numeric array
for subj_idx, subj in enumerate(np.array(data)):
    try:
        subj_arr = subj
        # If subj is structured (numpy.void) with fields e.g. baseline/stimuli
        if getattr(subj_arr, 'dtype', None) and subj_arr.dtype.names:
            for fld in subj_arr.dtype.names:
                val = subj_arr[fld]
                if isinstance(val, np.ndarray) and val.dtype == object:
                    for trial in val.ravel():
                        arr = np.array(trial)
                        if arr.ndim == 2 and arr.shape[0] > 10 and 2 <= arr.shape[1] <= 128:
                            found = (arr, subj_idx, fld)
                            break
                    if found: break
        # If subj is an object array of trials
        if found is None and isinstance(subj_arr, np.ndarray) and subj_arr.dtype == object:
            for trial in subj_arr.ravel():
                arr = np.array(trial)
                if arr.ndim == 2 and arr.shape[0] > 10 and 2 <= arr.shape[1] <= 128:
                    found = (arr, subj_idx, 'data_array')
                    break
    except Exception as e:
        continue
    if found:
        break

if not found:
    print('No suitable 2D EEG-like array found in Data field')
    raise SystemExit(4)

arr, subj_idx, source = found
print(f'Found array for subject {subj_idx} from {source} with shape {arr.shape}')
# Plot first 4 channels (offset for clarity)
plt.figure(figsize=(10,4))
t = np.arange(arr.shape[0])
for ch in range(min(4, arr.shape[1])):
    offset = ch * (np.nanmax(arr) - np.nanmin(arr)) * 0.12
    plt.plot(t, arr[:, ch] + offset, label=f'Ch {ch}')
plt.legend()
plt.title(f'Subject {subj_idx} EEG sample - {source}')
plt.xlabel('Sample')
plt.ylabel('Amplitude (offset)')
plt.tight_layout()
plt.savefig('eeg_plot.png')
print('Saved eeg_plot.png')
