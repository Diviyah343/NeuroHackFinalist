import numpy as np
import scipy.io as sio
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
sns.set_theme(style='whitegrid')

MAT_PATH = Path('DREAMER.mat')
OUT = Path('.')
if not MAT_PATH.exists():
    raise SystemExit('DREAMER.mat not found')

m = sio.loadmat(str(MAT_PATH), squeeze_me=True)
D = m['DREAMER']
if isinstance(D, np.ndarray) and D.size == 1:
    el = D.item()
else:
    el = D
names = getattr(D, 'dtype', None).names
if names is None or 'Data' not in names:
    raise SystemExit('Cannot find Data field in DREAMER')

data = el[names.index('Data')]
rows = []
for subj_idx, subj in enumerate(np.array(data)):
    # robustly extract score arrays
    def get_field(src, name):
        try:
            if getattr(src, 'dtype', None) and getattr(src, 'dtype', None).names:
                return np.array(src[name]).ravel()
            elif isinstance(src, tuple) and getattr(data, 'dtype', None) and getattr(data.dtype, 'names', None):
                pnames = data.dtype.names
                i = pnames.index(name)
                return np.array(src[i]).ravel()
            else:
                return None
        except Exception:
            return None

    sv = get_field(subj, 'ScoreValence')
    sa = get_field(subj, 'ScoreArousal')
    sd = get_field(subj, 'ScoreDominance')
    if sv is None or sa is None:
        continue
    # helper: ensure a 1D numeric array (unwrap object scalars/arrays)
    def ensure_1d_numeric_array(x):
        a = np.array(x)
        if a.dtype == object and a.size == 1:
            inner = a.item()
            ia = np.array(inner)
            if ia.size > 1:
                return ia.ravel().astype(float)
        if a.dtype == object and a.size > 1 and isinstance(a.ravel()[0], (np.ndarray, list)):
            first = np.array(a.ravel()[0])
            return first.ravel().astype(float)
        try:
            return np.array(a, dtype=float).ravel()
        except Exception:
            # best-effort coercion
            flat = []
            for el in a.ravel():
                try:
                    flat.append(float(np.array(el).ravel()[0]))
                except Exception:
                    flat.append(np.nan)
            return np.array(flat)

    sv = ensure_1d_numeric_array(sv)
    sa = ensure_1d_numeric_array(sa)
    sd = ensure_1d_numeric_array(sd)
    if not (len(sv) == len(sa) == len(sd)):
        continue
    for i in range(len(sv)):
        rows.append({'subject': subj_idx, 'stimulus': i, 'valence': sv[i], 'arousal': sa[i], 'dominance': sd[i]})

import pandas as pd
if len(rows) == 0:
    raise SystemExit('No V/A/D data found')

df = pd.DataFrame(rows)
stim_mean = df.groupby('stimulus')[['arousal']].agg(['mean','std'])
stim_mean.columns = ['arousal_mean','arousal_std']
stim_mean = stim_mean.reset_index()

# pick top N
TOP_N = 5
top = stim_mean.sort_values('arousal_mean', ascending=False).head(TOP_N)

plt.figure(figsize=(8,4))
# horizontal bars with error bars
ys = np.arange(len(top))
plt.barh(ys, top['arousal_mean'], xerr=top['arousal_std'], color=sns.color_palette('Reds', n_colors=len(top)))
plt.yticks(ys, top['stimulus'].astype(int))
plt.xlabel('Mean Arousal')
plt.ylabel('Stimulus index')
plt.title(f'Top {TOP_N} stimuli by mean arousal')
for i, (_, r) in enumerate(top.iterrows()):
    plt.text(r['arousal_mean'] + 0.02, i, f"{r['arousal_mean']:.2f} ± {r['arousal_std']:.2f}", va='center')
plt.tight_layout()
out = OUT / 'top_arousal_stimuli.png'
plt.savefig(out, dpi=150)
plt.close()
print('Saved', out)
