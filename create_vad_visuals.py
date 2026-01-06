"""Create enhanced V/A/D grouped bar visuals and a short markdown report.
Outputs:
 - vad_grouped_stimuli_annotated.png
 - vad_grouped_participants_annotated.png
 - vad_visualization_report.md
"""
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.io as sio
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pearsonr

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

# Build flat df of subject-stimulus rows (valence, arousal, dominance)
data = el[names.index('Data')]
rows = []
for subj_idx, subj in enumerate(np.array(data)):
    if getattr(subj, 'dtype', None) and getattr(subj, 'dtype', None).names:
        pnames = subj.dtype.names
        def get_field(name):
            try:
                return np.array(subj[name])
            except Exception:
                return None
        sv = get_field('ScoreValence')
        sa = get_field('ScoreArousal')
        sd = get_field('ScoreDominance')
    elif isinstance(subj, tuple) and getattr(data, 'dtype', None) and getattr(data.dtype, 'names', None):
        pnames = data.dtype.names
        def get_field_tuple(name):
            try:
                i = pnames.index(name)
                return np.array(subj[i])
            except Exception:
                return None
        sv = get_field_tuple('ScoreValence')
        sa = get_field_tuple('ScoreArousal')
        sd = get_field_tuple('ScoreDominance')
    else:
        sv = sa = sd = None
    if sv is None or sa is None or sd is None:
        continue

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
    for stim_idx in range(len(sv)):
        rows.append({'subject': subj_idx, 'stimulus': stim_idx, 'valence': float(sv[stim_idx]), 'arousal': float(sa[stim_idx]), 'dominance': float(sd[stim_idx])})

if len(rows) == 0:
    raise SystemExit('No V/A/D data found')

df = pd.DataFrame(rows)
# Stimulus-level summary
stim = df.groupby('stimulus')[['valence','arousal','dominance']].agg(['mean','std']).reset_index()
stim.columns = ['stimulus','valence_mean','valence_std','arousal_mean','arousal_std','dominance_mean','dominance_std']
# Participant-level summary
part = df.groupby('subject')[['valence','arousal','dominance']].agg(['mean','std']).reset_index()
part.columns = ['subject','valence_mean','valence_std','arousal_mean','arousal_std','dominance_mean','dominance_std']

# --- Stimulus grouped bars (annotated) ---
# If many stimuli, limit to top N by arousal
MAX_SHOW = 20
n_stim = len(stim)
if n_stim > MAX_SHOW:
    # show top MAX_SHOW by arousal
    show_df = stim.sort_values('arousal_mean', ascending=False).head(MAX_SHOW).sort_values('arousal_mean', ascending=True)
else:
    show_df = stim.sort_values('arousal_mean', ascending=True)

plt.figure(figsize=(10, max(4, len(show_df)*0.25)))
ys = np.arange(len(show_df))
width = 0.25
plt.barh(ys - width, show_df['valence_mean'], xerr=show_df['valence_std'], height=width, label='Valence', color='C0')
plt.barh(ys, show_df['arousal_mean'], xerr=show_df['arousal_std'], height=width, label='Arousal', color='C1')
plt.barh(ys + width, show_df['dominance_mean'], xerr=show_df['dominance_std'], height=width, label='Dominance', color='C2')
plt.yticks(ys, show_df['stimulus'].astype(int))
plt.xlabel('Mean rating (1-5)')
plt.title('Mean Valence, Arousal, Dominance per stimulus (top by arousal)')
plt.legend(loc='lower right')
for i, (_, r) in enumerate(show_df.iterrows()):
    plt.text(max(r['valence_mean'], r['arousal_mean'], r['dominance_mean']) + 0.03, i - width, f"{r['valence_mean']:.2f}", va='center', fontsize=7)
    plt.text(max(r['valence_mean'], r['arousal_mean'], r['dominance_mean']) + 0.03, i, f"{r['arousal_mean']:.2f}", va='center', fontsize=7)
    plt.text(max(r['valence_mean'], r['arousal_mean'], r['dominance_mean']) + 0.03, i + width, f"{r['dominance_mean']:.2f}", va='center', fontsize=7)
plt.tight_layout()
out1 = OUT / 'vad_grouped_stimuli_annotated.png'
plt.savefig(out1, dpi=150)
plt.close()
print('Saved', out1)

# --- Participant grouped bars (annotated) ---
# sort participants by mean arousal for readability
part_sorted = part.sort_values('arousal_mean', ascending=True)
plt.figure(figsize=(12, max(4, len(part_sorted)*0.12)))
ys = np.arange(len(part_sorted))
plt.barh(ys - width, part_sorted['valence_mean'], xerr=part_sorted['valence_std'], height=width, label='Valence', color='C0')
plt.barh(ys, part_sorted['arousal_mean'], xerr=part_sorted['arousal_std'], height=width, label='Arousal', color='C1')
plt.barh(ys + width, part_sorted['dominance_mean'], xerr=part_sorted['dominance_std'], height=width, label='Dominance', color='C2')
plt.yticks(ys, part_sorted['subject'].astype(int))
plt.xlabel('Mean rating (1-5)')
plt.title('Mean Valence, Arousal, Dominance per participant')
plt.legend(loc='lower right')
for i, (_, r) in enumerate(part_sorted.iterrows()):
    plt.text(max(r['valence_mean'], r['arousal_mean'], r['dominance_mean']) + 0.03, i - width, f"{r['valence_mean']:.2f}", va='center', fontsize=6)
    plt.text(max(r['valence_mean'], r['arousal_mean'], r['dominance_mean']) + 0.03, i, f"{r['arousal_mean']:.2f}", va='center', fontsize=6)
    plt.text(max(r['valence_mean'], r['arousal_mean'], r['dominance_mean']) + 0.03, i + width, f"{r['dominance_mean']:.2f}", va='center', fontsize=6)
plt.tight_layout()
out2 = OUT / 'vad_grouped_participants_annotated.png'
plt.savefig(out2, dpi=150)
plt.close()
print('Saved', out2)

# --- Correlations and short textual interpretation ---
corr_mat = df[['valence','arousal','dominance']].corr()
va_r, va_p = pearsonr(df['valence'], df['arousal'])
vd_r, vd_p = pearsonr(df['valence'], df['dominance'])
ad_r, ad_p = pearsonr(df['arousal'], df['dominance'])

report_lines = []
report_lines.append('# VAD Visualization Report')
report_lines.append('')
report_lines.append('## Key statistics')
report_lines.append(f'- Observations (rows): {len(df)}')
report_lines.append(f'- Number of stimuli: {len(stim)}')
report_lines.append(f'- Number of participants: {len(part)}')
report_lines.append('')
report_lines.append('## Pairwise correlations (Pearson r, p-value)')
report_lines.append(f'- Valence vs Arousal: r={va_r:.3f}, p={va_p:.3e}')
report_lines.append(f'- Valence vs Dominance: r={vd_r:.3f}, p={vd_p:.3e}')
report_lines.append(f'- Arousal vs Dominance: r={ad_r:.3f}, p={ad_p:.3e}')
report_lines.append('')
report_lines.append('## Stimulus-level trends')
report_lines.append('- See `vad_grouped_stimuli_annotated.png` for mean V/A/D by stimulus (top stimuli by mean arousal are shown).')
# add quick interpretation: compute top stimuli by arousal/valence
top_ar = stim.sort_values('arousal_mean', ascending=False).head(5)[['stimulus','arousal_mean']]
top_va = stim.sort_values('valence_mean', ascending=False).head(5)[['stimulus','valence_mean']]
report_lines.append(f'- Top stimuli by mean arousal: {top_ar.to_dict(orient="records")}')
report_lines.append(f'- Top stimuli by mean valence: {top_va.to_dict(orient="records")}')
report_lines.append('')
report_lines.append('## Participant-level trends')
report_lines.append('- See `vad_grouped_participants_annotated.png` for per-participant means (sorted by arousal).')
report_lines.append('')
# brief explanation based on correlations
if abs(ad_r) > 0.5:
    report_lines.append('- Arousal and dominance show a strong positive relationship: high arousal tends to co-occur with higher dominance ratings.')
else:
    report_lines.append('- Arousal and dominance do not show a strong linear relationship in this dataset.')
if abs(va_r) < 0.1:
    report_lines.append('- Valence and arousal are essentially uncorrelated here (low r).')

(OUT / 'vad_visualization_report.md').write_text('\n'.join(report_lines))
print('Saved vad_visualization_report.md')
