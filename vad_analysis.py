"""VAD analysis for DREAMER.mat
Produces:
 - vad_scatter.png: mean valence vs mean arousal per stimulus (colored by mean dominance)
 - vad_grouped_stimuli.png: grouped bar chart of mean V/A/D per stimulus
 - vad_grouped_participants.png: grouped bar chart of mean V/A/D per participant
 - vad_corr_heatmap.png: correlation matrix heatmap for V/A/D (flattened)
 - vad_participant_corrs.png: histogram of per-participant V-A correlations
Also prints summaries and top-3 lists for valence/arousal.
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
OUT_DIR = Path('.')

if not MAT_PATH.exists():
    raise SystemExit('DREAMER.mat not found in workspace')

m = sio.loadmat(str(MAT_PATH), squeeze_me=True)
if 'DREAMER' not in m:
    raise SystemExit('DREAMER key not present in .mat')
D = m['DREAMER']

# Extract Data array robustly (handles structured numpy and tuple-encoded versions)
if isinstance(D, np.ndarray) and D.size == 1:
    el = D.item()
else:
    el = D

# Get field names (from container dtype if possible)
names = getattr(D, 'dtype', None).names
if names is None:
    raise SystemExit('Cannot determine DREAMER field names')

# Extract the `Data` field (array of participants)
if 'Data' in names:
    idx = names.index('Data')
    data = el[idx]
else:
    raise SystemExit('No Data field in DREAMER container')

# data should be an array of participants
n_subjects = np.array(data).size
print('Detected', n_subjects, 'subjects (Data entries)')

# For each subject, extract ScoreValence, ScoreArousal, ScoreDominance (1D arrays of length n_stimuli)
rows = []
for subj_idx, subj in enumerate(np.array(data)):
    # subj might be a structured scalar or ndarray; handle both
    if getattr(subj, 'dtype', None) and getattr(subj, 'dtype', None).names:
        s_names = subj.dtype.names
        # pick fields robustly
        def get_field(name):
            try:
                return np.array(subj[name])
            except Exception:
                return None
        sv = get_field('ScoreValence')
        sa = get_field('ScoreArousal')
        sd = get_field('ScoreDominance')
    elif isinstance(subj, tuple) and getattr(data, 'dtype', None) and getattr(data.dtype, 'names', None):
        # mapping via parent dtype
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

    # If any field is missing, skip this subject
    if sv is None or sa is None or sd is None:
        print(f'Subject {subj_idx}: missing V/A/D, skipping')
        continue

    # Ensure arrays are 1D and same length
    # Ensure each Score field is a flat 1D numeric array (unwrap object scalars if needed)
    def ensure_1d_numeric_array(x):
        a = np.array(x)
        # common pattern: object array with one element that is the real array
        if a.dtype == object and a.size == 1:
            inner = a.item()
            ia = np.array(inner)
            if ia.size > 1:
                return ia.ravel()
            # else fallthrough
        # if object array of arrays, try to take first element
        if a.dtype == object and a.size > 1 and isinstance(a.ravel()[0], (np.ndarray, list)):
            first = np.array(a.ravel()[0])
            return first.ravel()
        # if numeric ndarray, flatten
        if np.issubdtype(a.dtype, np.number):
            return a.ravel()
        # else try to coerce to float array
        try:
            return np.array(a, dtype=float).ravel()
        except Exception:
            return a.ravel()

    sv = ensure_1d_numeric_array(sv)
    sa = ensure_1d_numeric_array(sa)
    sd = ensure_1d_numeric_array(sd)

    n_stim = len(sv)
    if not (len(sa) == n_stim == len(sd)):
        print(f'Subject {subj_idx}: inconsistent stimulus lengths, skipping')
        continue

    for stim_idx in range(n_stim):
        v = float(sv[stim_idx])
        a_ = float(sa[stim_idx])
        d_ = float(sd[stim_idx])
        rows.append({'subject': subj_idx, 'stimulus': stim_idx, 'valence': v, 'arousal': a_, 'dominance': d_})

if len(rows) == 0:
    raise SystemExit('No valid V/A/D data found')

df = pd.DataFrame(rows)
print('Constructed dataframe with shape', df.shape)

# 1) 2D Arousal-Valence Plot (per stimulus mean)
stim_mean = df.groupby('stimulus')[['valence','arousal','dominance']].agg(['mean','std'])
# Flatten columns
stim_mean.columns = ['_'.join(col) for col in stim_mean.columns]
stim_mean = stim_mean.reset_index()

plt.figure(figsize=(8,6))
cm = plt.get_cmap('viridis')
# color by mean dominance
dom = stim_mean['dominance_mean']
colors = (dom - dom.min()) / ((dom.max() - dom.min()) + 1e-9)
plt.scatter(stim_mean['valence_mean'], stim_mean['arousal_mean'], c=colors, cmap='viridis', s=80, edgecolor='k')
for i, r in stim_mean.iterrows():
    plt.text(r['valence_mean']+0.02, r['arousal_mean']+0.02, str(int(r['stimulus'])), fontsize=8)
# quadrant lines at midpoint (3 on a 1-5 scale)
plt.axvline(3, color='grey', linestyle='--', linewidth=0.8)
plt.axhline(3, color='grey', linestyle='--', linewidth=0.8)
plt.xlabel('Mean Valence')
plt.ylabel('Mean Arousal')
plt.title('Stimuli in Arousal-Valence Space (color: mean Dominance)')
cb = plt.colorbar(); cb.set_label('Normalized Dominance')
plt.tight_layout()
out1 = OUT_DIR / 'vad_scatter.png'
plt.savefig(out1, dpi=150)
plt.close()
print('Saved', out1)

# Simple clustering (k=3) to help interpret grouping
# Optional clustering: try sklearn KMeans if available; otherwise skip
try:
    from sklearn.cluster import KMeans
    XY = stim_mean[['valence_mean','arousal_mean']].to_numpy()
    if len(XY) >= 3:
        kmeans = KMeans(n_clusters=min(3,len(XY)), random_state=0).fit(XY)
        stim_mean['cluster'] = kmeans.labels_
        # save cluster centers on same plot
        plt.figure(figsize=(8,6))
        sns.scatterplot(x='valence_mean', y='arousal_mean', hue='cluster', palette='deep', data=stim_mean, s=80)
        for i, r in stim_mean.iterrows():
            plt.text(r['valence_mean']+0.02, r['arousal_mean']+0.02, str(int(r['stimulus'])), fontsize=8)
        plt.axvline(3, color='grey', linestyle='--', linewidth=0.8)
        plt.axhline(3, color='grey', linestyle='--', linewidth=0.8)
        plt.xlabel('Mean Valence'); plt.ylabel('Mean Arousal'); plt.title('KMeans clusters (k=3)')
        plt.tight_layout(); plt.savefig(OUT_DIR / 'vad_scatter_clusters.png', dpi=150); plt.close()
        print('Saved vad_scatter_clusters.png')
except Exception:
    print('sklearn not available — skipping clustering (you can pip install scikit-learn to enable)')

# 2) Multiple Bar Diagram for Arousal, Valence and Dominance (per stimulus)
# Use grouped bars for all stimuli (if many, rotate labels)
n_stim = stim_mean['stimulus'].nunique()
plt.figure(figsize=(max(8, n_stim*0.6), 5))
ind = np.arange(n_stim)
width=0.25
plt.bar(ind - width, stim_mean['valence_mean'], width, yerr=stim_mean['valence_std'], label='Valence')
plt.bar(ind, stim_mean['arousal_mean'], width, yerr=stim_mean['arousal_std'], label='Arousal')
plt.bar(ind + width, stim_mean['dominance_mean'], width, yerr=stim_mean['dominance_std'], label='Dominance')
plt.xticks(ind, stim_mean['stimulus'].astype(int), rotation=45)
plt.xlabel('Stimulus index'); plt.ylabel('Mean rating'); plt.title('Mean V/A/D per stimulus')
plt.legend(); plt.tight_layout(); plt.savefig(OUT_DIR / 'vad_grouped_stimuli.png', dpi=150); plt.close()
print('Saved vad_grouped_stimuli.png')

# Also show aggregated per participant means (grouped bars)
part_mean = df.groupby('subject')[['valence','arousal','dominance']].mean().reset_index()
plt.figure(figsize=(10,5))
ind = np.arange(len(part_mean))
width=0.25
plt.bar(ind - width, part_mean['valence'], width, label='Valence')
plt.bar(ind, part_mean['arousal'], width, label='Arousal')
plt.bar(ind + width, part_mean['dominance'], width, label='Dominance')
plt.xticks(ind, part_mean['subject'].astype(int))
plt.xlabel('Subject'); plt.ylabel('Mean rating'); plt.title('Mean V/A/D per participant')
plt.legend(); plt.tight_layout(); plt.savefig(OUT_DIR / 'vad_grouped_participants.png', dpi=150); plt.close()
print('Saved vad_grouped_participants.png')

# 3) Correlation Analysis
# Flattened correlations across all subject-stimulus pairs
corr_df = df[['valence','arousal','dominance']]
corr_mat = corr_df.corr(method='pearson')
plt.figure(figsize=(5,4))
sns.heatmap(corr_mat, annot=True, cmap='coolwarm', vmin=-1, vmax=1)
plt.title('Pearson correlation matrix (Valence, Arousal, Dominance)')
plt.tight_layout(); plt.savefig(OUT_DIR / 'vad_corr_heatmap.png', dpi=150); plt.close()
print('Saved vad_corr_heatmap.png')

# Print pairwise corr + p-values
pairs = [('valence','arousal'),('valence','dominance'),('arousal','dominance')]
print('\nPairwise correlations (Pearson r, p-value):')
for a,b in pairs:
    r, p = pearsonr(df[a], df[b])
    print(f'{a} vs {b}: r={r:.3f}, p={p:.3e}')

# Participant-wise V-A correlations (each participant correlation across stimuli)
p_corrs = []
for subj, g in df.groupby('subject'):
    if len(g) >= 3:
        r, p = pearsonr(g['valence'], g['arousal'])
        p_corrs.append(r)

plt.figure(figsize=(6,4))
plt.hist(p_corrs, bins=10, edgecolor='k')
plt.xlabel('Valence-Arousal Pearson r'); plt.title('Per-participant V-A correlation distribution')
plt.tight_layout(); plt.savefig(OUT_DIR / 'vad_participant_corrs.png', dpi=150); plt.close()
print('Saved vad_participant_corrs.png')

# Stimulus-wise V-A correlations across participants
s_corrs = []
for stim, g in df.groupby('stimulus'):
    if len(g) >= 3:
        r, p = pearsonr(g['valence'], g['arousal'])
        s_corrs.append(r)

# Print brief summary: top 3 stimuli by valence and by arousal
top_val = stim_mean.sort_values('valence_mean', ascending=False).head(3)[['stimulus','valence_mean']]
top_aro = stim_mean.sort_values('arousal_mean', ascending=False).head(3)[['stimulus','arousal_mean']]
print('\nTop stimuli by mean valence:\n', top_val.to_string(index=False))
print('\nTop stimuli by mean arousal:\n', top_aro.to_string(index=False))

# Save summary text
summary = []
summary.append('Pairwise correlations (valence, arousal, dominance):')
for a,b in pairs:
    r, p = pearsonr(df[a], df[b])
    summary.append(f'{a} vs {b}: r={r:.3f}, p={p:.3e}')
summary.append('')
summary.append('Top stimuli by valence:')
summary.append(top_val.to_string(index=False))
summary.append('')
summary.append('Top stimuli by arousal:')
summary.append(top_aro.to_string(index=False))
(OUT_DIR / 'vad_summary.txt').write_text('\n'.join(summary))
print('\nWrote vad_summary.txt with short findings')
