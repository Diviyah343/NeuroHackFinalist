"""Generate correlation visuals for Valence/Arousal/Dominance
Outputs:
 - vad_corr_heatmap_annotated.png (pairwise V/A/D heatmap with r and p)
 - vad_pairplot.png (pairwise scatter with regression)
 - stimulus_corr_<metric>.png (stimulus vs stimulus correlation heatmap)
 - participant_corr_<metric>.png (participant vs participant correlation heatmap)
 - vad_correlations_summary.txt
"""
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.io as sio
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pearsonr

sns.set_theme(style='white')
OUT = Path('.')
MAT = Path('DREAMER.mat')
if not MAT.exists():
    raise SystemExit('DREAMER.mat not found')

m = sio.loadmat(str(MAT), squeeze_me=True)
D = m['DREAMER']
if isinstance(D, np.ndarray) and D.size == 1:
    el = D.item()
else:
    el = D
names = getattr(D, 'dtype', None).names
if names is None or 'Data' not in names:
    raise SystemExit('No Data field')

data = el[names.index('Data')]
rows = []
for subj_idx, subj in enumerate(np.array(data)):
    if getattr(subj, 'dtype', None) and getattr(subj, 'dtype', None).names:
        sv = np.array(subj['ScoreValence']).ravel()
        sa = np.array(subj['ScoreArousal']).ravel()
        sd = np.array(subj['ScoreDominance']).ravel()
    elif isinstance(subj, tuple) and getattr(data, 'dtype', None) and getattr(data.dtype, 'names', None):
        pnames = data.dtype.names
        sv = np.array(subj[pnames.index('ScoreValence')]).ravel()
        sa = np.array(subj[pnames.index('ScoreArousal')]).ravel()
        sd = np.array(subj[pnames.index('ScoreDominance')]).ravel()
    else:
        continue
    # coerce to floats (best effort)
    try:
        sv = sv.astype(float)
        sa = sa.astype(float)
        sd = sd.astype(float)
    except Exception:
        # flatten and take first numeric element
        def flat_first(arr):
            out = []
            for x in np.ravel(arr):
                try:
                    out.append(float(np.array(x).ravel()[0]))
                except Exception:
                    out.append(np.nan)
            return np.array(out)
        sv = flat_first(sv); sa = flat_first(sa); sd = flat_first(sd)

    if not (len(sv) == len(sa) == len(sd)):
        continue
    for i in range(len(sv)):
        rows.append({'subject': subj_idx, 'stimulus': i, 'valence': float(sv[i]), 'arousal': float(sa[i]), 'dominance': float(sd[i])})

if len(rows) == 0:
    raise SystemExit('No V/A/D found')

df = pd.DataFrame(rows)
# Pairwise correlation matrix for VAD
corr = df[['valence','arousal','dominance']].corr()
plt.figure(figsize=(5,4))
sns.heatmap(corr, annot=True, cmap='coolwarm', vmin=-1, vmax=1)
plt.title('Correlation matrix (Valence, Arousal, Dominance)')
plt.tight_layout(); plt.savefig(OUT / 'vad_corr_heatmap_annotated.png', dpi=150); plt.close()
print('Saved vad_corr_heatmap_annotated.png')

# Annotated with r and p-values text
pairs = [('valence','arousal'),('valence','dominance'),('arousal','dominance')]
annot = np.zeros((3,3), dtype=object)
metrics = ['valence','arousal','dominance']
for i,m1 in enumerate(metrics):
    for j,m2 in enumerate(metrics):
        if i==j:
            annot[i,j] = f"1.00\n"
        else:
            r,p = pearsonr(df[m1], df[m2])
            annot[i,j] = f"{r:.2f}\n(p={p:.1e})"
fig, ax = plt.subplots(figsize=(5,4))
sns.heatmap(corr, annot=annot, fmt='', cmap='coolwarm', vmin=-1, vmax=1, ax=ax)
ax.set_title('VAD correlations (r and p)')
plt.tight_layout(); plt.savefig(OUT / 'vad_corr_annot_r_p.png', dpi=150); plt.close()
print('Saved vad_corr_annot_r_p.png')

# Pairplot (scatter + regression)
sns.pairplot(df[['valence','arousal','dominance']], kind='reg', plot_kws={'scatter_kws':{'s':10, 'alpha':0.6}})
plt.suptitle('Pairplot V-A-D', y=1.02)
plt.tight_layout(); plt.savefig(OUT / 'vad_pairplot.png', dpi=150); plt.close()
print('Saved vad_pairplot.png')

# Stimulus-wise similarity heatmaps
for metric in ['valence','arousal','dominance']:
    S = df.pivot(index='stimulus', columns='subject', values=metric)
    # fill per-stimulus missing with row mean
    S_f = S.apply(lambda row: row.fillna(row.mean()), axis=1)
    if S_f.shape[0] < 2 or S_f.shape[1] < 2:
        print(f'Skipping stimulus similarity for {metric}: insufficient data shape {S_f.shape}')
        continue
    stim_corr = np.corrcoef(S_f.values)
    if stim_corr.size == 0 or stim_corr.ndim != 2:
        print(f'Skipping stimulus similarity for {metric}: correlation result invalid')
        continue
    plt.figure(figsize=(6,5))
    sns.heatmap(stim_corr, cmap='vlag', center=0, xticklabels=S_f.index, yticklabels=S_f.index)
    plt.title(f'Stimulus similarity (by {metric})')
    plt.xlabel('Stimulus index'); plt.ylabel('Stimulus index')
    plt.tight_layout(); plt.savefig(OUT / f'stimulus_corr_{metric}.png', dpi=150); plt.close()
    print('Saved', f'stimulus_corr_{metric}.png')

# Participant-wise similarity heatmaps
for metric in ['valence','arousal','dominance']:
    P = df.pivot(index='subject', columns='stimulus', values=metric)
    P_f = P.apply(lambda row: row.fillna(row.mean()), axis=1)
    if P_f.shape[0] < 2 or P_f.shape[1] < 2:
        print(f'Skipping participant similarity for {metric}: insufficient data shape {P_f.shape}')
        continue
    part_corr = np.corrcoef(P_f.values)
    if part_corr.size == 0 or part_corr.ndim != 2:
        print(f'Skipping participant similarity for {metric}: correlation result invalid')
        continue
    plt.figure(figsize=(6,5))
    sns.heatmap(part_corr, cmap='vlag', center=0, xticklabels=P_f.index, yticklabels=P_f.index)
    plt.title(f'Participant similarity (by {metric})')
    plt.xlabel('Subject index'); plt.ylabel('Subject index')
    plt.tight_layout(); plt.savefig(OUT / f'participant_corr_{metric}.png', dpi=150); plt.close()
    print('Saved', f'participant_corr_{metric}.png')

# Save a text summary of overall correlations
with open(OUT / 'vad_correlations_summary.txt', 'w') as f:
    f.write('Pairwise Pearson correlations and p-values:\n')
    for a,b in pairs:
        r,p = pearsonr(df[a], df[b])
        f.write(f'{a} vs {b}: r={r:.3f}, p={p:.3e}\n')
print('Saved vad_correlations_summary.txt')
