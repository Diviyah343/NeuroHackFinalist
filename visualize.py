import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import signal
import scipy.io as sio
import argparse

df = pd.read_csv('DREAMER.csv')

print(df.head())
print(df.info())


parser = argparse.ArgumentParser(description='Visualize DREAMER dataset (CSV or MAT)')
parser.add_argument('--list', action='store_true', help='List available keys/fields in DREAMER.mat')
parser.add_argument('--plot-scores', action='store_true', help='Plot Valence/Arousal score distributions')
parser.add_argument('--plot-eeg', action='store_true', help='Plot EEG for a subject')
parser.add_argument('--subject', type=int, default=0, help='Subject index (default 0)')
parser.add_argument('--trial-type', choices=['stimuli','baseline'], default='stimuli', help='EEG trial type')
parser.add_argument('--trial-index', type=int, default=0, help='Trial index (default 0)')
parser.add_argument('--fs', type=float, default=128.0, help='Sampling rate for PSD (Hz)')
args = parser.parse_args()

# convenience: summary function
def summarize_mat(m):
    keys = [k for k in m.keys() if not k.startswith('__')]
    print('MAT keys:', keys)
    if 'DREAMER' in keys:
        D = m['DREAMER']
        print('D type', type(D), 'shape', getattr(D,'shape',None), 'dtype.names', getattr(D,'dtype',None).names)
        if isinstance(D, np.ndarray) and D.size==1:
            el = D.item()
            # Handle structured numpy.void OR tuple-valued scalar (both appear in different .mat versions)
            if getattr(el, 'dtype', None) is not None and getattr(el, 'dtype', None).names:
                print('DREAMER fields:', el.dtype.names)
                for fld in el.dtype.names:
                    arr = el[fld]
                    try:
                        print(' field', fld, '-> type', type(arr), 'shape', np.array(arr).shape)
                    except Exception:
                        print(' field', fld, '-> type', type(arr))
            elif isinstance(el, tuple) and getattr(D, 'dtype', None) is not None and getattr(D.dtype, 'names', None):
                names = D.dtype.names
                print('DREAMER fields (via D.dtype.names):', names)
                for i, fld in enumerate(names):
                    try:
                        arr = el[i]
                        print(' field', fld, '-> type', type(arr), 'shape', np.array(arr).shape)
                    except Exception:
                        print(' field', fld, '-> type', type(el[i]))
            else:
                print('Unrecognized DREAMER element type:', type(el))
    else:
        for k in keys:
            try:
                print(k, np.array(m[k]).shape)
            except Exception:
                print(k, type(m[k]))

# Helper to auto-extract a trial-like 2D array from nested objects
def extract_first_2d_numeric(m):
    keys = [k for k in m.keys() if not k.startswith('__')]
    for k in keys:
        try:
            a = np.array(m[k])
        except Exception:
            continue
        if a.dtype == object:
            for el in a.ravel():
                try:
                    arr = np.array(el)
                    if arr.ndim == 2 and 2 <= arr.shape[1] <= 128 and arr.size > 100:
                        return arr, f'{k} (inner)'
                except Exception:
                    continue
        else:
            try:
                if a.ndim == 2 and 2 <= a.shape[1] <= 128 and a.size > 100:
                    return a, k
            except Exception:
                continue
    return None, None

# Now command dispatch
if os.path.exists('DREAMER.mat'):
    m = sio.loadmat('DREAMER.mat', squeeze_me=True)
    if args.list:
        summarize_mat(m)

    if args.plot_scores:
        # try to find score arrays
        D = m.get('DREAMER', None)
        if isinstance(D, np.ndarray) and D.size==1:
            el = D.item()
            # Handle structured element or tuple-valued scalar
            if getattr(el, 'dtype', None) is not None and getattr(el, 'dtype', None).names:
                for score_field, title in [('ScoreValence','Valence'), ('ScoreArousal','Arousal'), ('ScoreDominance','Dominance')]:
                    if score_field in el.dtype.names:
                        sf = np.array(el[score_field]).ravel()
                        plt.figure(); plt.hist(sf, bins=6); plt.title(f'{title} scores'); plt.xlabel(title); plt.ylabel('Count'); plt.show()
            elif isinstance(el, tuple) and getattr(D, 'dtype', None) is not None and getattr(D.dtype, 'names', None):
                names = D.dtype.names
                for score_field, title in [('ScoreValence','Valence'), ('ScoreArousal','Arousal'), ('ScoreDominance','Dominance')]:
                    if score_field in names:
                        idx = names.index(score_field)
                        try:
                            sf = np.array(el[idx]).ravel()
                            plt.figure(); plt.hist(sf, bins=6); plt.title(f'{title} scores'); plt.xlabel(title); plt.ylabel('Count'); plt.show()
                        except Exception as e:
                            print(f'Could not plot {score_field}:', e)
        else:
            # fall back to auto-detection of integer 1D arrays
            for k in [k for k in m.keys() if not k.startswith('__')]:
                try:
                    a = np.array(m[k])
                    if a.ndim==1 and np.issubdtype(a.dtype, np.integer) and a.max()<=10:
                        plt.figure(); plt.hist(a, bins=range(int(a.min()),int(a.max())+2)); plt.title(f'Histogram {k}'); plt.show()
                except Exception:
                    continue

    if args.plot_eeg:
        D = m.get('DREAMER', None)
        trial = None
        src = None
        if isinstance(D, np.ndarray) and D.size==1:
            el = D.item()
            # handle structured element or tuple-valued scalar
            eeg_field = None
            if getattr(el, 'dtype', None) is not None and getattr(el, 'dtype', None).names and 'EEG' in el.dtype.names:
                eeg_field = el['EEG']
            elif isinstance(el, tuple) and getattr(D, 'dtype', None) is not None and 'EEG' in D.dtype.names:
                idx = D.dtype.names.index('EEG')
                eeg_field = el[idx]

            if eeg_field is not None:
                # per-subject array
                try:
                    subj_eeg_entry = eeg_field[args.subject]
                except Exception:
                    try:
                        subj_eeg_entry = eeg_field.item()
                    except Exception:
                        subj_eeg_entry = eeg_field
                # subj_eeg_entry may be structured with 'stimuli'/'baseline'
                if isinstance(subj_eeg_entry, np.ndarray) and getattr(subj_eeg_entry, 'dtype', None).names:
                    if args.trial_type in subj_eeg_entry.dtype.names:
                        pieces = subj_eeg_entry[args.trial_type]
                    else:
                        pieces = subj_eeg_entry
                else:
                    pieces = subj_eeg_entry
                if isinstance(pieces, np.ndarray) and pieces.dtype==object:
                    try:
                        trial = np.array(pieces[args.trial_index])
                        src = f'DREAMER->EEG->{args.trial_type}[{args.trial_index}]'
                    except Exception:
                        trial = np.array(pieces[0])
                        src = f'DREAMER->EEG->{args.trial_type}[0] (fallback)'
                else:
                    trial = np.array(pieces)
                    src = f'DREAMER->EEG->{args.trial_type}'
            else:
                # no EEG field found in the structured element; try to find nested EEG inside other fields (e.g., 'Data')
                for idx, fld in enumerate(D.dtype.names):
                    try:
                        arr = el[idx]
                        if isinstance(arr, np.ndarray) and arr.dtype == object and arr.size > 0:
                            first = arr.ravel()[0]
                            if getattr(first, 'dtype', None) and 'EEG' in first.dtype.names:
                                print(f'Found nested EEG under field "{fld}"')
                                eeg_field = arr
                                break
                    except Exception:
                        continue
        # fallback auto-detection
        if trial is None:
            trial, src = extract_first_2d_numeric(m)
        if trial is None:
            print('Could not find an EEG-like 2D numeric array to plot. Use --list to inspect file structure.')
        else:
            print('Plotting trial from', src, 'shape', trial.shape)
            t = np.arange(trial.shape[0])
            n_chan = trial.shape[1] if trial.ndim==2 else 1
            plt.figure(figsize=(10,4))
            for ch in range(min(6, n_chan)):
                offset = ch * (np.nanmax(trial) - np.nanmin(trial)) * 0.12
                plt.plot(t, trial[:,ch] + offset, label=f'Ch {ch}')
            plt.title(f'EEG sample ({src})'); plt.xlabel('Sample index'); plt.ylabel('Amplitude (offset)'); plt.legend(); plt.tight_layout(); plt.show()

            # PSD
            try:
                f,P = signal.welch(trial[:,0], fs=args.fs, nperseg=1024)
                plt.figure(); plt.semilogy(f,P); plt.title('PSD (channel 0)'); plt.xlabel('Hz'); plt.ylabel('Power'); plt.show()
            except Exception as e:
                print('PSD failed:', e)


else:
    # Fallback: CSV behavior (keep previous logic)
    print("Columns:", df.columns.tolist())

    numeric_cols = df.select_dtypes(include='number').columns.tolist()
    if not numeric_cols:
        for c in df.columns:
            df[c + '_numeric'] = pd.to_numeric(df[c].astype(str).str.extract(r'([+-]?\d+\.?\d*)')[0], errors='coerce')
        numeric_cols = df.select_dtypes(include='number').columns.tolist()

    if not numeric_cols:
        raise ValueError('No numeric columns found to plot. Please pick a numeric column.')

    col = numeric_cols[0]
    print(f"Plotting histogram of column: {col}")
    plt.figure()
    df[col].dropna().hist(bins=20)
    plt.xlabel(col)
    plt.ylabel('Frequency')
    plt.title(f'Histogram of {col}')
    plt.show()