"""EEG preprocessing utilities for DREAMER.mat

Features:
- find EEG array and sampling rate in DREAMER.mat
- bandpass (butter) + notch filter
- detrend and optional resampling
- simple artifact detection (amplitude/zscore)
- QC plots (raw vs cleaned, PSD before/after)
- PSD computation (per-trial, per-channel) and saved to <out>_psd.npz
- Band-specific PSD features (delta, theta, alpha, beta) computed per trial per electrode and exported to features CSV as columns `band_{name}_ch{ch}`
- CLI interface

Usage examples:
python eeg_preprocess.py --mat DREAMER.mat --subject 0 --hp 1 --lp 40 --notch 50 --resample 128 --qc

"""
from pathlib import Path
import argparse
import numpy as np
import scipy.io as sio
from scipy.signal import butter, filtfilt, iirnotch, detrend, resample_poly, welch
from scipy.stats import kurtosis, ttest_rel
import matplotlib.pyplot as plt
import seaborn as sns
sns.set_theme(style='white')
from scipy.interpolate import griddata
# optional dependency for PPTX summaries
try:
    from pptx import Presentation
    from pptx.util import Inches, Pt
    PPTX_AVAILABLE = True
except Exception:
    Presentation = None
    Inches = None
    Pt = None
    PPTX_AVAILABLE = False


def _psd_power_at_freq(f, P, freq):
    # interpolate log-power for stability
    try:
        import numpy as _np
        pval = float(_np.interp(freq, f, P))
    except Exception:
        # fallback to nearest
        idx = (abs(f - freq)).argmin()
        pval = float(P[idx])
    return pval


def plot_psd_with_notch(raw, clean, fs, notch_freq=None, out_prefix='psd'):
    """Plot PSD before/after and mark notch frequency. Returns (psd_file, power_before, power_after)."""
    f1, P1 = welch(raw, fs=fs, axis=0, nperseg=max(256, fs*2))
    f2, P2 = welch(clean, fs=fs, axis=0, nperseg=max(256, fs*2))
    m1 = P1.mean(axis=1)
    m2 = P2.mean(axis=1)
    plt.figure(figsize=(8,5))
    plt.semilogy(f1, m1, label='raw')
    plt.semilogy(f2, m2, label='clean')
    if notch_freq is not None:
        plt.axvline(notch_freq, color='k', linestyle='--', linewidth=1)
        # annotate power at notch
        p_before = _psd_power_at_freq(f1, m1, notch_freq)
        p_after = _psd_power_at_freq(f2, m2, notch_freq)
        pct = 100.0 * (p_before - p_after) / (p_before + 1e-12)
        plt.text(notch_freq + 1.0, max(m1.max(), m2.max())*0.6, f'50 Hz power: {p_before:.2e} → {p_after:.2e}\nΔ={pct:.1f}%', fontsize=8)
    plt.xlim(0, fs/2)
    plt.xlabel('Frequency (Hz)'); plt.ylabel('PSD'); plt.legend()
    plt.tight_layout(); fname = f'{out_prefix}_psd_notch.png'; plt.savefig(fname, dpi=150); plt.close()
    if notch_freq is None:
        return fname, None, None
    return fname, p_before, p_after


def make_filtering_ppt(out_ppt, title, notch_freq, p_before, p_after, images=(), note=None):
    if not PPTX_AVAILABLE:
        raise RuntimeError('python-pptx not available; install python-pptx to generate PPT')
    prs = Presentation()
    # title slide
    title_slide_layout = prs.slide_layouts[5]  # blank-like
    slide = prs.slides.add_slide(title_slide_layout)
    left = Inches(0.5); top = Inches(0.4)
    tx = slide.shapes.add_textbox(left, top, Inches(9), Inches(1))
    tf = tx.text_frame
    p = tf.paragraphs[0]
    p.text = title
    p.font.size = Pt(24)
    # add images
    img_top = Inches(1.4)
    for i, img in enumerate(images[:4]):
        left = Inches(0.5 + (i%2)*4.5)
        top = img_top + Inches((i//2)*3.0)
        slide.shapes.add_picture(img, left, top, width=Inches(4))
    # add note box
    note_top = img_top + Inches(3.6)
    tb = slide.shapes.add_textbox(Inches(0.5), note_top, Inches(9), Inches(1.5))
    tbf = tb.text_frame
    tbf.text = f'Notch {notch_freq} Hz power: {p_before:.2e} → {p_after:.2e} (Δ={100.0*(p_before-p_after)/(p_before+1e-12):.1f}%)\n{note or ""}'
    prs.save(out_ppt)
    return out_ppt
# optional dependency: scikit-learn for ICA
try:
    from sklearn.decomposition import FastICA
    SKLEARN_ICA = True
except Exception:
    FastICA = None
    SKLEARN_ICA = False



def find_first_2d_numeric(obj, path=()):
    """Recursively search for the first 2D numeric array inside a nested MATLAB-like object."""
    import numpy as _np
    if isinstance(obj, (_np.ndarray, list, tuple)):
        try:
            arr = _np.array(obj)
        except Exception:
            arr = None
        # direct 2D numeric
        if isinstance(arr, _np.ndarray) and arr.dtype.kind in 'fiu' and arr.ndim == 2:
            return arr, path
        # try iterate
        if isinstance(obj, _np.ndarray) and obj.size == 1:
            return find_first_2d_numeric(obj.item(), path + ('item',))
        for i, e in enumerate(obj):
            try:
                res = find_first_2d_numeric(e, path + (str(i),))
            except Exception:
                res = None
            if res is not None:
                return res
    elif hasattr(obj, 'dtype') and getattr(obj.dtype, 'names', None):
        # structured array / numpy.void
        names = obj.dtype.names
        for n in names:
            try:
                val = obj[n]
            except Exception:
                continue
            res = find_first_2d_numeric(val, path + (n,))
            if res is not None:
                return res
    elif isinstance(obj, dict):
        for k,v in obj.items():
            res = find_first_2d_numeric(v, path + (k,))
            if res is not None:
                return res
    elif hasattr(obj, '__iter__') and not isinstance(obj, (str, bytes)):
        for i, e in enumerate(obj):
            res = find_first_2d_numeric(e, path + (str(i),))
            if res is not None:
                return res
    else:
        # scalar
        try:
            arr = np.array(obj)
            if arr.dtype.kind in 'fiu' and arr.ndim == 2:
                return arr, path
        except Exception:
            pass
    return None


def get_sampling_rate_from_mat(m):
    # Common field names
    for key in ['EEG_SamplingRate', 'SamplingRate', 'fs', 'Fs']:
        if key in m:
            try:
                return float(m[key])
            except Exception:
                pass
    # look for nested fields
    if 'DREAMER' in m:
        D = m['DREAMER']
        # try attribute
        names = getattr(D, 'dtype', None)
        if names and getattr(D.dtype, 'names', None):
            for n in D.dtype.names:
                if 'Sampling' in n or 'Rate' in n or 'fs' in n.lower():
                    try:
                        val = D[n]
                        return float(np.array(val).ravel()[0])
                    except Exception:
                        pass
    return None


def butter_bandpass(lowcut, highcut, fs, order=4):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    return b, a


def apply_notch(data, fs, freq=50.0, Q=30.0, kind='iir'):
    """Apply a notch filter at `freq` Hz. Two modes supported:
    - 'iir': narrow IIR notch (iirnotch with Q)
    - 'bandstop': short bandstop (trap) implemented with a narrow Butterworth bandstop
    """
    if kind == 'iir':
        b, a = iirnotch(freq / (fs/2.), Q)
        return filtfilt(b, a, data, axis=0)
    elif kind == 'bandstop':
        # Trap band: +/- 1 Hz around the target frequency (adjustable)
        bw = 1.0
        low = (freq - bw) / (fs/2.)
        high = (freq + bw) / (fs/2.)
        # ensure bounds
        low = max(0.0, low)
        high = min(0.999, high)
        b, a = butter(4, [low, high], btype='bandstop')
        return filtfilt(b, a, data, axis=0)
    else:
        raise ValueError('Unknown notch kind: ' + str(kind))


def preprocess(eeg, fs, hp=0.5, lp=45.0, notch_freq=None, notch_type='bandstop', resample_fs=None, detrend_flag=True):
    x = np.array(eeg, dtype=float)
    # shape convention: samples x channels
    if x.ndim == 1:
        x = x[:, None]
    # detrend
    if detrend_flag:
        x = detrend(x, axis=0, type='linear')
    # bandpass
    if hp is not None and lp is not None and hp < lp:
        b, a = butter_bandpass(hp, lp, fs, order=4)
        x = filtfilt(b, a, x, axis=0)
    # notch
    if notch_freq is not None:
        x = apply_notch(x, fs, freq=notch_freq, Q=30.0, kind=notch_type)
    # resample (to integer rate if specified)
    if resample_fs is not None and resample_fs != fs:
        from math import gcd
        up = int(resample_fs)
        down = int(fs)
        g = gcd(up, down)
        up //= g; down //= g
        x = resample_poly(x, up, down, axis=0)
        fs = resample_fs
    return x, fs


def detect_artifacts(eeg, fs, amp_thresh=100.0, z_thresh=5.0):
    # amp_thresh in microvolts; assumes signal units are uV or similar
    bad_mask = np.zeros(eeg.shape, dtype=bool)
    bad_mask |= np.abs(eeg) > amp_thresh
    # zscore across time for each channel
    zs = (eeg - eeg.mean(0)) / (eeg.std(0) + 1e-12)
    bad_mask |= np.abs(zs) > z_thresh
    # mark samples where any channel is bad
    bad_samples = bad_mask.any(axis=1)
    return bad_samples, bad_mask


def _fill_nans_interpolate(x):
    """Linearly interpolate NaNs per channel (1D along time)."""
    x = np.array(x, dtype=float)
    n_samples, n_ch = x.shape
    out = x.copy()
    for ch in range(n_ch):
        arr = out[:, ch]
        isnan = np.isnan(arr)
        if not isnan.any():
            continue
        notnan_idx = np.where(~isnan)[0]
        if notnan_idx.size == 0:
            out[:, ch] = 0.0
            continue
        # interpolate
        interp_vals = np.interp(np.arange(n_samples), notnan_idx, arr[notnan_idx])
        out[isnan, ch] = interp_vals[isnan]
    return out


def run_ica(eeg, n_components=None, random_state=0):
    """Run FastICA and return sources S (n_samples x n_comp), mixing matrix (n_features x n_comp), and ica object."""
    if not SKLEARN_ICA:
        raise RuntimeError('scikit-learn not available: install scikit-learn to use ICA')
    X = np.array(eeg, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    ica = FastICA(n_components=n_components, random_state=random_state)
    S = ica.fit_transform(X)  # n_samples x n_components
    mixing = ica.mixing_  # n_features x n_components
    mean_ = ica.mean_
    return S, mixing, mean_, ica


def compute_component_stats(S, fs):
    """Compute simple stats per component for artifact heuristics."""
    n_samples, n_comp = S.shape
    p2p = np.ptp(S, axis=0)
    var = np.var(S, axis=0)
    kur = kurtosis(S, axis=0, fisher=False)
    # PSD-based ratios
    hf_ratio = np.zeros(n_comp)
    lf_ratio = np.zeros(n_comp)
    for i in range(n_comp):
        f, P = welch(S[:, i], fs=fs, nperseg=min(2048, max(256, fs*2)))
        # power 1-45
        mask_total = (f >= 1) & (f <= min(45, fs/2 - 1e-6))
        mask_hf = f >= 30
        mask_lf = f <= 4
        total = P[mask_total].sum() if mask_total.any() else P.sum()
        hf = P[mask_hf].sum() if mask_hf.any() else 0.0
        lf = P[mask_lf].sum() if mask_lf.any() else 0.0
        hf_ratio[i] = hf / (total + 1e-12)
        lf_ratio[i] = lf / (total + 1e-12)
    return {'p2p': p2p, 'var': var, 'kurtosis': kur, 'hf_ratio': hf_ratio, 'lf_ratio': lf_ratio}


def auto_detect_ica_components(stats, thresh_p2p_factor=3.0, hf_thresh=0.3, lf_thresh=0.5, kur_thresh=5.0):
    """Return a list of component indices flagged as artifact candidates using simple heuristics."""
    p2p = stats['p2p']
    median_p2p = np.median(p2p)
    candidates = set()
    # Blink-like: very large amplitude and concentrated in low freq
    blink_idx = np.where((p2p > thresh_p2p_factor * median_p2p) & (stats['lf_ratio'] > lf_thresh))[0]
    for i in blink_idx:
        candidates.add(int(i))
    # Muscle-like: high power at >30Hz
    muscle_idx = np.where(stats['hf_ratio'] > hf_thresh)[0]
    for i in muscle_idx:
        candidates.add(int(i))
    # Spiky/kurtotic components
    kur_idx = np.where(stats['kurtosis'] > kur_thresh)[0]
    for i in kur_idx:
        candidates.add(int(i))
    return sorted(list(candidates))


def plot_ica_qc(S, mixing, fs, out_prefix='ica'):
    import matplotlib.pyplot as plt
    n_comp = S.shape[1]
    # time series (first up to 8 comps)
    nshow = min(n_comp, 8)
    t = np.arange(S.shape[0]) / fs
    plt.figure(figsize=(10, 2*nshow))
    for i in range(nshow):
        ax = plt.subplot(nshow, 1, i+1)
        ax.plot(t, S[:, i], color='C'+str(i%10))
        ax.set_ylabel(f'IC {i}')
    plt.xlabel('Time (s)')
    plt.tight_layout(); plt.savefig(f'{out_prefix}_components_traces.png', dpi=150); plt.close()

    # PSD per component (first up to 8)
    plt.figure(figsize=(10, 2*nshow))
    for i in range(nshow):
        f, P = welch(S[:, i], fs=fs, nperseg=min(2048, max(256, fs*2)))
        plt.subplot(nshow, 1, i+1)
        plt.semilogy(f, P)
        plt.xlim(0, fs/2)
        plt.ylabel(f'IC {i}')
    plt.xlabel('Hz')
    plt.tight_layout(); plt.savefig(f'{out_prefix}_components_psd.png', dpi=150); plt.close()

    # mixing weights as bar plots
    plt.figure(figsize=(8, max(3, n_comp/2)))
    plt.imshow(mixing, aspect='auto', cmap='RdBu_r')
    plt.colorbar(label='mixing weight')
    plt.xlabel('IC index'); plt.ylabel('Channel index')
    plt.title('Mixing matrix (channels x ICs)')
    plt.tight_layout(); plt.savefig(f'{out_prefix}_mixing.png', dpi=150); plt.close()


def _channel_circle_positions(n_ch, radius=1.0):
    """Return x,y positions placed around a circle for n_ch channels."""
    angles = np.linspace(0, 2*np.pi, n_ch, endpoint=False)
    xs = radius * np.sin(angles)
    ys = radius * np.cos(angles)
    return np.vstack([xs, ys]).T


def plot_ica_topographies(mixing, ch_names=None, out_prefix='ica_topo'):
    """Create simple circular topographies for each IC from the mixing matrix.
    mixing: channels x components
    ch_names: optional list of channel labels
    Saves PNG images: <out_prefix>_IC{idx}_topo.png and a combined montage.
    """
    mixing = np.array(mixing)
    n_ch, n_comp = mixing.shape
    pos = _channel_circle_positions(n_ch)
    # grid for interpolation
    grid_x, grid_y = np.mgrid[-1.1:1.1:200j, -1.1:1.1:200j]
    montage_cols = min(8, n_comp)
    montage_rows = int(np.ceil(n_comp / montage_cols))
    fig_m, axes = plt.subplots(montage_rows, montage_cols, figsize=(3*montage_cols, 3*montage_rows))
    axes = np.atleast_2d(axes)
    for ic in range(n_comp):
        vals = mixing[:, ic]
        # interpolate using griddata
        try:
            grid_z = griddata(pos, vals, (grid_x, grid_y), method='cubic')
        except Exception:
            grid_z = griddata(pos, vals, (grid_x, grid_y), method='linear')
        # mask outside circle
        mask = (grid_x**2 + grid_y**2) > 1.1**2
        grid_z[mask] = np.nan
        # individual file
        plt.figure(figsize=(3,3))
        plt.contourf(grid_x, grid_y, grid_z, levels=50, cmap='RdBu_r')
        plt.scatter(pos[:,0], pos[:,1], c='k', s=20)
        if ch_names:
            for i, nm in enumerate(ch_names):
                plt.text(pos[i,0], pos[i,1], str(nm), fontsize=6)
        plt.title(f'IC {ic} topo')
        plt.axis('off')
        plt.tight_layout(); plt.savefig(f'{out_prefix}_IC{ic}_topo.png', dpi=150); plt.close()
        # add to montage
        r = ic // montage_cols
        c = ic % montage_cols
        ax = axes[r, c]
        im = ax.contourf(grid_x, grid_y, grid_z, levels=50, cmap='RdBu_r')
        ax.scatter(pos[:,0], pos[:,1], c='k', s=10)
        ax.set_title(f'IC {ic}', fontsize=8)
        ax.axis('off')
    # hide remaining axes
    for idx in range(n_comp, montage_rows*montage_cols):
        r = idx // montage_cols; c = idx % montage_cols
        axes[r, c].axis('off')
    fig_m.tight_layout(); fig_m.savefig(f'{out_prefix}_montage.png', dpi=150); plt.close(fig_m)


def justify_ica_component(ic_idx, stats, mixing, lf_thresh=0.5, hf_thresh=0.3, kur_thresh=5.0, p2p_factor=3.0):
    """Return a tuple (label, explanation) describing the likely artifact type and numeric justification.
    Labels: 'blink', 'muscle', 'spike', 'localized', 'unknown'"""
    p2p = float(stats['p2p'][ic_idx])
    median_p2p = float(np.median(stats['p2p']))
    hf = float(stats['hf_ratio'][ic_idx])
    lf = float(stats['lf_ratio'][ic_idx])
    kur = float(stats['kurtosis'][ic_idx])
    label_parts = []
    reasons = []
    if (p2p > p2p_factor * median_p2p) and (lf > lf_thresh):
        label_parts.append('blink')
        reasons.append(f'Large amplitude (p2p={p2p:.2f} > {p2p_factor}×median={median_p2p:.2f}) and LF ratio={lf:.2f}')
    if hf > hf_thresh:
        label_parts.append('muscle')
        reasons.append(f'High HF ratio={hf:.2f} (> {hf_thresh})')
    if kur > kur_thresh:
        label_parts.append('spike')
        reasons.append(f'High kurtosis={kur:.2f} (> {kur_thresh})')
    # mixing concentration
    mix = np.abs(mixing[:, ic_idx])
    top_channels = [int(x) for x in np.argsort(mix)[-3:][::-1]]
    mix_ratio = float(mix.max() / (mix.mean() + 1e-12))
    if mix_ratio > 3.0:
        label_parts.append('localized')
        reasons.append(f'Localized to channels {top_channels} (mix_ratio={mix_ratio:.2f})')
    if not label_parts:
        label_parts = ['unknown']
        reasons.append('No strong artifact signature detected')
    label = '+'.join(label_parts)
    explanation = '; '.join(reasons)
    # include numeric summary
    explanation = explanation + f'; metrics: p2p={p2p:.2f}, hf_ratio={hf:.2f}, lf_ratio={lf:.2f}, kurtosis={kur:.2f}'
    return label, explanation


# -------------------- ASR (Artifact Subspace Reconstruction) --------------------
def asr_calibrate(eeg, fs, calib_sec=30.0, max_frac_nan=0.1, reg=1e-6):
    """Choose a calibration segment (clean-ish) and compute reference covariance.
    Picks the contiguous segment of length calib_sec with the fewest NaNs (if available).
    Returns regularized covariance matrix (channels x channels).
    """
    X = np.array(eeg, dtype=float)
    n_samples, n_ch = X.shape
    if calib_sec <= 0:
        calib_sec = 30.0
    win = int(min(n_samples, int(calib_sec * fs)))
    if win < 2:
        raise RuntimeError('Calibration window too short')
    # sliding search for best segment with fewest NaNs
    best_idx = 0
    best_nan_frac = 1.0
    step = max(1, win // 10)
    for start in range(0, max(1, n_samples - win + 1), step):
        seg = X[start:start+win, :]
        nan_frac = np.isnan(seg).mean()
        if nan_frac < best_nan_frac and nan_frac <= max_frac_nan:
            best_nan_frac = nan_frac
            best_idx = start
            if best_nan_frac == 0:
                break
    seg = X[best_idx:best_idx+win, :]
    # where NaNs present, interpolate linearly per channel
    seg = _fill_nans_interpolate(seg)
    cov = np.cov(seg, rowvar=False, bias=True)
    # regularize to avoid singularities
    cov += reg * np.eye(n_ch)
    return cov


def apply_asr(eeg, ref_cov, fs, window_sec=0.5, step_sec=0.25, cutoff=3.0, reg=1e-6, return_diagnostics=False):
    """Apply simplified ASR to the data.
    - ref_cov: covariance from calibration (channels x channels)
    - window_sec: sliding window length to evaluate (seconds)
    - step_sec: hop size (seconds)
    - cutoff: threshold for eigenvalue ratio (typical values 3-5)

    If return_diagnostics True, returns (out, diagnostics) where diagnostics contains
    - 'counts' : per-sample number of windows contributing
    - 'diff' : per-sample mean absolute change from original
    - 'n_modified_samples' : number of samples with change > small threshold
    """
    X = np.array(eeg, dtype=float)
    n_samples, n_ch = X.shape
    win = max(2, int(window_sec * fs))
    hop = max(1, int(step_sec * fs))
    # precompute inv_ref_sqrt via eigen-decomposition
    eigvals, eigvecs = np.linalg.eigh(ref_cov)
    eigvals[eigvals <= 0] = 1e-12
    inv_sqrt = eigvecs @ np.diag(1.0 / np.sqrt(eigvals)) @ eigvecs.T
    sqrt_ref = eigvecs @ np.diag(np.sqrt(eigvals)) @ eigvecs.T

    out = X.copy()
    counts = np.zeros((n_samples,), dtype=int)
    accum = np.zeros_like(out)

    for start in range(0, max(1, n_samples - win + 1), hop):
        seg = X[start:start+win, :]
        seg_centered = seg - np.nanmean(seg, axis=0)
        # interpolate NaNs for window covariance estimation
        seg_centered = _fill_nans_interpolate(seg_centered)
        Cw = np.cov(seg_centered, rowvar=False, bias=True)
        # whitened covariance
        Smat = inv_sqrt @ Cw @ inv_sqrt
        # symmetricization
        Smat = (Smat + Smat.T) / 2.0
        wvals, wvecs = np.linalg.eigh(Smat)
        # large eigenvalues indicate artifactual subspace
        bad_idx = np.where(wvals > (cutoff**2))[0]
        if bad_idx.size == 0:
            # no action needed; accumulate original segment
            accum[start:start+win, :] += seg
            counts[start:start+win] += 1
            continue
        # compute bad subspace in sensor space: q = inv_sqrt @ u (u = eigenvecs)
        U_bad = wvecs[:, bad_idx]
        Q = inv_sqrt @ U_bad  # channels x k
        # orthonormalize Q
        Q, _ = np.linalg.qr(Q)
        # projection matrix onto bad subspace
        P_bad = Q @ Q.T
        # remove projection from centered data
        seg_clean = seg_centered - seg_centered @ P_bad
        # add back mean
        seg_clean += np.nanmean(seg, axis=0)
        accum[start:start+win, :] += seg_clean
        counts[start:start+win] += 1
    # average overlapped windows
    mask_nonzero = counts > 0
    out[mask_nonzero, :] = accum[mask_nonzero, :] / counts[mask_nonzero, None]
    # for samples not covered (edge cases), keep original
    if return_diagnostics:
        diff = np.nanmean(np.abs(out - X), axis=1)
        n_modified = int((diff > 1e-6).sum())
        diagnostics = {'counts': counts, 'diff': diff, 'n_modified_samples': n_modified}
        return out, diagnostics
    return out

# -------------------- end ASR --------------------


def plot_qc(raw, clean, fs, chans=None, out_prefix='eeg_qc', notch_freq=None):
    if chans is None:
        nch = raw.shape[1]
        chans = list(range(min(5, nch)))
    t_raw = np.arange(raw.shape[0]) / fs
    plt.figure(figsize=(10, 6))
    for i, ch in enumerate(chans):
        ax = plt.subplot(len(chans), 1, i+1)
        ax.plot(t_raw, raw[:, ch], color='0.7', label='raw')
        ax.plot(t_raw, clean[:, ch], color='C1', label='clean', linewidth=0.8)
        ax.set_ylabel(f'ch{ch}')
        if i == 0:
            ax.legend()
    plt.xlabel('Time (s)')
    plt.tight_layout(); plt.savefig(f'{out_prefix}_traces.png', dpi=150); plt.close()

    # PSD (annotate notch if provided)
    psd_img, p_before, p_after = plot_psd_with_notch(raw, clean, fs, notch_freq=notch_freq, out_prefix=out_prefix)
    # return the PSD image and power at notch for external reports
    return psd_img, p_before, p_after


def car_reference(eeg, exclude=None):
    """Apply Common Average Reference (CAR).
    eeg: samples x channels (may contain NaNs)
    exclude: list of channel indices to exclude from reference (optional)

    Returns (eeg_car, reference_vector)
    """
    X = np.array(eeg, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    n_samples, n_ch = X.shape
    exclude_idx = set(exclude or [])
    include_idx = [i for i in range(n_ch) if i not in exclude_idx]
    if len(include_idx) == 0:
        raise ValueError('No channels available for CAR after exclusion')
    # compute per-sample mean across included channels, ignoring NaNs
    ref = np.nanmean(X[:, include_idx], axis=1)
    # subtract reference
    Xcar = X - ref[:, None]
    return Xcar, ref


def referencing_explanation():
    """Return a short explanation text about referencing."""
    return (
        'Common Average Reference (CAR) subtracts the mean across channels at each timepoint. '
        'Referencing matters because EEG measures potentials relative to a reference; an inappropriate '
        'reference can bias topographies, change measured amplitudes, and affect connectivity or '
        'spectral estimates. CAR reduces global noise common to many channels but can spread focal '
        'artifacts if large noisy channels are present — excluding bad channels from the reference is advisable.'
    )


def load_eeg_from_mat(mat_path, subject=0):
    mat_path = Path(mat_path)
    if not mat_path.exists():
        raise FileNotFoundError(mat_path)
    m = sio.loadmat(str(mat_path), squeeze_me=True)
    # attempt to find sampling rate
    fs = get_sampling_rate_from_mat(m)
    # search for first 2D numeric array
    res = find_first_2d_numeric(m)
    if res is None:
        raise RuntimeError('No 2D numeric array found in mat file')
    arr, path = res
    print('Found EEG array at path:', '->'.join(map(str,path)), 'shape=', arr.shape)
    return np.array(arr, dtype=float), fs


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--mat', default='DREAMER.mat')
    p.add_argument('--subject', type=int, default=0)
    p.add_argument('--hp', type=float, default=0.5)
    p.add_argument('--lp', type=float, default=45.0)
    p.add_argument('--notch', type=float, default=50.0)
    p.add_argument('--notch-type', choices=['iir','bandstop'], default='bandstop')
    p.add_argument('--resample', type=int, default=None)
    p.add_argument('--amp-thresh', type=float, default=100.0)
    p.add_argument('--z-thresh', type=float, default=5.0)
    p.add_argument('--qc', action='store_true')
    p.add_argument('--ppt', action='store_true', help='Produce a PowerPoint summarizing filtering (requires python-pptx)')
    p.add_argument('--segment', action='store_true', help='Segment EEG into trials and baselines')
    p.add_argument('--trial-duration', type=float, default=None, help='Trial duration in seconds (fixed-length segmentation)')
    p.add_argument('--n-trials', type=int, default=None, help='Number of trials to split recording into (equal-length)')
    p.add_argument('--trial-onsets-file', type=str, default=None, help='CSV file with trial onset times (seconds)')
    p.add_argument('--baseline-sec', type=float, default=0.5, help='Baseline window length (seconds) before trial onset to use for baseline correction')
    p.add_argument('--post-sec', type=float, default=0.5, help='Post-stimulus window (seconds) used for trial statistics')
    p.add_argument('--save-trials', action='store_true', help='Save segmented trials to an NPZ')
    p.add_argument('--features-csv', type=str, default=None, help='Path to save per-trial features CSV')
    p.add_argument('--car', action='store_true', help='Apply Common Average Reference (CAR)')
    p.add_argument('--car-exclude', type=str, default='', help='Comma-separated channel indices to exclude from CAR')
    # ASR options
    p.add_argument('--asr', action='store_true', help='Run ASR (Artifact Subspace Reconstruction)')
    p.add_argument('--asr-only', action='store_true', help='Run ASR and skip ICA and further steps')
    p.add_argument('--no-asr-plot', action='store_true', help="Don't save ASR QC plots")
    p.add_argument('--asr-cutoff', type=float, default=3.0, help='ASR cutoff threshold (eigenvalue ratio)')
    p.add_argument('--asr-calib-sec', type=float, default=30.0, help='Seconds of clean calibration data for ASR')
    p.add_argument('--ica', action='store_true', help='Run ICA and produce QC for components')
    p.add_argument('--ica-ncomponents', type=int, default=None, help='Number of ICA components (default: n_channels)')
    p.add_argument('--ica-auto', action='store_true', help='Run automatic ICA artifact detection and report candidates')
    p.add_argument('--ica-remove', type=str, default=None, help='Comma-separated list of IC indices to remove (e.g., 0,2)')
    p.add_argument('--ica-auto-remove', action='store_true', help='Automatically remove ICA candidate components (use with --ica-auto)')
    p.add_argument('--out', default='cleaned_eeg.npz')
    args = p.parse_args()

    eeg, fs = load_eeg_from_mat(args.mat, subject=args.subject)
    print('Original shape:', eeg.shape, 'fs:', fs)
    clean, fs_new = preprocess(eeg, fs or 128.0, hp=args.hp, lp=args.lp, notch_freq=args.notch, notch_type=args.notch_type, resample_fs=args.resample)
    bad_samples, bad_mask = detect_artifacts(clean, fs_new, amp_thresh=args.amp_thresh, z_thresh=args.z_thresh)
    print('Bad samples detected:', bad_samples.sum(), '/', len(bad_samples))
    # Simple mask: set bad samples to nan
    clean_masked = clean.copy()
    clean_masked[bad_samples, :] = np.nan

    # Optionally apply Common Average Reference (CAR)
    if args.car:
        excl = []
        if args.car_exclude:
            try:
                excl = [int(x.strip()) for x in args.car_exclude.split(',') if x.strip()!='']
            except Exception:
                print('Invalid --car-exclude list; ignoring')
                excl = []
        try:
            car_data, ref = car_reference(clean_masked, exclude=excl)
            clean_masked = car_data
            # detailed CAR report (stats + plots)
            out_pref = Path(args.out).stem + '_car'
            expl = referencing_explanation()
            ref_mean = float(np.nanmean(ref))
            ref_std = float(np.nanstd(ref))
            ref_na_frac = float(np.isnan(ref).mean())
            n_included = len([i for i in range(clean_masked.shape[1]) if i not in excl])
            with open(out_pref + '_explanation.txt', 'w') as ef:
                ef.write(expl + '\n\n')
                ef.write(f'Channels excluded from CAR: {excl}\n')
                ef.write(f'Channels included in CAR: {n_included}\n')
                ef.write(f'Reference mean: {ref_mean:.6g}, std: {ref_std:.6g}\n')
                ef.write(f'Fraction NaN in reference: {ref_na_frac:.4f}\n')
                ef.write('\nNote: CAR subtracts the per-sample mean across included channels. If the reference contains many NaNs, consider interpolating bad channels or excluding them from CAR.\n')
                ef.write('Recommendation: Apply CAR before ICA to reduce common-mode noise; exclude noisy channels to avoid spreading artifacts.\n')
            # save reference plots
            try:
                t = np.arange(ref.size) / fs_new
                plt.figure(figsize=(10,3))
                plt.plot(t, ref, color='C2')
                plt.title('CAR reference time series')
                plt.xlabel('Time (s)')
                plt.tight_layout(); plt.savefig(out_pref + '_ref_ts.png', dpi=150); plt.close()
                f, P = welch(np.nan_to_num(ref), fs=fs_new, nperseg=max(256, fs_new*2))
                plt.figure(figsize=(6,3)); plt.semilogy(f, P); plt.xlim(0, fs_new/2); plt.title('CAR reference PSD'); plt.tight_layout(); plt.savefig(out_pref + '_ref_psd.png', dpi=150); plt.close()
            except Exception as e:
                print('Could not save CAR plots:', e)
            print('Applied CAR; saved explanation to', out_pref + '_explanation.txt')
        except Exception as e:
            print('CAR failed:', e)

    # Optionally run ASR
    if args.asr:
        print(f'Running ASR with cutoff={args.asr_cutoff}, calib_sec={args.asr_calib_sec}')
        try:
            ref_cov = asr_calibrate(clean_masked, fs_new, calib_sec=args.asr_calib_sec)
            asr_out, asr_diag = apply_asr(clean_masked, ref_cov, fs_new, cutoff=args.asr_cutoff, return_diagnostics=True)
            var_before = float(np.nanvar(clean_masked))
            var_after = float(np.nanvar(asr_out))
            pct_var_reduction = 100.0 * (var_before - var_after) / (var_before + 1e-12)
            pct_modified = 100.0 * asr_diag['n_modified_samples'] / float(clean_masked.shape[0])
            out_pref = Path(args.out).stem + '_asr'
            # save cleaned
            np.savez(Path(args.out).with_suffix('').name + '_asr_cleaned.npz', eeg_raw=eeg, eeg_clean=asr_out, fs=fs_new, asr_diag=asr_diag)
            # save explanation
            with open(out_pref + '_explanation.txt', 'w') as ef:
                ef.write('ASR summary\n')
                ef.write(f'Cutoff: {args.asr_cutoff}\n')
                ef.write(f'Calibration seconds: {args.asr_calib_sec}\n')
                ef.write(f'Samples modified: {asr_diag["n_modified_samples"]} ({pct_modified:.2f}%)\n')
                ef.write(f'Variance before: {var_before:.4e}; after: {var_after:.4e} (reduction {pct_var_reduction:.2f}%)\n')
                ef.write('\nExplanation of cutoff (k):\n')
                ef.write('ASR compares the covariance in short sliding windows to a calibration covariance.\n')
                ef.write('Large eigenvalues (relative to the calibration) indicate transient high-variance subspaces;\n')
                ef.write('k is the eigenvalue magnitude threshold (components with eigenvalue > k^2 are considered artifactual).\n')
                ef.write('Typical k values are 3-5: lower k is more aggressive (removes more), higher k is conservative.\n')
            # create an explicit cutoff explanation file
            with open(out_pref + '_cutoff_explanation.txt', 'w') as cf:
                cf.write(f'ASR cutoff (k) used: {args.asr_cutoff}\n')
                cf.write('Interpretation: windows whose whitened covariance eigenvalues exceed k^2 are projected out.\n')
                cf.write('Recommendation: inspect the ASR _diff_heatmap and number of modified samples; if too many samples were modified, increase k to be more conservative.\n')
            print('Saved ASR cleaned file and explanation')
            # optionally plot ASR QC (unless explicitly disabled)
            if not args.no_asr_plot:
                # small QC plots: traces and PSD before/after and diff heatmap
                def plot_asr_qc(raw, clean, fs, out_prefix='asr_qc'):
                    t = np.arange(raw.shape[0]) / fs
                    nch = raw.shape[1]
                    chans = list(range(min(5, nch)))
                    plt.figure(figsize=(10, 6))
                    for i, ch in enumerate(chans):
                        ax = plt.subplot(len(chans), 1, i+1)
                        ax.plot(t, raw[:, ch], color='0.7', label='pre-asr')
                        ax.plot(t, clean[:, ch], color='C1', label='post-asr')
                        ax.set_ylabel(f'ch{ch}')
                        if i == 0:
                            ax.legend()
                    plt.xlabel('Time (s)')
                    plt.tight_layout(); plt.savefig(out_pref + '_traces.png', dpi=150); plt.close()

                    # PSD
                    plt.figure(figsize=(8,5))
                    f1, P1 = welch(raw, fs=fs, axis=0, nperseg=fs*2)
                    f2, P2 = welch(clean, fs=fs, axis=0, nperseg=fs*2)
                    m1 = P1.mean(axis=1)
                    m2 = P2.mean(axis=1)
                    plt.semilogy(f1, m1, label='pre-asr')
                    plt.semilogy(f2, m2, label='post-asr')
                    plt.xlim(0, fs/2)
                    plt.xlabel('Frequency (Hz)'); plt.ylabel('PSD'); plt.legend()
                    plt.tight_layout(); plt.savefig(out_pref + '_psd.png', dpi=150); plt.close()

                    # diff heatmap
                    diff = np.abs(clean - raw)
                    plt.figure(figsize=(8,4))
                    plt.imshow(diff.T, aspect='auto', cmap='inferno', origin='lower')
                    plt.colorbar(label='abs diff')
                    plt.xlabel('Time (samples)'); plt.ylabel('Channel')
                    plt.tight_layout(); plt.savefig(out_pref + '_diff_heatmap.png', dpi=150); plt.close()

                plot_asr_qc(clean_masked, asr_out, fs_new, out_prefix=out_pref)
                print('Saved ASR QC plots')

                # also produce a 5-second before/after plot around the largest change
                diff = asr_diag['diff']
                if asr_diag['n_modified_samples'] > 0:
                    center = int(diff.argmax())
                    half = int(2.5 * fs_new)
                    start = max(0, center - half)
                    end = min(asr_out.shape[0], center + half)
                    t = np.arange(start, end) / fs_new
                    plt.figure(figsize=(10,4))
                    ch = 0
                    plt.plot(t, clean_masked[start:end, ch], color='0.7', label='pre-asr')
                    plt.plot(t, asr_out[start:end, ch], color='C1', label='post-asr')
                    plt.title('ASR before/after (5 s window)')
                    plt.xlabel('Time (s)')
                    plt.ylabel(f'Channel {ch}')
                    plt.legend(); plt.tight_layout(); plt.savefig(out_pref + '_5s.png', dpi=150); plt.close()
                    print('Saved ASR 5s before/after plot')
            # replace clean_masked with ASR output for upstream steps
            clean_masked = asr_out
        except Exception as e:
            print('ASR failed:', e)

    # Save preliminary cleaned file
    np.savez(args.out, eeg_raw=eeg, eeg_clean=clean_masked, fs=fs_new, bad_samples=bad_samples)
    print('Saved cleaned EEG to', args.out)
    if args.qc:
        psd_img, p_before, p_after = plot_qc(eeg, clean_masked, fs_new, out_prefix=Path(args.out).stem + '_qc', notch_freq=args.notch)
        print('Saved QC plots')

        # segmentation and baseline correction (if requested)
        if args.segment:
            print('Segmenting trials...')
            # try to find onsets in MAT if not supplied
            onsets = None
            if args.trial_onsets_file:
                try:
                    import csv
                    with open(args.trial_onsets_file, 'r') as cf:
                        onsets = [float(r[0]) for r in csv.reader(cf) if r]
                except Exception as e:
                    print('Could not read trial onsets file:', e)
            else:
                # try to read from mat file
                try:
                    m = sio.loadmat(str(Path(args.mat)), squeeze_me=True)
                    onsets = find_trial_onsets_in_mat(m)
                except Exception:
                    onsets = None
            try:
                trials, used_onsets = segment_trials(clean_masked, fs_new, onsets=onsets, trial_duration=args.trial_duration, n_trials=args.n_trials)
                print(f'Extracted {trials.shape[0]} trials of length {trials.shape[1]} samples')
                # baseline correction
                # if onsets were provided, compute baseline from pre-onset window; else use start of trial
                if onsets is not None:
                    # compute baseline means per trial from eeg (global variable in scope)
                    baseline_means = []
                    for t0 in used_onsets:
                        s_bas0 = int(round(max(0, (t0 - args.baseline_sec) * fs_new)))
                        s_bas1 = int(round(t0 * fs_new))
                        seg_bas = eeg[s_bas0:s_bas1, :]
                        baseline_means.append(np.nanmean(seg_bas, axis=0))
                    baseline_means = np.vstack(baseline_means)
                    # compute corrected trials by subtracting baseline mean from trial data
                    corrected = trials.copy()
                    for i in range(trials.shape[0]):
                        corrected[i,:,:] = trials[i,:,:] - baseline_means[i,None,:]
                else:
                    corrected, baseline_means = baseline_correct_trials(trials, fs_new, baseline_sec=args.baseline_sec)

                # save trials
                if args.save_trials:
                    np.savez(Path(args.out).with_suffix('').name + '_trials.npz', trials_raw=trials, trials_corrected=corrected, onsets=used_onsets, baseline_means=baseline_means, fs=fs_new)
                    print('Saved trials to', Path(args.out).with_suffix('').name + '_trials.npz')

                # compute band powers
                powers = compute_band_power(corrected, fs_new)

                # compute PSD and save average PSD across trials per channel
                f_psd, psd_avg, psd_all = compute_psd(corrected, fs_new, nperseg=min(1024, corrected.shape[1]))
                psd_fname = Path(args.out).stem + '_psd.npz'
                np.savez(psd_fname, freqs=f_psd, psd=psd_avg, psd_all=psd_all)
                print('Saved PSD arrays to', psd_fname)

                # ERP averaging (mean across trials)
                erp = np.nanmean(corrected, axis=0)  # t x ch
                # save ERP plot (first 4 channels)
                erp_img = Path(args.out).stem + '_erp.png'
                tvec = np.arange(erp.shape[0]) / fs_new
                plt.figure(figsize=(8,4))
                for ch in range(min(4, erp.shape[1])):
                    plt.plot(tvec, erp[:,ch] + ch*1e-5, label=f'ch{ch}')
                plt.xlabel('Time (s)'); plt.ylabel('Amplitude (offset)'); plt.title('ERP (average across trials)'); plt.legend()
                plt.tight_layout(); plt.savefig(erp_img, dpi=150); plt.close()

                # trial-by-trial statistics: compare baseline mean vs post-stim mean (post window args.post_sec)
                post_samples = int(round(args.post_sec * fs_new))
                trial_stats = []
                from scipy.stats import ttest_rel
                for i in range(corrected.shape[0]):
                    post_mean = np.nanmean(corrected[i, :post_samples, :], axis=0).mean()
                    base_mean = np.nanmean(baseline_means[i,:])
                    trial_stats.append({'trial': i, 'onset': used_onsets[i], 'post_mean': float(post_mean), 'baseline_mean': float(base_mean)})
                import pandas as _pd
                df_stats = _pd.DataFrame(trial_stats)
                # paired t-test across trials (post vs baseline)
                tstat, pval = ttest_rel(df_stats['post_mean'], df_stats['baseline_mean'])
                # cohen's d
                diff = df_stats['post_mean'] - df_stats['baseline_mean']
                cohens_d = diff.mean() / (diff.std(ddof=1) + 1e-12)

                # write a short report and plot PSD comparison
                rpt = Path(args.out).stem + '_segmentation_report.md'
                with open(rpt, 'w') as rf:
                    rf.write('# Segmentation report\n')
                    rf.write(f'Trials extracted: {trials.shape[0]}, trial length (s): {trials.shape[1]/fs_new:.2f}\n')
                    rf.write(f'Baseline window (s): {args.baseline_sec}\n')
                    rf.write(f'Post window for stats (s): {args.post_sec}\n')
                    rf.write('Mean band powers (per band, averaged across trials and channels):\n')
                    for name, arr in powers.items():
                        rf.write(f'- {name}: {np.nanmean(arr):.4e}\n')
                    rf.write('\nPer-channel mean band powers (averaged across trials):\n')
                    # for each band, write channel means
                    for name, arr in powers.items():
                        ch_means = np.nanmean(arr, axis=0)
                        rf.write(f'- {name}: ' + ', '.join([f'ch{ch}={val:.4e}' for ch, val in enumerate(ch_means)]) + '\n')
                    rf.write('\nPSD arrays saved to: ' + Path(args.out).stem + '_psd.npz\n')
                    rf.write('\nTrial-level comparison (paired t-test) post vs baseline:\n')
                    rf.write(f'- t = {tstat:.3f}, p = {pval:.3e}, Cohen\'s d = {cohens_d:.3f}\n')
                print('Saved segmentation report:', rpt)

                # save trial stats CSV if requested
                if args.features_csv:
                    import pandas as pd
                    # assemble features per trial
                    feats = []
                    n_ch = corrected.shape[2]
                    for i in range(corrected.shape[0]):
                        row = {'trial': i, 'onset': used_onsets[i], 'post_mean': trial_stats[i]['post_mean'], 'baseline_mean': trial_stats[i]['baseline_mean']}
                        # add band powers averaged across channels and per-channel band powers
                        for name in powers:
                            row[f'band_{name}'] = float(np.nanmean(powers[name][i,:]))
                            for ch in range(n_ch):
                                row[f'band_{name}_ch{ch}'] = float(powers[name][i,ch])
                        # artifact fraction (samples with NaN within trial)
                        row['artifact_frac'] = float(np.isnan(trials[i]).any(axis=1).mean())
                        feats.append(row)
                    df_feats = pd.DataFrame(feats)
                    df_feats.to_csv(args.features_csv, index=False)
                    print('Saved features CSV to', args.features_csv)

                psd_trial_img = plot_baseline_vs_trial_psd(trials, corrected, fs_new, out_prefix=Path(args.out).stem + '_trial')
                print('Saved trial PSD comparison to', psd_trial_img)
            except Exception as e:
                print('Segmentation failed:', e)

        # if requested, create PPT highlighting 50 Hz spike
        if args.ppt and args.notch is not None:
            if not PPTX_AVAILABLE:
                print('PPT requested but python-pptx not installed. Install it to generate PPT.')
            else:
                ppt_file = Path(args.out).stem + '_filtering_summary.pptx'
                note = f"Applied bandpass {args.hp}-{args.lp} Hz and notch {args.notch} Hz. See PSD showing 50 Hz marker."
                try:
                    images = [psd_img, Path(args.out).stem + '_qc_traces.png']
                    # if trial PSD present add
                    if args.segment:
                        images.append(psd_trial_img)
                    make_filtering_ppt(ppt_file, 'Filtering summary', args.notch, p_before or 0.0, p_after or 0.0, images=images, note=note)
                    print('Saved PPT:', ppt_file)
                except Exception as e:
                    print('Could not create PPT:', e)

    # ICA handling
    if args.ica:
        if not SKLEARN_ICA:
            print('ICA requested but scikit-learn is not available. Install scikit-learn to use ICA.')
        else:
            # interpolate NaNs for ICA
            eeg_for_ica = _fill_nans_interpolate(clean_masked)
            n_ch = eeg_for_ica.shape[1]
            n_comp = args.ica_ncomponents or min(n_ch, eeg_for_ica.shape[0])
            print(f'Running ICA with n_components={n_comp} on data shape {eeg_for_ica.shape}')
            S, mixing, mean_, ica = run_ica(eeg_for_ica, n_components=n_comp)
            stats = compute_component_stats(S, fs_new)
            candidates = auto_detect_ica_components(stats)
            report_lines = []
            report_lines.append('# ICA report\n')
            report_lines.append(f'Input shape: {eeg_for_ica.shape}, fs={fs_new}\n')
            report_lines.append('## Component metrics\n')
            report_lines.append('|IC|p2p|var|kurtosis|hf_ratio|lf_ratio|flagged|\n')
            report_lines.append('|--:|--:|--:|--:|--:|--:|:--:|\n')
            for i in range(S.shape[1]):
                flagged = 'YES' if i in candidates else ''
                report_lines.append(f'|{i}|{stats["p2p"][i]:.2f}|{stats["var"][i]:.2e}|{stats["kurtosis"][i]:.2f}|{stats["hf_ratio"][i]:.2f}|{stats["lf_ratio"][i]:.2f}|{flagged}|\n')
            # save report and QC plots
            out_pref = Path(args.out).stem + '_ica'
            with open(out_pref + '_report.md', 'w') as rf:
                rf.writelines('\n'.join(report_lines))
            # produce IC topographies
            try:
                plot_ica_topographies(mixing, out_prefix=out_pref)
            except Exception as e:
                print('Could not produce IC topographies:', e)
            # append justifications for flagged components
            report_lines.append('\n## Justification for flagged ICs\n')
            removed_list = []
            for ic in range(S.shape[1]):
                flag = 'YES' if ic in candidates else 'NO'
                label, just = justify_ica_component(ic, stats, mixing)
                report_lines.append(f'IC {ic}: flagged={flag}; label={label}; {just}\n')
                if ic in candidates:
                    removed_list.append(ic)
            report_lines.append('\n')
            report_lines.append('## Summary of removed components\n')
            if removed_list:
                report_lines.append('Removed ICs: ' + ', '.join(str(x) for x in removed_list) + '\n')
                report_lines.append('For each removed IC, see the justification above identifying the likely artifact type and numeric metrics.\n')
                # save explicit removed components summary
                with open(out_pref + '_removed_components.txt', 'w') as rf2:
                    rf2.write('IC\tlabel\tjustification\n')
                    for ic in removed_list:
                        label, just = justify_ica_component(ic, stats, mixing)
                        rf2.write(f'{ic}\t{label}\t{just}\n')
                print('Saved removed components summary to', out_pref + '_removed_components.txt')
            else:
                report_lines.append('No components were removed.\n')
            # overwrite report including justifications
            with open(out_pref + '_report.md', 'w') as rf:
                rf.writelines('\n'.join(report_lines))
            plot_ica_qc(S, mixing, fs_new, out_prefix=out_pref)
            print('Saved ICA report and QC plots (', out_pref + ')')

            # determine components to remove
            to_remove = []
            if args.ica_auto and candidates:
                if args.ica_auto_remove:
                    to_remove = candidates
                else:
                    print('ICA candidates detected:', candidates, '. Use --ica-auto-remove to remove automatically or --ica-remove to specify.')
            if args.ica_remove:
                try:
                    to_remove = [int(x.strip()) for x in args.ica_remove.split(',') if x.strip()!='']
                except Exception:
                    print('Invalid --ica-remove list; ignoring')
            if to_remove:
                # reconstruct with removed components zeroed
                S2 = S.copy()
                for idx in to_remove:
                    if 0 <= idx < S2.shape[1]:
                        S2[:, idx] = 0.0
                # reconstructed cleaned data
                recon = S2.dot(mixing.T) + mean_
                # keep original NaN mask: set back NaN where original was NaN
                recon_masked = recon.copy()
                recon_masked[bad_samples, :] = np.nan
                np.savez(Path(args.out).with_suffix('').name + '_ica_cleaned.npz', eeg_raw=eeg, eeg_clean=recon_masked, fs=fs_new, bad_samples=bad_samples, ica_removed=to_remove)
                print('Saved ICA-cleaned EEG and list of removed components:', to_remove)
            else:
                print('No ICA components removed.')


# -------------------- Trial segmentation and baseline correction --------------------

def find_trial_onsets_in_mat(mat, subject=0):
    """Search the loaded mat object for fields that look like trial onset times (seconds).
    Returns a list of onset times (seconds) or None if not found."""
    # Heuristic keys
    keys = ['onset','Onset','onsets','Onsets','StimOnsets','stimOnsets','stimulus_onset','Trigger','Triggers','EEGEvents']
    if 'DREAMER' in mat:
        D = mat['DREAMER']
        # try to recurse and find numeric 1D arrays with name matches
        def recurse(obj):
            if isinstance(obj, dict):
                for k,v in obj.items():
                    if any(kk.lower() in k.lower() for kk in keys) and (isinstance(v, (list, tuple, np.ndarray))):
                        arr = np.array(v).ravel()
                        if arr.size > 0 and arr.ndim == 1 and np.issubdtype(arr.dtype, np.number):
                            return arr.tolist()
                    res = recurse(v)
                    if res is not None:
                        return res
            elif hasattr(obj, 'dtype') and getattr(obj.dtype, 'names', None):
                for n in obj.dtype.names:
                    try:
                        v = obj[n]
                    except Exception:
                        continue
                    if any(kk.lower() in n.lower() for kk in keys):
                        arr = np.array(v).ravel()
                        if arr.size > 0 and arr.ndim == 1 and np.issubdtype(arr.dtype, np.number):
                            return arr.tolist()
                    res = recurse(v)
                    if res is not None:
                        return res
            elif isinstance(obj, (list, tuple, np.ndarray)):
                for e in obj:
                    res = recurse(e)
                    if res is not None:
                        return res
            return None
        return recurse(D)
    return None


def segment_trials(eeg, fs, onsets=None, trial_duration=None, n_trials=None):
    """Segment eeg (samples x channels) into trials based on onsets (seconds) and trial_duration (seconds).
    If onsets is None but trial_duration is given, split sequentially with that duration.
    If n_trials is given and trial_duration is None, split recording into n_trials equal segments.
    Returns trials array (n_trials x n_samples x n_ch) and onsets (seconds list).
    """
    X = np.array(eeg, dtype=float)
    n_samples, n_ch = X.shape
    total_sec = n_samples / float(fs)
    if onsets is not None:
        onsets = [float(x) for x in onsets]
        if trial_duration is None:
            raise ValueError('trial_duration required when providing onsets')
        trials = []
        used_onsets = []
        for t0 in onsets:
            s0 = int(round(t0 * fs))
            s1 = s0 + int(round(trial_duration * fs))
            if s0 < 0 or s1 > n_samples:
                continue
            trials.append(X[s0:s1, :])
            used_onsets.append(t0)
        if len(trials) == 0:
            raise RuntimeError('No valid trials extracted from provided onsets')
        return np.stack(trials, axis=0), used_onsets
    # no onsets: try equal splits
    if trial_duration is not None:
        n = int(np.floor(total_sec / trial_duration))
        trials = []
        onsets = []
        for i in range(n):
            s0 = int(round(i * trial_duration * fs))
            s1 = s0 + int(round(trial_duration * fs))
            if s1 > n_samples:
                break
            trials.append(X[s0:s1, :])
            onsets.append(s0 / float(fs))
        return np.stack(trials, axis=0), onsets
    if n_trials is not None:
        n = int(n_trials)
        length = n_samples // n
        trials = []
        onsets = []
        for i in range(n):
            s0 = i * length
            s1 = s0 + length
            trials.append(X[s0:s1, :])
            onsets.append(s0 / float(fs))
        return np.stack(trials, axis=0), onsets
    raise RuntimeError('Insufficient segmentation parameters: provide onsets, trial_duration, or n_trials')


def baseline_correct_trials(trials, fs, baseline_sec=0.5):
    """Subtract mean over baseline_sec before each trial (trials assumed aligned such that baseline precedes trial start).
    If baseline_secs > trial length, uses available samples.
    Returns corrected_trials and baseline_means (n_trials x n_ch)."""
    n_trials, tlen, n_ch = trials.shape
    b_samples = int(round(baseline_sec * fs))
    corrected = np.empty_like(trials)
    baseline_means = np.zeros((n_trials, n_ch))
    for i in range(n_trials):
        bstart = max(0, 0)  # assuming trials already start at the stimulus onset; baseline is first b_samples within trial
        bend = min(tlen, b_samples)
        base = np.nanmean(trials[i, bstart:bend, :], axis=0)
        baseline_means[i, :] = base
        corrected[i, :, :] = trials[i, :, :] - base[None, :]
    return corrected, baseline_means


def _fill_nan_1d(x):
    """Linearly interpolate NaNs in 1D array. Returns filled array and fraction_valid."""
    x = np.array(x, dtype=float)
    n = x.size
    mask = np.isnan(x)
    valid = ~mask
    if valid.sum() == 0:
        return x, 0.0
    if valid.sum() == n:
        return x, 1.0
    # interpolate
    idx = np.arange(n)
    x_fill = x.copy()
    x_fill[mask] = np.interp(idx[mask], idx[valid], x[valid])
    frac_valid = float(valid.sum()) / n
    return x_fill, frac_valid


def compute_band_power(trials, fs, bands=None, min_frac_valid=0.5):
    """Compute mean band power for each trial and channel. Bands is list of (name,low,high).
    Handles NaNs by interpolating if fraction of valid samples >= min_frac_valid, else returns NaN for that channel/trial.
    """
    if bands is None:
        bands = [('delta', 0.5, 4), ('theta',4,8), ('alpha',8,13), ('beta',13,30)]
    n_trials, tlen, n_ch = trials.shape
    powers = {name: np.full((n_trials, n_ch), np.nan) for name,_,_ in bands}
    for i in range(n_trials):
        for ch in range(n_ch):
            sig = trials[i,:,ch]
            if np.isnan(sig).any():
                sig_f, frac = _fill_nan_1d(sig)
                if frac < min_frac_valid:
                    # leave NaN for all bands
                    continue
            else:
                sig_f = sig
            try:
                f, P = welch(sig_f, fs=fs, nperseg=min(1024, tlen))
            except Exception:
                continue
            for name, lo, hi in bands:
                mask = (f >= lo) & (f <= hi)
                powers[name][i,ch] = P[mask].mean() if mask.any() else np.nan
    return powers


def compute_psd(trials, fs, nperseg=None, average_across_trials=True, min_frac_valid=0.5):
    """Compute PSD using Welch for each trial and channel.
    Handles NaNs by interpolating short gaps; if fraction of valid samples < min_frac_valid, PSD for that trial/channel is NaN.
    Returns (f, psd_avg, psd_all):
      - f: frequency vector (n_freqs,)
      - psd_avg: average PSD across trials per channel (n_freqs x n_ch) or None if not averaged
      - psd_all: PSD for all trials (n_trials x n_freqs x n_ch)
    """
    n_trials, tlen, n_ch = trials.shape
    nperseg = nperseg or min(1024, tlen)
    all_psd = []
    f = None
    for i in range(n_trials):
        ch_psds = []
        for ch in range(n_ch):
            sig = trials[i,:,ch]
            if np.isnan(sig).any():
                sig_f, frac = _fill_nan_1d(sig)
                if frac < min_frac_valid:
                    # produce NaNs for this PSD
                    if f is None:
                        # compute a reference f using zeros
                        f, P0 = welch(np.zeros(tlen), fs=fs, nperseg=nperseg)
                    ch_psds.append(np.full_like(P0, np.nan))
                    continue
            else:
                sig_f = sig
            try:
                f, P = welch(sig_f, fs=fs, nperseg=nperseg)
            except Exception:
                if f is None:
                    f, P = welch(np.zeros(tlen), fs=fs, nperseg=nperseg)
                ch_psds.append(np.full_like(P, np.nan))
                continue
            ch_psds.append(P)
        ch_psds = np.stack(ch_psds, axis=-1)  # n_freqs x n_ch
        all_psd.append(ch_psds)
    all_psd = np.stack(all_psd, axis=0)  # n_trials x n_freqs x n_ch
    psd_avg = np.nanmean(all_psd, axis=0) if average_across_trials else None
    return f, psd_avg, all_psd


def plot_baseline_vs_trial_psd(trials_raw, trials_corr, fs, out_prefix='trial_psd'):
    """Plot PSD average across trials (raw vs baseline-corrected) and save."""
    # average across trials then across channels
    t, ch = trials_raw.shape[1], trials_raw.shape[2]
    # compute mean PSD
    f1, P1 = welch(trials_raw.reshape(-1, ch)[:,0], fs=fs, nperseg=min(1024, t))  # use channel 0 as example
    # compute avg across trials and channels
    f, Praw = welch(trials_raw.reshape(-1, ch).mean(axis=1), fs=fs, nperseg=min(1024, t))
    f, Pcorr = welch(trials_corr.reshape(-1, ch).mean(axis=1), fs=fs, nperseg=min(1024, t))
    plt.figure(figsize=(8,5))
    plt.semilogy(f, Praw, label='raw trials (avg)')
    plt.semilogy(f, Pcorr, label='baseline-corrected (avg)')
    plt.xlim(0, fs/2)
    plt.xlabel('Hz'); plt.ylabel('PSD'); plt.legend()
    plt.tight_layout(); fname = out_prefix + '_baseline_vs_trial_psd.png'; plt.savefig(fname, dpi=150); plt.close()
    return fname


if __name__ == '__main__':
    main()
