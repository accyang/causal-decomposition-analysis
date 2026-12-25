# -*- coding: utf-8 -*-
"""Figures.

plot_pairedimfs            the paired IMFs of two series, panel by panel - the
                           Python counterpart of plot_pairedimfs.m
plot_causal_decomposition  the two series, the IMF that carries the effect,
                           and the stacked relative-strength bars with the
                           0.5 line - the kind of summary figure the paper
                           draws for each example

Series 1 is blue, series 2 is red, as in the paper."""
import numpy as np
from . import _engine as E


def plot_causal_decomposition(s1, s2, rnoise, nensemble, imf=None, t=None,
                              labels=('series 1', 'series 2'), cm=None, ax=None,
                              title=None):
    """Returns (figure, causal matrix). imf: which IMF to draw (1-based);
    default = the one with the largest |rel - 0.5|."""
    import matplotlib.pyplot as plt
    s1 = np.asarray(s1, float).ravel(); s2 = np.asarray(s2, float).ravel()
    if cm is None:
        cm = E.causal_decomposition(s1, s2, rnoise, nensemble)
    n = len(s1)
    t = np.arange(1, n + 1) if t is None else np.asarray(t).ravel()
    a = E._normalise(s1); b = E._normalise(s2)
    ne = nensemble if rnoise > 0 else 1
    i1 = E.eemd(a, rnoise, ne).T; i2 = E.eemd(b, rnoise, ne).T
    k = int(np.argmax(np.abs(cm[:, 0] - 0.5))) if imf is None else int(imf) - 1

    fig, axes = plt.subplots(3, 1, figsize=(6.5, 8.5), gridspec_kw=dict(height_ratios=[1.1, 1, 1.3]))
    axes[0].plot(t, s1, 'b', lw=2, label=labels[0]); axes[0].plot(t, s2, 'r', lw=2, label=labels[1])
    axes[0].set_ylabel('data'); axes[0].legend(loc='upper right', frameon=False)
    axes[1].plot(t, i1[:, k], 'b', lw=2); axes[1].plot(t, i2[:, k], 'r', lw=2)
    axes[1].set_ylabel(f'IMF {k + 1}'); axes[1].axhline(0, color='k', lw=0.5)
    m = cm.shape[0]
    x = np.arange(1, m + 1)
    axes[2].bar(x, cm[:, 0], 0.5, color='b'); axes[2].bar(x, cm[:, 1], 0.5, bottom=cm[:, 0], color='r')
    axes[2].axhline(0.5, color='k', ls='--', lw=1.5); axes[2].set_xlim(0, m + 1); axes[2].set_ylim(0, 1)
    axes[2].set_xticks(x); axes[2].set_xlabel('IMF'); axes[2].set_ylabel('relative causal strength')
    axes[2].text(0.02, 0.93, f'blue: {labels[0]} -> {labels[1]}', transform=axes[2].transAxes, fontsize=8)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return fig, cm


def plot_pairedimfs(t, s1, s2, rnoise, nensemble, imfindex=None):
    """plot_pairedimfs.m: the two normalised series on top, then one panel per
    IMF with series 1 in blue and series 2 in red; the last component is
    labelled 'Trend'. imfindex: 1-based list of components to draw (default
    all). Returns the figure. The top and trend panels always contain the
    data (the MATLAB function scales the minimum by 0.8, which cuts off a
    negative minimum).

        d = causaldecomp.load_ecosystem_data()
        plot_pairedimfs(d['time_DIDIPARA'], d['DIDI'], d['PARA'], 0.35, 1000)
    """
    import matplotlib.pyplot as plt
    t = np.asarray(t, float).ravel()
    a = E._normalise(s1); b = E._normalise(s2)
    ne = nensemble if rnoise > 0 else 1
    c1 = E.eemd(a, rnoise, ne).T; c2 = E.eemd(b, rnoise, ne).T
    if rnoise <= 0:                       # as the MATLAB function does without noise
        c1 = c1[:, 1:]; c2 = c2[:, 1:]
    k = c1.shape[1]
    idx = list(range(1, k + 1)) if imfindex is None or len(imfindex) == 0 else [int(i) for i in imfindex]
    t1, t2 = min(t[0], t[-1]), max(t[0], t[-1])
    fig, axes = plt.subplots(len(idx) + 1, 1, figsize=(7, 1.5 * (len(idx) + 1)), sharex=True, squeeze=False)
    axes = axes[:, 0]
    axes[0].plot(t, a, 'b', lw=2); axes[0].plot(t, b, 'r', lw=2)
    axes[0].set_xlim(t1, t2)
    lo, hi = min(a.min(), b.min()), max(a.max(), b.max())
    axes[0].set_ylim(lo - 0.1 * (hi - lo), hi + 0.1 * (hi - lo))
    axes[0].set_ylabel('Normalized Unit')
    for ax, j in zip(axes[1:], idx):
        y1, y2 = c1[:, j - 1], c2[:, j - 1]
        ax.plot(t, y1, 'b', lw=2); ax.plot(t, y2, 'r', lw=2)
        if j == k:
            lo, hi = min(y1.min(), y2.min()), max(y1.max(), y2.max())
            ax.set_ylim(lo - 0.1 * (hi - lo), hi + 0.1 * (hi - lo))
            ax.set_ylabel('Trend')
        else:
            m = max(abs(y1).max(), abs(y2).max()) * 1.2
            ax.set_ylim(-m, m)
            ax.set_ylabel(f'IMF {j}')
    fig.tight_layout()
    return fig
