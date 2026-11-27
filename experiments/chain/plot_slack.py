"""Plot nominal input room from the measured and indirect controller tubes."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

def plot():
    from run_chain import ROOT as directory
    curves = [('post', 'Close after', '#233b65', '--'),
              ('pre', 'Close first', '#123c9e', '-'), ('fit', 'Fitted', '#7687ae', ':'),
              ('indirect', 'Indirect', '#427c9d', '-.')]
    plt.rcParams.update({'font.size': 7.4, 'font.family': 'DejaVu Sans',
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'pdf.fonttype': 42})
    fig, axes = plt.subplots(2, 1, figsize=(3.45, 2.82), sharex=True, sharey=True)
    with np.load(directory/'geometry.npz') as data:
        for ax, (key, rho) in zip(axes, [('0_0', '0'), ('0_85', '0.85')]):
            for method, label, color, style in curves:
                margin = data[f'{method}_{key}_input']
                slack = 1.8 - np.r_[0., np.max(margin[:39], axis=1)]
                ax.plot(np.arange(40), slack, label=label, color=color, ls=style, lw=1.35)
            ax.axhline(0, lw=.65, color='#87909b')
            ax.set_yticks([0., .8, 1.6])
            ax.set_xlim([0,39]); ax.set_ylim([-.22,1.9])
            ax.text(.98, .98, rf'$\rho={rho}$', transform=ax.transAxes, va='top',ha='right')
    axes[1].set_xlabel('Prediction step')
    axes[1].set_xticks([0,10,20,30,39])
    fig.supylabel('Available nominal input', x=.027, fontsize=8)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=4, loc='upper center', fontsize=7,
               frameon=False, handlelength=1.6, columnspacing=1.0)
    fig.subplots_adjust(left=.16,right=.98,top=.86,bottom=.16,hspace=.16)
    fig.savefig(directory/'input_slack.pdf')
    plt.close(fig)

if __name__ == '__main__':
    plot()
