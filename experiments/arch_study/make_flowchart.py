"""Pipeline diagram and plain-language results. Writes to ../../figures:
pipeline_en.png       training and testing pipeline, for the report and slides
plain_results_en.png  results as points won, losing episodes and bad episodes"""
import glob, os, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
os.chdir(os.path.dirname(os.path.abspath(__file__))); OUT = '../../figures/'
plt.rcParams['font.sans-serif'] = ['Microsoft JhengHei', 'Noto Sans CJK TC', 'PingFang TC', 'DejaVu Sans']; plt.rcParams['axes.unicode_minus'] = False
INK, INK2, LINE = '#191919', '#5c5c5c', '#8a8a8a'
X, W, H = (3, 36, 69, 102), 27, 15.5
# key: column, y, title, text
BOX = {
 1: (0, 51, '1  Simulated market', 'Random traders,\norder-flow traders and\none large trader ("whale")'),
 2: (1, 51, '2  Observation', '41 numbers: order book,\nprice drift, order flow,\ninventory'),
 3: (2, 51, '3  Policy network', 'MLP, GRU or Transformer'),
 4: (3, 51, '4  Quotes', 'Up to 10 lots per side: limit\norders at 5 prices, a market\norder, or no order'),
 5: (0, 26.5, '5  Reward', 'Change in profit and loss,\nwith an optional inventory\npenalty'),
 6: (2, 26.5, '6  PPO training', 'About 20,000 to 26,000\nepisodes per model'),
 7: (0, 3, '7  Evaluation', '6 training seeds per setup,\nabout 2,000 or more new\nepisodes per seed'),
 8: (1, 3, '8  Stress test', 'The whale stops, reverses\nor trades faster'),
 9: (2, 3, '9  Results', 'Average profit, losing\nepisodes, worst episodes'),
}
def flow(file):
    f, ax = plt.subplots(figsize=(13.2, 8.3), dpi=170); ax.set_xlim(0, 132); ax.set_ylim(0, 83); ax.axis('off')
    def arrow(pts, lab=None, at=None, ha='center'):
        for a, b in zip(pts[:-2], pts[1:-1]): ax.plot(*zip(a, b), color=LINE, lw=1.6, solid_capstyle='round', zorder=1)
        ax.annotate('', pts[-1], pts[-2], arrowprops=dict(arrowstyle='-|>', color=LINE, lw=1.6, shrinkA=0, shrinkB=0, mutation_scale=14), zorder=1)
        if lab: ax.text(*at, lab, ha=ha, va='center', fontsize=9.5, color=INK2, linespacing=1.4, bbox=dict(fc='white', ec='none', pad=1.5), zorder=2)
    for y, h in ((49, 32.5), (24.5, 19.5), (1, 19.5)):
        ax.add_patch(FancyBboxPatch((1, y), 130 if y > 40 else 97, h, boxstyle='round,pad=0,rounding_size=1.2', fc='#f7f7f5', ec='none', zorder=0))
    ax.text(2.6, 79.3, 'One episode', fontsize=11, color=INK2, weight='bold', va='center')
    c = lambda k: X[BOX[k][0]] + W / 2
    for a, b in ((1, 2), (2, 3), (3, 4), (7, 8), (8, 9)): arrow([(X[BOX[a][0]] + W, BOX[a][1] + H / 2), (X[BOX[b][0]], BOX[b][1] + H / 2)])
    arrow([(X[0] + W, 26.5 + H / 2), (X[2], 26.5 + H / 2)], 'reward at each step', (49.5, 26.5 + H / 2))
    arrow([(c(4), 51 + H), (c(4), 74.5), (c(1), 74.5), (c(1), 51 + H)])
    arrow([(c(1), 51), (c(1), 26.5 + H)], 'fills, profit and loss', (c(1), 46.5))
    arrow([(c(6), 26.5 + H), (c(6), 51)], 'update the network', (c(6), 46.5))
    arrow([(c(6), 26.5), (c(6), 22.4), (c(7), 22.4), (c(7), 3 + H)], 'trained policy', (49.5, 22.4))
    ax.text(66, 74.5, 'The market runs for 15 time units, then the agent quotes again (10 decisions per episode)', ha='center', va='center', fontsize=10, color=INK2, bbox=dict(fc='#f7f7f5', ec='none', pad=3), zorder=2)
    for col, y, title, text in BOX.values():
        x = X[col]; ax.add_patch(FancyBboxPatch((x, y), W, H, boxstyle='round,pad=0,rounding_size=1', fc='white', ec='#5b7da6', lw=1.4, zorder=3))
        ax.text(x + 1.4, y + H - 2.5, title, fontsize=11, weight='bold', color=INK, va='center', zorder=4)
        ax.text(x + 1.4, y + H - 4.8, text, fontsize=10.5, color=INK2, va='top', linespacing=1.4, zorder=4)
    f.canvas.draw(); boxes = [q.get_window_extent() for q in ax.patches]            # no text may cross the edge of its box
    for t in ax.texts:
        b = t.get_window_extent(); cx, cy = (b.x0 + b.x1) / 2, (b.y0 + b.y1) / 2
        for q in boxes: assert not (q.x0 < cx < q.x1 and q.y0 < cy < q.y1) or (b.x0 >= q.x0 and b.x1 <= q.x1 and b.y0 >= q.y0 and b.y1 <= q.y1), t.get_text()
    f.savefig(OUT + file, bbox_inches='tight', pad_inches=.12, facecolor='white')
    plt.close(f)

def runs(pre, tag):
    R = []
    for p in sorted(glob.glob(f'out/{pre}_s*.npz')):
        if p.endswith(('_w.npz', '_ckpt.npz')): continue
        z = np.load(p); R += [z['ret'][i] * 20 for i, r in enumerate(z['runs']) if r.split('|')[0] == tag]
    assert len(R) == 6, (pre, tag, len(R)); return R
def plain(file):
    rows = [('MLP', runs('mix_mix', 'MLP')), ('Temporal Transformer', runs('mix_mix', 'TempT')), ('GRU', runs('mix_mix', 'GRU')), ('GRU + direction prediction\n+ inventory penalty', runs('bel_mix', 'GRU:fix:0.15'))]
    M = [('Average profit per episode\n(points, higher is better)', lambda r: r.mean(), '{:.0f}'), ('Losing episodes out of 100\n(fewer is better)', lambda r: 100 * (r < 0).mean(), '{:.1f}'), ('Average loss in the worst 5%\n(points, smaller is better)', lambda r: -r[r <= np.quantile(r, .05)].mean(), '{:.0f}')]
    f, axs = plt.subplots(1, 3, figsize=(11, 3.7), dpi=180, sharey=True)
    for ax, (title, fn, fmt) in zip(axs, M):
        v = [np.mean([fn(r) for r in rs]) for _, rs in rows]; y = np.arange(len(rows))[::-1]
        ax.barh(y, v, .52, color=['#b9c3cf'] * 3 + ['#257de0'])
        for a, b in zip(y, v): ax.text(b + max(v) * .025, a, fmt.format(b), va='center', fontsize=11, color=INK, weight='bold')
        ax.set_title(title, fontsize=10.5, color=INK, loc='left', linespacing=1.5); ax.set_xlim(0, max(v) * 1.18); ax.set_xticks([]); ax.tick_params(length=0)
        ax.set_yticks(y, [r[0] for r in rows], fontsize=10.5, color=INK)
        for s in ('top', 'right', 'bottom'): ax.spines[s].set_visible(False)
        ax.spines['left'].set_color('#c2c2c2'); print(title.split('\n')[0], np.round(v, 2))
    f.text(.012, .015, '1 point = 1 lot gaining 1 price tick, after fees. Mixed market, average of 6 training seeds per row; the last row uses a different set of seeds.', fontsize=8.5, color=INK2)
    f.tight_layout(rect=(0, .06, 1, 1), w_pad=2.2); f.savefig(OUT + file, facecolor='white'); plt.close(f)
if __name__ == '__main__':
    flow('pipeline_en.png'); plain('plain_results_en.png')
