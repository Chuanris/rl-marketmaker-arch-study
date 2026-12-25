"""Pipeline flowchart and plain-language results. Writes to ../../figures:
pipeline_review_zh.png  current pipeline, each step marked change / small change / keep
pipeline_en.png         the same pipeline without the review marks, for the report and slides
plain_results_zh.png, plain_results_en.png  results as points won, losing episodes and bad episodes"""
import glob, os, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
os.chdir(os.path.dirname(os.path.abspath(__file__))); OUT = '../../figures/'
plt.rcParams['font.sans-serif'] = ['Microsoft JhengHei', 'Noto Sans CJK TC', 'PingFang TC', 'DejaVu Sans']; plt.rcParams['axes.unicode_minus'] = False
INK, INK2, LINE = '#191919', '#5c5c5c', '#8a8a8a'
ST = {'change': ('要改', '#b3261e', '#fdeceA'), 'small': ('小改', '#8a5a00', '#fff4dc'), 'keep': ('不用改', '#2f6b3a', '#eaf5ec'), 'hold': ('先不改', '#2f6b3a', '#eaf5ec'), 'done': ('這次已改', '#1d5fa8', '#e8f1fb')}
X, W, H = (3, 36, 69, 102), 27, 15.5
# key: column, y, status, (zh title, now, comment), (en title, now)
BOX = {
 1: (0, 51, 'change', ('① 模擬市場', '隨機交易者、看盤交易者、大戶', '隨機交易者的買賣沒有連續性，\n真實市場會連續同向'), ('1  Simulated market', 'Random traders,\norder-flow traders and\none large trader ("whale")')),
 2: (1, 51, 'small', ('② 模型看到的資訊', '41 個數字：盤面、漂移、\n訂單流、庫存', '加一個「大戶是否停手或反向」\n的訊號'), ('2  Observation', '41 numbers: order book,\nprice drift, order flow,\ninventory')),
 3: (2, 51, 'hold', ('③ 模型', 'MLP、GRU、Transformer', '換架構的進步，\n小於把訓練量加倍'), ('3  Policy network', 'MLP, GRU or Transformer')),
 4: (3, 51, 'keep', ('④ 掛單', '買賣各 10 手，分到 5 個價位、\n市價單或不掛', '最接近的論文也用這種動作'), ('4  Quotes', 'Up to 10 lots per side: limit\norders at 5 prices, a market\norder, or no order')),
 6: (0, 26.5, 'keep', ('⑥ 獎勵', '損益變化，減去庫存懲罰', '固定懲罰 0.15 加方向預測，\n最差情況少虧 41%'), ('5  Reward', 'Change in profit and loss,\nwith an optional inventory\npenalty')),
 7: (2, 26.5, 'change', ('⑦ PPO 訓練', '每個模型約 2 萬到 2.6 萬回合', '最接近的論文用 102 萬回合，\n是我們的 40 到 50 倍'), ('6  PPO training', 'About 20,000 to 26,000\nepisodes per model')),
 8: (0, 3, 'keep', ('⑧ 評估', '6 個 seed，各約 2,000 個\n以上的新回合', '比較方式可靠，保留'), ('7  Evaluation', '6 training seeds per setup,\nabout 2,000 or more new\nepisodes per seed')),
 9: (1, 3, 'keep', ('⑨ 壓力測試', '大戶停手、反向、加速', '最大的弱點就是這裡找到的'), ('8  Stress test', 'The whale stops, reverses\nor trades faster')),
 10: (2, 3, 'done', ('⑩ 呈現結果', '平均報酬 1.29、CVaR -0.36', '改成「每回合賺 26 點，\n100 次約虧 4 次」'), ('9  Results', 'Average profit, losing\nepisodes, worst episodes')),
}
def flow(lang, review, files):
    f, ax = plt.subplots(figsize=(13.2, 8.3), dpi=170); ax.set_xlim(0, 132); ax.set_ylim(0, 83); ax.axis('off')
    zh = lang == 'zh'
    def arrow(pts, lab=None, at=None, ha='center'):
        for a, b in zip(pts[:-2], pts[1:-1]): ax.plot(*zip(a, b), color=LINE, lw=1.6, solid_capstyle='round', zorder=1)
        ax.annotate('', pts[-1], pts[-2], arrowprops=dict(arrowstyle='-|>', color=LINE, lw=1.6, shrinkA=0, shrinkB=0, mutation_scale=14), zorder=1)
        if lab: ax.text(*at, lab, ha=ha, va='center', fontsize=9.5, color=INK2, linespacing=1.4, bbox=dict(fc='white', ec='none', pad=1.5), zorder=2)
    for y, h, lab in ((49, 32.5, ('一個回合', 'One episode')), (24.5, 19.5, ('訓練', 'Training')), (1, 19.5, ('檢查與呈現', 'Testing and reporting'))):
        ax.add_patch(FancyBboxPatch((1, y), 130 if y > 40 else 97, h, boxstyle='round,pad=0,rounding_size=1.2', fc='#f7f7f5', ec='none', zorder=0))
    ax.text(2.6, 79.3, '一個回合' if zh else 'One episode', fontsize=11, color=INK2, weight='bold', va='center')
    c = lambda k: X[BOX[k][0]] + W / 2
    for a, b in ((1, 2), (2, 3), (3, 4), (8, 9), (9, 10)): arrow([(X[BOX[a][0]] + W, BOX[a][1] + H / 2), (X[BOX[b][0]], BOX[b][1] + H / 2)])
    arrow([(X[0] + W, 26.5 + H / 2), (X[2], 26.5 + H / 2)], '每一步的獎勵' if zh else 'reward at each step', (49.5, 26.5 + H / 2))
    arrow([(c(4), 51 + H), (c(4), 74.5), (c(1), 74.5), (c(1), 51 + H)])
    arrow([(c(1), 51), (c(1), 26.5 + H)], '成交與損益' if zh else 'fills, profit and loss', (c(1), 46.5))
    arrow([(c(7), 26.5 + H), (c(7), 51)], '更新模型' if zh else 'update the network', (c(7), 46.5))
    arrow([(c(7), 26.5), (c(7), 22.4), (c(8), 22.4), (c(8), 3 + H)], '訓練好的模型' if zh else 'trained policy', (49.5, 22.4))
    def chip(x, y, s):
        t, col, bg = ST[s]; ax.text(x, y, t, ha='right', va='center', fontsize=9.5, weight='bold', color='white', bbox=dict(boxstyle='round,pad=.32', fc=col, ec='none'), zorder=4)
    loop = '⑤ 決策節奏：每 15 個時間單位重新掛單，一回合只有 10 次' if review else ('每 15 個時間單位重新掛單，共 10 次' if zh else 'The market runs for 15 time units, then the agent quotes again (10 decisions per episode)')
    if review:
        _, col, bg = ST['change']; ax.add_patch(FancyBboxPatch((30, 70.6), 72, 7.8, boxstyle='round,pad=0,rounding_size=1', fc=bg, ec=col, lw=1.4, zorder=2))
        ax.text(31.8, 76, loop, fontsize=10.5, weight='bold', color=INK, va='center', zorder=3); ax.text(31.8, 72.7, '太短：會記憶的模型沒有多少歷史可看，大戶反向後也來不及調整', fontsize=9.5, color=col, va='center', zorder=3); chip(100.6, 76, 'change')
    else: ax.text(66, 74.5, loop, ha='center', va='center', fontsize=10, color=INK2, bbox=dict(fc='#f7f7f5', ec='none', pad=3), zorder=2)
    for k, (col_i, y, s, z, e) in BOX.items():
        x = X[col_i]; col, bg = (ST[s][1], ST[s][2]) if review else ('#5b7da6', 'white')
        ax.add_patch(FancyBboxPatch((x, y), W, H, boxstyle='round,pad=0,rounding_size=1', fc=bg, ec=col, lw=1.4, zorder=3))
        t = z if zh else e
        ax.text(x + 1.4, y + H - 2.5, t[0], fontsize=11.5 if zh else 11, weight='bold', color=INK, va='center', zorder=4)
        ax.text(x + 1.4, y + H - 4.8, t[1], fontsize=9 if review else 10.5, color=INK2, va='top', linespacing=1.4, zorder=4)
        if review: chip(x + W - 1.4, y + H - 2.5, s); ax.text(x + 1.4, y + 1.1, z[2], fontsize=9, color=col, va='bottom', linespacing=1.4, zorder=4)
    if review:
        ax.text(102, 41, '先後順序', fontsize=12, weight='bold', color=INK)
        for i, (a, b) in enumerate((('1  加大批次與訓練量 ⑦', '後期每批幾乎只剩雜訊'), ('2  加停手與反向訊號 ②', '針對目前最大的虧損來源'), ('3  拉長回合 ⑤', 'Transformer 才有公平的機會'), ('4  改良模擬市場 ①', '工程最大，最後做'))):
            ax.text(102, 36.4 - i * 7, a, fontsize=10.5, weight='bold', color=INK); ax.text(104, 33.6 - i * 7, b, fontsize=9.5, color=INK2)
    f.canvas.draw(); boxes = [q.get_window_extent() for q in ax.patches]            # no text may cross the edge of its box
    for t in ax.texts:
        b = t.get_window_extent(); cx, cy = (b.x0 + b.x1) / 2, (b.y0 + b.y1) / 2
        for q in boxes: assert not (q.x0 < cx < q.x1 and q.y0 < cy < q.y1) or (b.x0 >= q.x0 and b.x1 <= q.x1 and b.y0 >= q.y0 and b.y1 <= q.y1), t.get_text()
    for p in files: f.savefig(OUT + p, bbox_inches='tight', pad_inches=.12, facecolor='white')
    plt.close(f)

def runs(pre, tag):
    R = []
    for p in sorted(glob.glob(f'out/{pre}_s*.npz')):
        if p.endswith(('_w.npz', '_ckpt.npz')): continue
        z = np.load(p); R += [z['ret'][i] * 20 for i, r in enumerate(z['runs']) if r.split('|')[0] == tag]
    assert len(R) == 6, (pre, tag, len(R)); return R
def plain(lang, file):
    zh = lang == 'zh'
    rows = [('MLP', runs('mix_mix', 'MLP')), ('Transformer（看歷史）' if zh else 'Temporal Transformer', runs('mix_mix', 'TempT')), ('GRU', runs('mix_mix', 'GRU')), ('GRU＋方向預測＋庫存懲罰' if zh else 'GRU + direction prediction\n+ inventory penalty', runs('bel_mix', 'GRU:fix:0.15'))]
    M = [('平均每回合賺幾點\n越高越好', 'Average profit per episode\n(points, higher is better)', lambda r: r.mean(), '{:.0f}'), ('100 回合中虧幾次\n越少越好', 'Losing episodes out of 100\n(fewer is better)', lambda r: 100 * (r < 0).mean(), '{:.1f}'), ('最差的 5% 回合平均虧幾點\n越少越好', 'Average loss in the worst 5%\n(points, smaller is better)', lambda r: -r[r <= np.quantile(r, .05)].mean(), '{:.0f}')]
    f, axs = plt.subplots(1, 3, figsize=(11, 3.7), dpi=180, sharey=True)
    for ax, (tz, te, fn, fmt) in zip(axs, M):
        v = [np.mean([fn(r) for r in rs]) for _, rs in rows]; y = np.arange(len(rows))[::-1]
        ax.barh(y, v, .52, color=['#b9c3cf'] * 3 + ['#257de0'])
        for a, b in zip(y, v): ax.text(b + max(v) * .025, a, fmt.format(b), va='center', fontsize=11, color=INK, weight='bold')
        ax.set_title(tz if zh else te, fontsize=10.5, color=INK, loc='left', linespacing=1.5); ax.set_xlim(0, max(v) * 1.18); ax.set_xticks([]); ax.tick_params(length=0)
        ax.set_yticks(y, [r[0] for r in rows], fontsize=10.5, color=INK)
        for s in ('top', 'right', 'bottom'): ax.spines[s].set_visible(False)
        ax.spines['left'].set_color('#c2c2c2'); print(lang, te.split('\n')[0], np.round(v, 2))
    f.text(.012, .015, '1 點 = 1 手賺 1 個最小價格單位，已含手續費。混合市場，每列 6 個 seed 的平均；最後一列是另一批 seed。' if zh else '1 point = 1 lot gaining 1 price tick, after fees. Mixed market, average of 6 training seeds per row; the last row uses a different set of seeds.', fontsize=8.5, color=INK2)
    f.tight_layout(rect=(0, .06, 1, 1), w_pad=2.2); f.savefig(OUT + file, facecolor='white'); plt.close(f)
if __name__ == '__main__':
    flow('zh', True, ['pipeline_review_zh.png']); flow('en', False, ['pipeline_en.png']); plain('zh', 'plain_results_zh.png'); plain('en', 'plain_results_en.png')
