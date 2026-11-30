"""UTR复现项目的公共函数。

2-因子构建.ipynb、3-因子评估.ipynb 通过 `from utr_tools import ...` 调用。
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# 一、因子构建（来自 2-因子构建.ipynb）
# ============================================================

#中性化函数
def neutralize_one_day(y, x):
    b, a = np.polyfit(x, y, 1)          # 一元线性回归 y = a + b·x，返回 [斜率, 截距]
    return y - (a + b * x)              # 残差 = 实际值 − 回归预测值


#定义在截面上计算UTR的函数
#s: 一个调仓日、池内股票的STR；t: 同一批股票的Turn20。两者index都是 ts_code
def utr_one_day(s, t):
    score1 = s.rank()                       #STR从小到大：1..N
    stable = score1 <= len(s) / 2           #前一半 = 量稳组 返回的是一个布尔值series
    score2 = pd.concat([t[stable].rank(ascending=False),    #量稳组：换手大，分小
                        t[~stable].rank(ascending=True)])   #量不稳组：换手小，分小
    return score1 + score2                  #按index对齐相加


# ============================================================
# 二、IC（来自 3-因子评估.ipynb）
# ============================================================

def ic_summary(ic):
    """输入是每期IC表（行是日期，列是因子），t值 = ICIR×√期数"""
    m, s, n = ic.mean(), ic.std(), ic.count()
    return pd.DataFrame({
        'IC均值': m,
        'IC标准差': s,
        'ICIR': m/s,
        '年化ICIR': (m/s)*np.sqrt(12),
        't值': (m/s)*np.sqrt(n),
        'IC<0占比': (ic<0).mean(),
        '期数': n,
    }).round(3)


# ============================================================
# 三、分组与绩效（来自 3-因子评估.ipynb）
# ============================================================

#定义按因子分组、同时计算分组收益和多空收益的函数
def group_ret(d, col, n=10):
    """因子越小越好，G1是多头；返回的行是142个调仓日，列是1...10组、pool、LS、L_ex、S_ex"""
    d = d.copy()
    d['group'] = d.groupby('trade_date')[col].transform(
        lambda s: pd.qcut(s.rank(method='first'), n, labels=False) + 1)
    gret = d.groupby(['trade_date', 'group'])['ret_next'].mean().unstack()
    gret['pool'] = d.groupby('trade_date')['ret_next'].mean()
    gret['LS'] = gret[1] - gret[n]
    gret['L_ex'] = gret[1] - gret['pool']
    gret['S_ex'] = gret['pool'] - gret[n]
    return gret


#策略的表现总结函数
def perf_m(r):
    """输入和输出都是series"""
    """输入是月度收益序列（年化用12，只适用于月度数据）；输出5个指标。"""
    nav = (1 + r).cumprod()
    return pd.Series({
        '年化': nav.iloc[-1] ** (12 / len(r)) - 1,
        '年化波动': r.std() * np.sqrt(12),
        'IR': r.mean() / r.std() * np.sqrt(12),
        '最大回撤': (nav / nav.cummax() - 1).min(),
        '月胜率': (r > 0).mean(),
    })


#函数：三个因子的多空/多头/空头收益，分三个时间段
def fac_perf(fac_groups, period, strategy):
    """给定一个时间切片，返回每个因子多空/多头/空头收益的绩效表（5行×因子个数的列）"""
    cols = {}
    for key in fac_groups:                      # key是因子名
        x = fac_groups[key].loc[period, strategy]      # 这个因子在这段时间的月度多空/多头/空头收益
        cols[key] = perf_m(x)              # 每个因子都用perf_m()测5个指标
    return pd.DataFrame(cols).round(3)


def plot_nav(fac_groups, strategy, title):
    fig, ax = plt.subplots(figsize=(10, 4))
    for key in fac_groups:
        r = fac_groups[key][strategy].copy()
        r.index = r.index + pd.offsets.MonthEnd(1)   #收益发生的月份，因子日期+1一个月
        nav = (1 + r).cumprod()
        ax.plot(nav.index, nav, label=key)
    ax.axvline(pd.Timestamp('2021-07-31'), color='gray', linestyle='--', label='样本外开始')
    ax.set_yscale('log')
    ax.set_title(title)
    ax.legend()
    plt.show()


# ============================================================
# 四、诊断（来自 3-因子评估.ipynb）
# ============================================================

#研报核心观点：在量稳的那一半股票里，换手率和下月收益正相关
def ic_in_stable_half(g):
    stable = g[g['str20_n'] <= g['str20_n'].median()]    # 量稳的那一半
    return stable['turn20_n'].corr(stable['ret_next'], method='spearman')


# ============================================================
# 五、交易成本（来自 3-因子评估.ipynb）
# ============================================================

#计算换手率函数
def g1_turnover(d, col, n=10):
    """返回某个因子col G1组每期的单边换手率（Series，index为调仓日）"""
    d = d.copy()
    d['group'] = d.groupby('trade_date')[col].transform(
        lambda s: pd.qcut(s.rank(method='first'), n, labels=False) + 1)
    group1 = d[d['group'] == 1].copy() #把每个调仓日第一组的数据摘出来
    group1['w'] = 1 / group1.groupby('trade_date')['ts_code'].transform('count')   #等权每支权重
    W = group1.pivot_table(index='trade_date', columns='ts_code', values='w', fill_value=0)
    to = (W.diff().abs().sum(axis=1))/2  #单边换手率
    to.iloc[0] = 1          #第一期从空仓建仓，记为100%
    return to


#计算成本函数
def calc_cost(to, comm=0.00025, slip=0.001):
    """单边换手->当期成本（占组合比例）"""
    stamp = pd.Series(0.001, index=to.index)
    stamp[stamp.index >= '2023-08-28'] = 0.0005 #印花税减半
    return to*2*(comm+slip) + to*stamp
