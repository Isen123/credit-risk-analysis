# -*- coding: utf-8 -*-
"""
信用卡违约数据分析（UCI Default of Credit Card Clients）。

跑法：
    python analysis.py

输出：
    - 控制台打印几个维度的违约率、逻辑回归的 AUC
    - charts/ 下面几张图
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "UCI_Credit_Card.csv"
CHARTS = ROOT / "charts"
TARGET = "default.payment.next.month"

PAY_COLS = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]


def load():
    df = pd.read_csv(DATA)
    return df


def clean(df):
    d = df.copy()
    # 教育程度：0/5/6 是原始数据里的未分类项，并成“其他”（4）
    d["EDUCATION"] = d["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    d["MARRIAGE"] = d["MARRIAGE"].replace({0: 3})
    # 最近一次还款状态合并成几档
    d["pay0_group"] = np.where(d["PAY_0"] >= 3, "3+", d["PAY_0"].astype(str))
    # 6 个月里有几个月逾期（PAY >= 1）
    d["delinq_months"] = (d[PAY_COLS] >= 1).sum(axis=1)
    # 额度使用率：上期账单 / 额度
    d["utilization"] = d["BILL_AMT1"] / d["LIMIT_BAL"]
    d["limit_bin"] = pd.cut(d["LIMIT_BAL"], [0, 50000, 100000, 200000, 300000, 500000, 10 ** 7],
                            labels=["<=50k", "50k-100k", "100k-200k", "200k-300k", "300k-500k", ">500k"])
    d["util_bin"] = pd.cut(d["utilization"], [-10, 0, 0.2, 0.4, 0.6, 0.8, 1.0, 99],
                           labels=["<=0", "0-20%", "20-40%", "40-60%", "60-80%", "80-100%", ">100%"])
    return d


def default_rate_table(d, col, order=None):
    t = d.groupby(col, observed=True)[TARGET].agg(["count", "mean"])
    if order is not None:
        t = t.reindex(order)
    t["mean"] = (t["mean"] * 100).round(1)
    return t


def bar_chart(table, title, path, ylabel="default rate (%)"):
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    x = np.arange(len(table))
    ax.bar(x, table["mean"].values, color="tab:blue")
    ax.set_xticks(x)
    ax.set_xticklabels([str(i) for i in table.index], rotation=0)
    ax.set_xlabel(title.split(":")[0])
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
    for i, (v, n) in enumerate(zip(table["mean"].values, table["count"].values)):
        ax.text(i, v + 0.8, "{:.1f}%\nn={}".format(v, n), ha="center", va="bottom", fontsize=8)
    ax.set_ylim(0, max(table["mean"].max() * 1.25, 40))
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def logistic_baseline(d):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    X = d.drop(columns=["ID", TARGET, "pay0_group", "delinq_months", "utilization", "limit_bin", "util_bin"]).copy()
    X = pd.get_dummies(X, columns=["EDUCATION", "MARRIAGE"], drop_first=True, dtype=float)
    y = d[TARGET]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    model.fit(Xtr, ytr)
    prob = model.predict_proba(Xte)[:, 1]
    auc = roc_auc_score(yte, prob)
    coef = pd.Series(model.named_steps["logisticregression"].coef_[0], index=X.columns).sort_values()
    return auc, coef


def main():
    CHARTS.mkdir(exist_ok=True)
    raw = load()
    d = clean(raw)

    print("样本数: {}".format(len(d)))
    print("总体违约率: {:.2%}".format(d[TARGET].mean()))
    print()

    pay = default_rate_table(d, "pay0_group", order=["-2", "-1", "0", "1", "2", "3+"])
    print("最近一次还款状态 PAY_0 与违约率：")
    print(pay.to_string())
    bar_chart(pay, "PAY_0 (latest repayment status): default rate", CHARTS / "01_default_by_pay_status.png")

    lim = default_rate_table(d, "limit_bin")
    print("\n额度分档与违约率（NT$）：")
    print(lim.to_string())
    bar_chart(lim, "LIMIT_BAL: default rate", CHARTS / "02_default_by_limit.png")

    util = default_rate_table(d, "util_bin")
    print("\n额度使用率（账单/额度）与违约率：")
    print(util.to_string())
    bar_chart(util, "utilization = BILL_AMT1 / LIMIT_BAL: default rate",
              CHARTS / "03_default_by_utilization.png")

    delinq = default_rate_table(d, "delinq_months")
    print("\n近 6 个月逾期月数与违约率：")
    print(delinq.to_string())
    bar_chart(delinq, "months with PAY >= 1 (out of 6): default rate",
              CHARTS / "04_default_by_delinq_months.png")

    age = d.groupby(pd.cut(d["AGE"], [20, 25, 30, 35, 40, 50, 80]), observed=True)[TARGET].agg(["count", "mean"])
    print("\n年龄分档与违约率：")
    print(age.assign(mean=(age["mean"] * 100).round(1)).to_string())

    edu = default_rate_table(d, "EDUCATION")
    print("\n教育程度（1 研究生 2 本科 3 高中 4 其他）：")
    print(edu.to_string())

    sex = default_rate_table(d, "SEX")
    print("\n性别（1 男 2 女）：")
    print(sex.to_string())

    auc, coef = logistic_baseline(d)
    print("\n逻辑回归（7:3 分层切分，随机种子 42）测试集 AUC: {:.4f}".format(auc))
    print("系数绝对值最大的 6 个（标准化后）：")
    print(coef.reindex(coef.abs().sort_values(ascending=False).index[:6]).round(2).to_string())


if __name__ == "__main__":
    main()
