# 数据说明

`UCI_Credit_Card.csv`：UCI Machine Learning Repository 的 Default of Credit Card Clients（dataset 350，Yeh & Lien, 2009）。
台湾一家银行的信用卡客户 2005 年 4–9 月的还款记录，30,000 行，25 列。目标列是下个月是否违约。

| 字段 | 含义 |
|---|---|
| `ID` | 客户编号 |
| `LIMIT_BAL` | 授信额度（新台币） |
| `SEX` | 性别：1 男，2 女 |
| `EDUCATION` | 教育程度：1 研究生，2 本科，3 高中，4 其他（原始数据里还有 0/5/6，`analysis.py` 里并到 4） |
| `MARRIAGE` | 婚姻：1 已婚，2 单身，3 其他（0 并到 3） |
| `AGE` | 年龄 |
| `PAY_0` | 9 月的还款状态：-2 无消费，-1 按时还，0 使用循环额度，1 逾期 1 个月，…，9 逾期 9 个月以上 |
| `PAY_2` … `PAY_6` | 8 月到 4 月的还款状态（这份 CSV 没有 `PAY_1` 这一列，原数据就这样） |
| `BILL_AMT1` … `BILL_AMT6` | 9 月到 4 月每月的账单金额 |
| `PAY_AMT1` … `PAY_AMT6` | 9 月到 4 月每月的还款金额 |
| `default.payment.next.month` | 目标列：1 = 下个月违约，0 = 没有 |
