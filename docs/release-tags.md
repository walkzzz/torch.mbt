# 发版号申报

两条执行线共用这一个版本号空间。号不是被「谁先发布」抢走的，是被「谁先跑完门禁」丢掉的：
两边各自跑几分钟门禁，然后在同一秒上传，先跑完的那条反而可能落在后面，改号就得把全部门禁重跑一遍。

所以占号发生在**跑门禁之前**，且占号提交只改本文件、不动 `moon.mod` —— 已发布版本号没变，
门禁在这段窗口里照常绿。

```text
1. git pull --rebase，读下面 next
2. 把 claimed / line / at 写进来，单独提交并 push（不 bump）
3. 跑门禁 → bump_version.mjs <claimed> → 把本号移进「已用」表、写新的 next
4. git push --atomic origin main refs/tags/v<claimed>
```

规则三条：不许降到没占的号；一条线同时只占一个号；占了一天没用掉的号，在下一次发布里清回 `—`。

## 当前

| 字段 | 值 |
|---|---|
| claimed | 0.1.293 |
| line | perf/gate |
| at | 2026-12-25 |
| next | 0.1.293 |

## 已用

| 版本 | 线 | 内容 |
|---|---|---|
| 0.1.292 | perf/gate | 两条执行线的写域与占号规则（AGENTS.md + 本文件） |
| 0.1.291 | perf/gate | PC-3 两类定性拆分 + 括号印预算（S135 修复落地） |
| 0.1.290 | src | `tensor/` 五行收口（`edges_sprint68_wbtest.mbt`） |
| 0.1.289 | perf/gate | 续训文档直嵌 history/plateau（S67b） |
| 0.1.288 | src | 优化器构造函数与访问器的边角（S67） |
| 0.1.287 | src | 逐批交叉熵驱动的两臂（S66） |
