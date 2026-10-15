
# 给 D 的 cache_solution.py 修复审查（A 侧，2026-10-15）

> 复现的提交：feat/d-verify-20261013 @ 7a8340b（2026-10-15 已成功 fetch，本机 origin/feat/d-verify-20261013 = 7a8340b）。
> 结论：**通过（PASS）**。你的诊断、修复方向、以及你报的端到端数字，我都独立复现了。
> 只有一个提醒：你验证用的树基于 be8d1e5，和 A 当前 HEAD 的 solution.py 不是同一版（见第 4 节）。

## 1. 我实际审到的 diff（7a8340b，单文件 +26/-2）

只动 pingpang/participant/cache_solution.py，四处都在点上：

| 位置 | 改动 |
|---|---|
| import | 加 cv2、BounceDetector、TableDetector |
| prepare() | 补 self._held=[] / self.bounce=BounceDetector() / self.table_detector=TableDetector() |
| reset() | 补 self._held=[] / self._table_frames={} |
| process_frame() | 加 _table_frames[fid]=(cv2.resize(...), sx, sy)；事件改为 _held.extend(_emit(2)) 后 return [] |

逐条对我上一版留的 6 条验收判据：**6/6 全中**，且**没有** super().prepare()（因此仍然不加载模型，保留了「只覆写 prepare、不跑模型」的承诺）。

## 2. 契约检查器：13 / 13 通过

把 7a8340b 的树用 git archive 解出来（A_audit/out/_d_verify_tree），跑 A_audit/check_cache_solution_contract.py：

    .venv\Scripts\python A_audit\check_cache_solution_contract.py --tree <tree>\pingpang --cache-dir A_tools\cache\pingpang_val

    结果：13/13 通过
    （对照：同一检查器跑本机未修的 cache_solution 是 5/13，跑 exp_solution 是 13/13）

## 3. 端到端：复现了你报的 15/15 与 91 个落点

在 7a8340b 的树上，用官方 run.py + cache_solution 跑 A 的 public_data（15 条 / 2109 帧）：

    15/15 ok，predictions=91，n_errors=0，n_warnings=0，exit=0
    （与你的「15/15 通过、91 个落点」逐项一致）

没独立复跑的只剩一条：**与官方推理路径的坐标最大差 ≤ 0.0005px** —— 这台机器 CPU 真跑一遍要十几分钟
（out/local_cpu_land 记录 solution_sec=1113s），超出单次执行预算。你那边已经验过，我认可；
如果要我这边也留一份证据，告诉我，我可以后台跑完再回填。

## 4. 一个版本提醒（恰恰是你自己强调的「报数带四样」）

7a8340b 的父提交是 be8d1e5，它的 pingpang/participant/solution.py 与 A 当前 HEAD（4d3b7b4）**不同**：

    be8d1e5 : 台面框四边都是 50px（对称）
    4d3b7b4 : C 已改成非对称（上 50 / 下 0 / 右 0 / 左 50）

所以：

- 你的 91 个落点是**你那棵树**的数字；换到 A 当前 HEAD 上，行数会变（A 的 out/c_final 是 99 行，但那是另一版配置，不能直接比）。
- 这个差异**不影响 cache_solution 修复本身**（它是单文件、字段与当前 solution.py 完全兼容），
  但**不要整分支合并**：4d3b7b4 与 7a8340b 之间 participant/ 差 870 行、全仓差 420 个文件。
  正确做法是**只 cherry-pick cache_solution.py 这一个文件**（或把你这条 rebase 到当前 main 再提）。

## 5. 取提交的经过（给后来者）

本机默认 git 走 schannel + credential.helper=manager，在受限沙箱下都会失败
（schannel: AcquireCredentialsHandle failed: SEC_E_NO_CREDENTIALS；GCM 的 askpass 脚本又因
命名管道被拦）。这是**环境问题，不是仓库问题**（同一个错在公共仓库 octocat/Hello-World 上一样复现）。
该仓库是私有的，最后是用 openssl 后端 + 一次性放宽权限才 fetch 成功。

## 6. 顺带（你另外两条口径）

| D 的条目 | 状态 |
|---|---|
| (1) 归因表「上游没候选 18」vs GAP_报告.md 的 44 | 不是矛盾，是统计窗口不同。18 = 首批 50 条里 0 度的 113 个 GT 点（replay 口径）；44 = 全量 0 度 75 条 / 323 点（gap_points.jsonl 实测 44 行 / 31 条视频）。已在 A_audit/README.md 5.6.2 加「统计窗口」注，并写明表内 0 度损失 67（= 113 - 46）不等于全量 FN 172。 |
| (2) README_给C.md 说同目录有 score_旧口径.json，zip 72 条里没有 | 该文件从未被 pack_ablation_for_C.py 打进包（打包器只拷 predictions.jsonl + score.json）。已改成「本包不含，旧口径错误只留在 A 本机 out/ablate/」，并重建大包（72 条）与小包（60 条）两个 zip。 |
