# tinytext · CPU-only PyTorch inference task

> **状态：已整合进统一样本集并冻结，不再主推。** 入口：[terminal-bench-eval-suite](https://github.com/1ouxilisi/terminal-bench-eval-suite)（`tasks/torch`）。

一个 CPU-only 的 PyTorch 推理评测任务包：**checkpoint 加载、masked mean pooling、确定性推理、partial batch、token/accuracy 统计、防作弊判卷器**。与 `terminal-bench-tinyinfer` 互补（前者补评测工程，这个补 PyTorch 推理生命周期与 CPU-only 序列化）。

- 题面：[`prompt.md`](prompt.md) · 配置：[`config.yaml`](config.yaml) · 黄金解法：[`solution.patch`](solution.patch) · 作品集单页：[`portfolio-entry.md`](portfolio-entry.md)

---

## 结果与规格

| 项 | 数值 |
|---|---|
| 可见测试 | 13 条；baseline **10 条失败/报错**（3 条 vocab 通过） |
| 隐藏测试 | 10 条（空输入、全坏输入、无标签、batch 不变性、padding 不变性、重复推理、partial batch、CLI） |
| 黄金解法 | `./verify.sh` → **score 1.0**，`visible_passed` + `hidden_passed` 全过 |
| 模型 | `TinySentimentModel`：词表 38 token、embedding 32 维、Embedding + masked mean pooling + Linear；checkpoint **7.9 KB** |
| 数据 / 训练 | 合成情感 240 train / 120 eval；30 epoch CPU 几秒，评估准确率 1.0 |
| 评测资源 | 2 CPU / 2 GB / 无 GPU / 无网络；30 分钟；预计 Agent 20–40 步 |

**5 类语义 bug**：① `torch.load` 写死 `map_location="cuda"`，CPU 直接报错；② 缺 `model.eval()` / `torch.no_grad()`，dropout 导致重复推理不一致；③ 直接 `mean(dim=1)`，padding 参与平均；④ 只处理完整 batch，丢掉 partial last batch；⑤ accuracy 分母用 `total`、token 用 `split()`。

---

## 判卷与防作弊

`grader/grader.py` 做四件事：① 用 `grader/tests.sha256` 校验可见测试未改（改一字符 0 分）；② 跑可见测试占 40%；③ 复制隐藏测试到临时工作区跑，占 60%；④ 输出结构化 JSON（`passed` / `score` / `reason` / 两段日志）。`config.yaml` 设 `network: none`。

> 此仓库为了展示把 `grader/hidden_tests/` 一并放入；真实投放时应把隐藏测试与可信哈希放在 Agent 工作区之外，只挂载给判卷器。

---

## 快速验证

```bash
cd repo && python -m unittest discover -s tests -v      # 预期 10 fail/error
git apply ../solution.patch                             # 无 git: patch -p1 < ../solution.patch
python -m unittest discover -s tests -v                 # 预期 13 条全过
cd .. && python grader/grader.py --submission repo --hidden-tests grader/hidden_tests
./verify.sh                                             # 临时目录一键验证，不污染 repo/
```

---

## 边界

- 这是一个**评测任务包**，不是生产模型或完整 benchmark 平台；模型与数据为合成小样本，用于展示 PyTorch 推理语义、判卷与防作弊，不代表真实 NLP 难度或线上分布。
- 难度校准（可见 13 / 隐藏 10 / 20–40 步 / 30 分钟）为设计目标；常见失败包括只修 `map_location` 忘 `eval()`、pooling 仍含 padding、accuracy 分母错、重新训练覆盖 checkpoint、改测试等。
- 可扩展：ONNX / 动态量化分支、Tiny Transformer + attention mask、reward hacking 测试、seed/optimizer 任务化、pass@k 与 token 成本批量评测。

MIT © 2026 Hongxin Zhang。