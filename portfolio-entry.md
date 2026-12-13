# 作品集条目：CPU-only PyTorch 推理评测任务

**项目名**  
CPU-only PyTorch 推理评测：masked pooling + checkpoint 加载

**一句话**  
给终端 AI Agent 设计的一道 CPU-only PyTorch 推理题：加载 checkpoint、masked mean pooling、确定性推理、partial batch、accuracy/token 统计；13 条可见测试、10 条隐藏测试和防作弊判卷器。

**背景**  
很多 Coding Agent 能写训练脚本，但一到“CPU-only 加载 checkpoint、padding 不污染 pooling、重复推理结果一致、最后一批不丢”就露馅。这个任务包把这些推理语义做成可自动判分的闭环。

**我做了什么**

- 训练一个 38 词表、32 维 embedding、线性二分类的 tiny 情感模型，保存 `state_dict + vocab + config + metrics` 的 checkpoint。
- 写 `train.py`：固定 seed、train/eval mode、AdamW、30 epoch，240 条训练 / 120 条评估，评估准确率 1.0。
- 设计 5 类推理 bug：CUDA 写死、缺 `eval()/no_grad()`、padding 参与 mean pooling、partial batch 丢弃、accuracy/token 统计口径错误。
- 写 13 条可见测试和 10 条隐藏测试，覆盖 CPU 加载、padding 不变性、重复推理、batch-size 不变性、空输入、全坏输入、无标签和 CLI。
- 写判卷器：校验可见测试哈希、跑两套测试、输出结构化 JSON 分数。
- 用 `pytorch/pytorch:2.5.1-cpu` 固定环境，2 CPU / 2 GB / 无 GPU / 无网络。
- 做难度校准：baseline 10 条失败/报错，golden 1.0，预计 20–40 步。

**指标**

- 5 类推理 bug
- 13 条可见测试 / 10 条隐藏测试
- baseline 10 条失败 → golden 全过
- 38 词表 / 32 维 embedding / 7.9 KB checkpoint
- 240 train / 120 eval，CPU 训练几秒
- 2 CPU / 2 GB / 无 GPU / 无网络

**技术标签**  
PyTorch · CPU-only · Inference · Checkpoint · Masked Pooling · Determinism · unittest · Grader

**链接**  
- GitHub：https://github.com/1ouxilisi/terminal-bench-torch
- 任务包：`terminal-bench-torch/`
- 黄金解法：`solution.patch`
- 判卷器：`grader/grader.py`
