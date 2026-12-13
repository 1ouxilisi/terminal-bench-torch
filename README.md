# tinytext CPU-only PyTorch inference task

一个 CPU-only 的 PyTorch 推理评测任务包：**checkpoint 加载、masked mean pooling、确定性推理、partial batch、token/accuracy 统计、判卷器**。

它和 `terminal-bench-tinyinfer` 是互补的：前者补“评测工程”，这个补“PyTorch 推理生命周期 + CPU-only 部署 + 模型序列化”这一半。

## 为什么这个项目适合高阶算法岗

岗位 JD 里除了“出题 + 判卷”，还写了：

- PyTorch / TensorFlow；
- 训练/推理完整生命周期；
- 小规模训练、验证、权重管理；
- 模型序列化、加载、部署；
- CPU-only / 低内存训练部署；
- 推理调试与性能分析。

这个包逐项对应：

| 岗位要求 | 包里的实现 |
| --- | --- |
| PyTorch 推理 | `TinySentimentModel`：Embedding + masked mean pooling + Linear |
| 权重管理 | `checkpoints/model.pt`：`state_dict` + `vocab` + `config` + `metrics` |
| CPU-only | `torch.load(..., map_location="cpu")`、`model.to("cpu")`、无 CUDA 依赖 |
| 确定性 | `model.eval()` + `torch.no_grad()`，重复跑结果一致 |
| 序列化兼容 | checkpoint 固定 architecture/config，禁止换模型绕题 |
| 批处理 | 动态 padding、partial last batch、batch-size 不变性 |
| 指标 | accuracy 按 labeled 算，tokens 按词 tokenizer 算 |
| 判卷 | 可信测试哈希 + 10 条隐藏测试 + JSON 分数 |

## 目录结构

```text
terminal-bench-torch/
├── README.md
├── prompt.md                  # 给 Agent 的题面
├── config.yaml                # 元数据、资源、判卷命令
├── Dockerfile                 # pytorch/pytorch:2.5.1-cpu
├── solution.patch             # 黄金解法
├── repo/                      # Agent 拿到的初始工作区（带 bug）
│   ├── tinytext/
│   │   ├── vocab.py
│   │   ├── data.py
│   │   ├── model.py
│   │   ├── train.py
│   │   ├── infer.py
│   │   └── cli.py
│   ├── tests/                 # 13 条可见测试
│   ├── data/train.jsonl       # 240 条合成训练数据
│   ├── data/eval.jsonl        # 120 条合成评估数据
│   ├── checkpoints/model.pt   # 7.9 KB checkpoint
│   ├── tools/make_data.py     # 数据生成脚本
│   └── tests.sha256
├── grader/
│   ├── grader.py
│   ├── tests.sha256
│   └── hidden_tests/          # 10 条隐藏测试
└── verify.sh
```

## 任务设计：5 类 bug

1. **CPU 设备**：`torch.load` 写死 `map_location="cuda"`，CPU 机器直接报错。
2. **确定性**：没有 `model.eval()`、没有 `torch.no_grad()`，dropout 还在工作，重复推理结果会变。
3. **Masked pooling**：直接 `embedded.mean(dim=1)`，padding 参与平均，短句在长 batch 里 logits 被稀释。
4. **Partial batch**：只处理完整 batch，最后不足 `batch_size` 的样本被丢掉。
5. **Metrics**：accuracy 分母用 `total`（含坏行），tokens 用 `text.split()`（标点算进词里）。

这些 bug 都不是语法错误，而是**推理语义错误**：Agent 必须读题、跑测试、定位、改对，还要保证 checkpoint 和 CLI 契约不被破坏。

## 模型与数据

- 词表 38 个 token，embedding 32 维，线性二分类；
- 合成情感数据：240 条训练、120 条评估；
- 训练脚本 `tinytext/train.py`：30 epoch，CPU 上几秒，评估准确率 1.0；
- checkpoint 只有 7.9 KB，方便放进任务仓库和 Docker 镜像。

训练不是本题重点，但 `train.py` 保留了完整生命周期：`train()` / `eval()`、loss、optimizer、shuffle、checkpoint 保存。面试时可以从这里讲“小规模训练 + 权重管理”。

> GitHub 仓库：https://github.com/1ouxilisi/terminal-bench-torch

## 快速验证

### 1. 看 baseline 失败

```bash
cd repo
python -m unittest discover -s tests -v
```

预期：`13` 条测试里 `10` 条失败/报错（3 条 vocab 测试通过）。

### 2. 应用黄金解法

```bash
cd repo
git apply ../solution.patch
# 如果没有 git：
# patch -p1 < ../solution.patch
python -m unittest discover -s tests -v
```

预期：`13` 条全过。

### 3. 跑隐藏测试和判卷器

```bash
cd ..
python grader/grader.py \
  --submission repo \
  --hidden-tests grader/hidden_tests
```

预期：`passed: true`，`score: 1.0`，`visible_passed: true`，`hidden_passed: true`。

### 4. 一键验证

```bash
./verify.sh
```

它会在临时目录里复制 `repo/`、应用 `solution.patch`、跑可见测试、隐藏测试和判卷器，不污染原目录。

## 判卷与防作弊

`grader.py` 做四件事：

1. **校验可见测试没被改**：用 `grader/tests.sha256` 的可信哈希逐文件比对；改一个字符就 0 分。
2. **跑可见测试**：40% 分数。
3. **把隐藏测试复制进临时工作区再跑**：60% 分数；隐藏测试覆盖空输入、全坏输入、无标签、batch 不变性、padding 不变性、重复推理、partial batch、CLI。
4. **输出结构化 JSON**：`passed`、`score`、`reason`、两段日志。

防作弊路径：

- 改测试 → 哈希校验直接失败；
- 硬编码 `data/eval.jsonl` 的输出 → 隐藏测试用不同文本/批次，过不了；
- 换一个随机模型或重新训练成“全阳性” → 隐藏测试检查 padding 不变性、确定性和 accuracy 分母；
- 联网抄答案 → `config.yaml` 里 `network: none`，镜像也没有外网依赖。

> 注意：这个包为了展示，把 `grader/hidden_tests/` 一起放进了仓库。真实投放时，隐藏测试和可信哈希应该放在 Agent 工作区之外，只挂载给判卷器。

## 难度校准

| 指标 | 值 |
| --- | --- |
| 可见测试 | 13 |
| 隐藏测试 | 10 |
| baseline 失败/报错 | 10 |
| golden 分数 | 1.0 |
| 预计 Agent 步数 | 20–40 |
| 时间限制 | 30 分钟 |
| 资源 | 2 CPU / 2 GB / 无 GPU / 无网络 |
| checkpoint | 7.9 KB |
| 训练数据 | 240 train / 120 eval |

常见失败模式：

- 只把 `map_location` 改成 CPU，忘了 `model.eval()`；
- 加了 `eval()`，但 pooling 仍把 padding 算进去；
- 修了 partial batch，accuracy 分母仍用 `total`；
- 用 `text.split()` 数 token，`good...very` 只算 1 个；
- 重新训练一个模型覆盖 checkpoint，但架构/词表对不上；
- 改测试让它“通过”。

这些都能被隐藏测试或哈希校验抓住。

## 可扩展方向

- 加 `--quantize` 分支，测试 ONNX / 动态量化的数值误差；
- 把模型换成 Tiny Transformer，加 attention mask 任务；
- 加 reward hacking 测试：改测试、改 grader、偷看答案都要被抓住；
- 把训练脚本变成任务的一部分：修 seed、train/eval mode、optimizer.zero_grad；
- 接批量评测脚本，跑 pass@k、步数、token 成本。

## 作品集一句话

> 给终端 AI Agent 设计的一道 CPU-only PyTorch 推理评测题：加载 checkpoint、masked mean pooling、确定性推理、partial batch、accuracy/token 统计；13 条可见测试、10 条隐藏测试和防作弊判卷器，baseline 10 条失败，golden 全过。

## 技术标签

`PyTorch` `CPU-only` `Inference` `Checkpoint` `Masked Pooling` `Determinism` `unittest` `Grader` `Anti-cheat`
