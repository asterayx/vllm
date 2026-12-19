# NemoChonk SM120 的 P9–P14 验证

## 版本和对照条件

本轮以 `fa3da21e69e605171d3d9ecec7283dc3fc5ab9bc` 的 rapid 配置为对照。
Mistral 分支从独立快照 `16916ca` 开始。Inkling 分支 `0cb2de4` 经
`73420f2` 追溯到 `c418b52`。该整合提交记录的上游为 `0ed20f25`，
硬件补丁来自基于 v0.34.0 的 `6e361d7f`。两条历史没有共同的可见 Git 基点。
旧分支的 DeepSeek 解码重放、Qwen NVFP4 MoE 和 Inkling 短卷积都有模型专属条件。
本轮只在 ML5 上重新实现和测量相关思路。

对照与采用版使用同一台八卡 RTX PRO 5000、同一权重和启动参数。服务运行
Python 3.12.15、Torch 2.14.0+cu132、NCCL 2.30.7、Humming 0.1.20、
FlashInfer 0.7.6.post1，控制脚本使用 Python 3.13.13。
两个版本均为 TP4×PP2、MTP3、FULL_DECODE_ONLY、每步 2048 token、最多 8 路。
采用版增加六种四行投影并在切换时预热，沿用原来的 libtiny2.so。
KV 容量均为 2,274,111 token。1,048,576 是配置的单路长度上限，本次检索实测到 256K。

## 取舍

| 项目 | 实验结果 | 处理 |
| --- | --- | --- |
| P9 预热 | 空闲时用五批请求覆盖短解码、分块预填充和并发，首次耗时 6.74 秒。预热中记录 4 个 JIT 名称，随后仍有 2 个稀疏注意力名称 | 在 `switch.py long` 后执行。每批前检查运行和排队数，遇忙退出。直接重启 systemd 不触发。日志对同名事件去重，不能据此计算节省时间 |
| P10 输出头 | 65536×5632，BF16 输入和 FP32 输出。1 行从 599.55 到 598.53 µs，4 行从 616.96 到 601.09 µs | 单算子收益有限，保留原实现 |
| P11 小矩阵投影 | 6 种新增尺寸的单算子中位时间均下降。6 组真实 CUDA Graph 各重放 3 次，相对 L2 误差均小于 0.001。启动日志共命中 10 种尺寸 | 启用 `NEMO_EXTENDED_GEMV=1`。限定 SM120、4 行、BF16、单请求解码图捕获。保留原生回退路径和必要的 TP 归约 |
| P12 Humming | 两个专家矩阵各测 4 组参数，等效 4、32 token 时 BM16 最快，2048 时 BM48 最快，均与启发式默认值一致 | 保留默认值。首次独立测试进程构造完整反量化权重时 OOM，改为复制 16 个合成专家到 512 个槽位并限制进程显存。此项只验证内核选择 |
| P13 TP 组内通信 | 两个四卡组分别测 FlashInfer PCIe IPC 与 NCCL。1 行约 10.2 → 5.65 µs，4 行分别为 11.31 → 13.95 和 11.33 → 14.40 µs，8、16 行也变慢 | 保留 NCCL。这里测的是两组各自的归约，不代表跨插槽 PP 传输 |
| P14 分块预填充 | 在原版上单独将每步预算改为 1536。32K×8 首 token 中位数升至 17.015 秒，吞吐降至 59.90 token/s，KV 容量降至 2,251,294 | 恢复 2048 |

## 端到端对照

[指标与样本](summary.json) 中 base 为原版，extended 为采用版，small 为 1536 实验，
repeat 为采用版另取输入的复测。稳态单路按代码、中文、序列三类各 6 次，每次输出
192 token。解码速度中位数从 128.51 到 131.09 token/s，提升 2.01%。
用首 token 后的时间除以推测轮数，轮耗时中位数从 18.49 降至 18.02 ms。
单独两组短测分别为 134.47 → 132.61 和 131.09 → 131.09 token/s。
合计每版 30 次中位数为 129.36 → 131.16 token/s。

下表每行按相同输入文件顺序测量两版，每请求输出 256 token，前缀命中均为 0。
首 token 为组内中位数。解码速度按请求取中位数。整批吞吐含预填充和等待时间。

| 场景 | 首 token（秒） | 解码（token/s） | 整批吞吐（token/s） |
| --- | --- | --- | --- |
| 32K 单路 | 2.811 → 2.837 | 117.07 → 131.72 | 51.31 → 53.64 |
| 128K 单路 | 11.617 → 11.657 | 131.43 → 140.46 | 18.88 → 19.00 |
| 8K×8 第一批 | 4.946 → 4.809 | 45.05 → 44.55 | 188.06 → 190.70 |
| 8K×8 第二批 | 4.883 → 5.147 | 48.04 → 44.41 | 190.04 → 183.20 |
| 32K×8 | 14.884 → 15.065 | 19.12 → 18.79 | 70.61 → 69.70 |
| 128K×8 | 68.539 → 68.625 | 7.45 → 6.82 | 16.07 → 16.04 |

128K×8 共 1,047,863 输入 token，最慢首 token 从 125.404 到 125.671 秒。
整批吞吐接近，单请求解码中位数下降约 8.5%。另取输入复测采用版时，
128K 单路解码 137.40 token/s，8K×8 吞吐 188.75，32K×8 首 token 15.012 秒、
吞吐 69.43。第二批 128K×8 输入 1,047,987 token，首 token 中位数 68.257 秒、
最慢 125.059 秒，整批吞吐 16.094 token/s，单请求解码中位数 6.963 token/s。
此批未对原版做同输入配对，样本有限，无法证明并发性能无回退。重视多路解码时可用 rapid 回退。

采用版完成 12 个质量用例、6 个网关用例、6 个接口兼容性用例。
8K、32K、128K、256K 检索各命中 3/3。共享前缀首 token 中位数 1.811 秒。
验收期间服务 PID 保持一致，零抢占、零自动重启，未发现服务端 CUDA 或 NCCL 错误。

## 复测

先按[部署说明](../../README.md)构建原有的 `p48/libtiny2.so`。
以下操作仅在隔离的部署目录执行。切换配置会重启服务，微基准会占用显存。
在 `tune/comm-opt-1/p914` 下使用服务环境和 CUDA 13.2，确保 PATH 中有 ninja 和 nvcc。

```bash
export CUDA_HOME=/usr/local/cuda-13.2
export PATH="$PWD/../../../.venv/bin:$CUDA_HOME/bin:$PATH"
nvcc -std=c++17 -O3 -arch=sm_120 -Xcompiler=-fPIC --shared probes.cu -o probes.so
python probes.py
python reuse.py
NEMO_DECODE_GEMV="$PWD/../p48/libtiny2.so" NEMO_DECODE_ROWS=4 NEMO_EXTENDED_GEMV=1 python verify_graph.py
python hum.py
for devices in 0,1,2,3 4,5,6,7; do
  CUDA_DEVICE_ORDER=PCI_BUS_ID NCCL_P2P_LEVEL=SYS CUDA_VISIBLE_DEVICES="$devices" \
    python -m torch.distributed.run --standalone --nproc-per-node=4 ipc.py
done
```

端到端测试在部署的 `tune/comm-opt-1` 下分别选择 `python switch.py rapid`
和 `python switch.py long`，每版使用独立的新标签和空日志目录。示例为单版测试。

```bash
mkdir trial914
python p48/steady.py trial914 6
python p914/compare.py trial914 short1 8x8_a 32x1_a 128x1_a 32x8_a short2 8x8_b 128x8_a
python validate-final.py trial914
```

同一机器的两版复用 p914 下的同名 prompts 文件，切换后再次检查缓存计数。
公开记录只保留输入摘要。新生成的随机输入与原始摘要可能不同。
