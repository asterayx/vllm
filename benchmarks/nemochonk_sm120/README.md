# xzss 上的 NemoChonk Flash 422B SM120 优化

本目录保存 xzss 的运行配置、构建脚本和测试。模型实现位于本仓库
`vllm/models/mistral/mistral_large5/nvidia/`。最终方案使用 TP4×PP2、MTP3、
FULL_DECODE_ONLY、单请求投影内核和混合负载下的解码窗口。FP8 草稿输出头仅保留历史对比数据。

## 客户端缓存统计

当前 launch.json 和 switch.py long 启用 --enable-prompt-tokens-details。
Chat Completions 的 usage.prompt_tokens_details.cached_tokens 是当次命中的输入 token 数，
除以非零的 usage.prompt_tokens 可得本次命中比例。流式请求加上
`"stream_options": {"include_usage": true}`，从 [DONE] 之前的最后一个数据事件读取 usage。
该开关只控制用量信息。前缀缓存由引擎配置，主模型重启后需要重新积累。
空闲时可用 python3 check_cache.py 经本机网关发送同一提示三次，验证普通和流式返回。

## 离线核对

在本目录执行 `python3 -m unittest -v test_snapshot test_p914 test_p1517 test_p1821`，用 Python 标准库检查配置一致性、
八卡采样、并发记录及长文本检索结果。此命令不会访问服务，也不测量当前性能。

- [P0–P3 报告](results/report.md) 包含通信和并行布局对比。
- [P4–P8 报告](results/p48/report.md) 包含 Nsight 分析和单会话优化。
- [P9–P14 验证](results/p914/report.md) 包含版本差异、六项取舍、端到端对照和复测方法。
- [P15–P17 验证](results/p1517/report.md) 记录解码窗口、分块对齐及冷缓存实机复测。
- [P18–P21 验证](results/p1821/report.md) 比较 16 路独立、共享和复用输入，复测单路和 8 路。
- [P8 复测](results/rapidiso/report.json) 和 [稳定性检查](results/rapidiso/verification.json)
  保留汇总指标。其他目录以当时的实验标签命名。
- 未收录权重、二进制、原始生成内容、日志或 Nsight 原始跟踪文件。
  部分分析工具需要新采集的原始数据，无法仅用汇总文件重算。

## 构建和部署布局

本目录映射到 xzss 的 `~/nemochonk-deploy/`，其中 `vllm/` 是本仓库的检出目录，
`.venv/` 提供 vLLM 和模型依赖。模型目录为
`/data/NemoChonk-Flash-422B-A24B-Preview`。脚本包含主机专用绝对路径、
本机端口和 systemd 用户服务名。迁移时需先核对这些值。不要把整个仓库递归复制到部署目录。

在 `tune/comm-opt-1/` 下执行以下构建步骤。CUDA 版本为 13.2。

- 在 `p48/` 下执行 `bash build2.sh` 生成部署使用的 `libtiny2.so`。
  `build.sh` 生成早期对照库。两套 GPU 数值及计时脚本分别是
  `tiny2bench.py` 和 `tinybench.py`，历史扫描覆盖的行数不同。
- TP8 备选配置需要 `bash tuner.sh`，依赖 `~/nccl-tuner` 下的 NCCL 插件头文件。
- 通信微基准通过 `bash build_sweeps.sh` 编译。将 `NCCL_LIB_DIR` 设为
  `libnccl.so.2` 所在目录，相邻的 `../include` 应包含 NCCL 头文件。

## 线上操作边界

**在隔离测试环境或维护窗口运行下面的操作。** `switch.py`、`apply.py` 和
`p48/capture.py` 会改写部署配置并重启服务。请勿从仓库的归档目录直接运行。
`switch.py` 的 `long` 使用 16 路配置 `z21kv.json`，需要部署 `tune/long_mix.py`。
`p17` 恢复原有 8 路配置 `p17m.json`，`p14` 回退至 `r914extended.json`。三者均尝试空闲预热。
`rapid` 回退至 P8 的 `rapid.json`，`p3` 对应早期的 `long.json`，
`fast` 对应 TP8，`original` 恢复原启动参数和环境。

在测试部署的 `tune/comm-opt-1/` 下，使用该部署的 Python 环境，
选择未使用过的实验标签。以下请求会占用 GPU 和 KV 缓存。

```bash
python bench.py trial01 full
python extended.py trial01
python analyze.py trial01
```

第一步测短提示、单路 32K 和 128K、8 路 8K 和 32K 及质量题。
第二步增加 8 路 128K。第三步汇总到 `trial01/report.json`。
`validate-final.py` 另测接口、检索和共享前缀。Nsight 采集及分析脚本在
`p48/`，依次为 `capture.py`、`collect.sh` 和 `profile_stats.py`。
