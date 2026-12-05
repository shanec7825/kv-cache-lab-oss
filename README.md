# KV Cache Lab

一个面向消费级显卡的 KV 缓存策略项目：包含可插拔策略、固定版本的 vLLM LRU/ARC 基线、请求回放、真实 GPU 张量验证和 vLLM 适配入口。

第一版重点是把策略、生命周期和测量链路做完整。策略是否能加速某个工作负载，要看同预算实测；本项目不承诺普遍快于 ARC。

## 已实现

- `PrefixUtilityPolicy`：结合请求级复用频率、年龄衰减和前缀位置选择淘汰对象。可由调用方附加重算成本提示；默认成本统一，vLLM 不会自动提供成本测量。
- 固定 vLLM 提交的 LRU、ARC 和策略 ABC，保留 Apache-2.0 标识与源码哈希；仅调整独立运行所需的导入。
- 严格跳过未写完、正在传输和 protected 块；一次淘汰无法满足数量时不修改缓存内容。
- `BlockStore`：独立的单线程回放存储，支持真实 CPU KV 张量。它不是 vLLM 的 OffloadingManager。
- 确定性 token 轨迹、LRU/ARC/Prefix 同容量对照、JSON 报告、异常输入校验。
- 真实模型的 CUDA 预填充与 CPU KV 恢复，对比完整重算的 logits 和首 token。
- `vllm_plugin.PrefixUtilityCachePolicy`：继承真实 vLLM CachePolicy，导入时检查关键方法签名。

## 运行离线 Demo

需要 Python 3.12 或更新版本。默认回放和单元测试不需要第三方依赖。

```powershell
.\Run-Demo.ps1
.\Run-Demo.ps1 -Workload phase-shift
.\Run-Tests.ps1
```

脚本只设置当前进程的 `PYTHONPATH`，完成后恢复。报告写入 `reports/`。

也可以安装本包，再从任意目录使用命令：

```powershell
python -m pip install .
kv-cache-lab verify-reference
kv-cache-lab replay --workload scan --capacity 12 --output reports/replay.json
```

回放报告的 `modeled_prefill_ms` 来自输入成本估计，是模拟值。它不是 GPU 首字延迟。`cached_token_fraction` 按完整请求 token 数计算，未缓存的最后一个 token 也计入分母。

## 运行真实 GPU 验证

已在 RTX 4060 Laptop 8 GB、驱动 560.94、Torch 2.6.0+cu124、Transformers 4.57.1 上运行。使用本地 safetensors，不执行模型远程代码，也不自动下载模型。

已验证的小模型为 `HuggingFaceTB/SmolLM2-135M`，revision：

`93efa2f097d58c2a74874c7e644dbc9b0cee75a2`

本次模型位于相邻工作目录 `../../work/models/SmolLM2-135M`。模型权重没有复制进本项目。指定带有已安装 Torch/Transformers 的 Python：

```powershell
.\Run-GPU.ps1 `
  -Python '.\.venv\Scripts\python.exe' `
  -Model '..\..\work\models\SmolLM2-135M'
```

其他机器请自行指定环境和本地模型路径。独立安装可使用 `pip install '.[gpu]'`；Torch 的 CUDA 构建须匹配该机器驱动。默认测试不会安装、升级驱动或修改其他项目环境。

GPU 报告的边界：

- 运行真实预训练权重、GPU 预填充和 CPU KV 数据传输。
- 输入是合成 token ID；每个请求验证一个预测 token，不衡量问答能力或多 token 解码吞吐。
- `local_first_token_ms` 包含查找、恢复和预填充，不包含加载模型及 oracle 校验。
- `serial_service_ms` 额外包含 CPU KV 保存和策略收尾。
- 报告的串行处理速率不包含 oracle 检查时间，不是线上并发服务吞吐。
- 每个 trial 缓存从空开始；每轮打乱策略顺序。数据预算相同，Python 元数据开销另外存在。
- 当前 CPU 张量恢复路径是正确性优先的独立实现，没有使用 vLLM 的优化 DMA/批量传输路径。

## 接入 vLLM

先在支持的 Linux/WSL 与匹配驱动、CUDA 的环境中安装本包基础部分。不要为了运行插件在同一环境中安装 `.[gpu]`，该 extra 用于本项目独立验证。

参考接口固定为 vLLM 提交：

`0d6f92ae7c83f1d338d1b6a742ebcd79ab0fc2bb`

生成配置：

```bash
python -m kv_cache_lab vllm-config --cpu-bytes 268435456 --output kv-transfer.json
vllm serve /path/to/model --max-model-len 1024 --kv-transfer-config "$(cat kv-transfer.json)"
```

配置使用真实的 `cache_policy_module_path`，无需修改 vLLM 源码。这个接口是上游实验性接口；版本漂移时，适配器会拒绝已知不兼容签名。

**本机尚未完成完整 vLLM 服务验证。** 本机驱动支持的 CUDA 范围不足以直接运行核对时的 vLLM 0.32.0 默认 CUDA 依赖。没有升级驱动、替换 CUDA 或修改已有环境。上游 ABC 契约测试、源码哈希验证和独立 GPU 回放均与完整引擎验证分开记录。

## 策略定义

每个驻留块的价值估计：

`utility = cost_ms × (1 + log2(1 + reuses)) / (1 + age / 16)`

低分先淘汰。同分时，前缀尾部先于头部淘汰。

- `reuses` 只在请求收尾时增加一次；首次插入和内部重复搬运不算第二次访问。
- `age` 按已收尾请求计数。历史记录最多保留 `2 × capacity` 条。
- 缺少重算提示时 `cost_ms = 1`。调用方可以在真实 ReqContext 中存放本包的 `CostHints`。
- 前缀位置是软优先级，不保证缓存始终无空洞。恢复只使用连续命中的前缀，遇到缺块就停止。
- `evict(n)` 扫描驻留块并用堆选出候选，时间复杂度为 `O(C log n)`；首版尚未优化大容量下的策略 CPU 开销。
- 管理器必须串行化策略调用。独立存储仅用于串行回放。

## 文件入口

| 文件 | 用途 |
|---|---|
| `src/kv_cache_lab/policy.py` | 新策略核心 |
| `src/kv_cache_lab/vllm_plugin.py` | 真实 vLLM 适配器 |
| `src/kv_cache_lab/reference/` | 上游 ABC/LRU/ARC 基线 |
| `src/kv_cache_lab/torch_benchmark.py` | 真实 GPU 验证 |
| `examples/scan-trace.jsonl` | 可回放的合成轨迹 |
| `examples/vllm-kv-transfer.json` | 接入配置示例 |
| `reports/` | 本地运行后生成的测试报告 |
| `UPSTREAM.json` / `OPEN_SOURCE.md` | 来源、许可证与变换说明 |

本项目没有执行 Git 提交、推送或对外部署。

