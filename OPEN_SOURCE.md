# 开源参考与归属

## vLLM：直接复用的基线

- 仓库：https://github.com/vllm-project/vllm
- 固定提交：`0d6f92ae7c83f1d338d1b6a742ebcd79ab0fc2bb`
- 原始许可证：Apache-2.0，完整文本保存在 `LICENSE`。
- 原始版权行、SPDX 标识保留在每个复用文件顶部。
- 本项目新增代码以 Apache-2.0 提供。

复用文件：

- `vllm/v1/kv_offload/cpu/policies/base.py`
- `vllm/v1/kv_offload/cpu/policies/lru.py`
- `vllm/v1/kv_offload/cpu/policies/arc.py`

只做了下面的导入修改：

1. `vllm.v1.kv_offload.base` 中的 policy-facing 类型，改为独立回放类型 `kv_cache_lab.types`。
2. 上游策略基类导入改为 `kv_cache_lab.reference.base`。
3. `typing_extensions.override` 改为 Python 3.12 的 `typing.override`。

每个原始文件和修改后文件的 SHA-256 都在 `UPSTREAM.json`。包内也包含同一清单，可运行 `verify-reference` 验证。算法实现未改写成自制的“LRU/ARC”替代品。

真实 `vllm_plugin` 直接导入实际安装的 vLLM ABC；独立回放类型不会注册或伪装成 `vllm` 模块。

## LMCache：设计参考

- 仓库：https://github.com/LMCache/LMCache
- 用途：参考 KV 卸载层、缓存与传输分离的项目组织方式。
- 没有复制 LMCache 源码，也没有把它加入运行依赖。

## SmolLM2-135M：本地验证模型

- 模型：https://huggingface.co/HuggingFaceTB/SmolLM2-135M
- 固定 revision：`93efa2f097d58c2a74874c7e644dbc9b0cee75a2`
- 仅下载 config、generation_config 和 safetensors 到当前工作目录。
- 权重没有包含在 Python wheel 或项目源代码中。
- GPU 报告记录实际使用的配置与权重文件哈希。

