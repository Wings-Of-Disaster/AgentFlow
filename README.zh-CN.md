# AgentFlow

面向 LLM 服务编排的可靠工具调用与缓存感知上下文管理。

L1 对复杂 schema 做扁平化，并用可解析的精确引用编码重复成功结果。每次接受的工具调用都实际执行，完整结果保存在本地 archive。

L2 从助手文本及 reasoning 中恢复调用，修复未闭合 JSON，并按当前用户轮次限制重复调用。修复不增加模型请求。

L3 保留前缀和完整当前用户轮次，将中间历史编码为结构化 memory。可选压缩同时检查缩减幅度、空间余量和缓存重建成本；触及请求硬上限时允许使用更小且能放下的候选。成本门控窗口固定为 16 次请求。

## 安装和使用

需要 Python 3.11 或更新版本。

```bash
python -m pip install -e .
python -m unittest discover -s tests -v
python -m agentflow plan
python -m agentflow offline --out results/demo --tasks checkout --configs naive,agentflow --seeds 17 --max-turns 3
```

`offline` 使用本地固定响应，不访问模型 API。运行产生的文件保存在 Git 忽略的输出目录。

正式服务接入使用 `from agentflow import AgentFlow, OpenAICompatClient`。工具对象提供 `specs`、`dispatch` 和 `task_success`。调用示例与依赖见 [English README](README.md)，公式与实现位置见 [方法说明](docs/method.txt)，服务适配器见 [服务接入说明](docs/services.txt)。

默认工作目标为 12,000 token；示例请求总额度为 20,000 token，其中预留 1,600 个输出 token。每轮最多 12 次模型请求。分词器使用本地 BPE 估计、5% 余量与实际 usage 向上校准。模型、额度和单价均可由调用方显式传入。

框架基于 [Reasonix](https://github.com/esengine/DeepSeek-Reasonix)，继承版本 v0.48，commit `1090980`。上游署名和 MIT 许可证保留于 [LICENSE](LICENSE) 与 [THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt)。
