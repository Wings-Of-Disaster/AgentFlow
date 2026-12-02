# AgentFlow

Reliable tool invocation and cache-aware context management for LLM service orchestration.

[中文说明](README.zh-CN.md)

AgentFlow uses three layers in one service loop:

- **L1 Prevention** normalizes deep or wide schemas and replaces identical successful tool results with references to earlier visible results. Every accepted call still executes, and full observations remain in the archive.
- **L2 Repair** recovers tool calls from assistant/reasoning text, repairs incomplete JSON and limits repeated calls. Repairs run locally.
- **L3 Adaptation** encodes archived interactions into structured memory while retaining the prefix and current user turn. Optional compaction must pass size and cache-rebuilding cost gates. A smaller fitting candidate can restore feasibility at the hard request limit.

## Install

Python 3.11 or newer:

```bash
python -m pip install -e .
python -m unittest discover -s tests -v
```

The tokenizer uses a local `cl100k_base` BPE estimate with a 5% margin and upward calibration from measured prompt usage. Its first load downloads tokenizer data.

## Use the controller

```python
from agentflow import AgentFlow, OpenAICompatClient

client = OpenAICompatClient(provider="deepseek")
agent = AgentFlow(
    client, tools, system_prompt="Execute the user's service request.",
    model="deepseek-flash",
    pricing={"cache_miss": 0.15, "cache_hit": 0.003, "output": 0.60},
    max_context_tokens=12000,
    input_token_limit=20000,
    max_output_tokens=1600,
)
answer = agent.run_turn("Find the requested service records.", turn=1)
```

Export `DEEPSEEK_API_KEY` before using the client. Supply the model and prices for your account; the example uses the paper's fixed off-peak reference rates per million tokens. `input_token_limit` includes the output reservation, so this example allows at most 18,400 estimated prompt tokens.

`tools` implements:

```python
class ServiceTools:
    def specs(self, flatten=False):
        # Return OpenAI-compatible tool schemas; use flatten_tool_schema for L1.
        ...

    def dispatch(self, name, arguments, nest_flat_args=False):
        # Execute the tool and return (complete_result_text, is_error).
        ...

    def task_success(self):
        # Application-supplied success check.
        ...
```

`agentflow.core.flatten_tool_schema` and `nest_args` implement schema normalization and dispatch reconstruction. `PublicServiceTools` supplies this interface for the original Human Resources services. `run_turn` retains the conversation across calls, resets repetition control at each user turn, and defaults to at most 12 model requests. A fresh controller starts a fresh history. The recovery model defaults to the base model.

## Offline workflow example

```bash
python -m agentflow plan
python -m agentflow offline --out results/demo --tasks checkout --configs naive,agentflow --seeds 17 --max-turns 3
```

This uses fixed local responses and makes no model API calls. The workflow example checks orchestration wiring. Runtime files are created in the ignored output directory.

## Modules

```text
agentflow/controller.py           Public AgentFlow API
agentflow/core.py                 Schemas, local repair, execution and usage
agentflow/context.py              Archive, references and compaction gates
agentflow/context_memory.py       Reversible row/column dictionaries
agentflow/token_budget.py         Local BPE estimator
agentflow/paper_experiments.py    Shared controller and eight layer variants
agentflow/recording.py            Request journals and budget accounting
agentflow/service_runtime.py      Read-only service interface
agentflow/service_sandbox.py      Isolated generated-pipeline execution
agentflow/service_baselines/      DHGL, Data Service Composition and U-Fold adapters
agentflow/service_comparison.py   Independent service-task runner
agentflow/service_sessions.py     Persistent service-session runner
```

[Method specification](docs/method.txt) lists the equations, thresholds and implementation locations. Layer variants share the same implementation; `naive` disables all three layers and retains the full history and observations.

## Service adapters

```bash
python -m pip install -e '.[services]'
# Install the following only when running the author-code comparators:
python -m pip install -e '.[baselines]'
```

DHGL and Data Service Composition load local author checkouts at the revisions in [configs/service-baselines.json](configs/service-baselines.json). DHGL additionally needs GoogleNews word vectors; Data Service Composition needs the original uncased BERT model. U-Fold uses native tool calls and a local implementation of its conversation/observation selection protocol. [Service setup](docs/services.txt) describes the interfaces and preparation commands.

The pipeline executor requires Linux, root with chroot/setuid capability, and libseccomp. It uses a non-root child, read-only data, resource limits and blocked network/process creation. Native tools do not require this generated-code executor.

## Attribution

AgentFlow builds on [Reasonix](https://github.com/esengine/DeepSeek-Reasonix), inherited version v0.48, commit `1090980`. See [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt). The Python controller implements the structured context and cost gates described above.
