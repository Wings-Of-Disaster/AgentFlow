"""Public controller for the three-layer AgentFlow method."""
from .paper_experiments import PaperRunner


class AgentFlow(PaperRunner):
    """Run tools with lossless observations, local repair and cost-gated memory.

    tools supplies specs(flatten=bool), dispatch(name, arguments,
    nest_flat_args=bool) returning (text, is_error), and task_success().
    pricing uses cache_hit, cache_miss and output rates in the same units.
    """
    def __init__(self, client, tools, system_prompt, model, *, pricing,
                 variant='agentflow', **kwargs):
        kwargs.setdefault('max_context_tokens', 12000)
        kwargs.setdefault('max_output_tokens', 1600)
        kwargs.setdefault('input_token_limit', 20000)
        super().__init__(client, tools, system_prompt, model, variant=variant,
                         pricing=pricing, **kwargs)

    def run_turn(self, user_msg, turn, max_tool_rounds=11):
        return super().run_turn(user_msg, turn, max_tool_rounds=max_tool_rounds)
