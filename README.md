# Agent-C &emsp; [![arXiv:2512.23738](https://img.shields.io/badge/arXiv-2512.23738-b31b1b.svg)](https://arxiv.org/abs/2512.23738) [![Checker tests](https://github.com/structuredllm/agent-c/actions/workflows/test-checker.yml/badge.svg?branch=main)](https://github.com/structuredllm/agent-c/actions/workflows/test-checker.yml) [![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](pyproject.toml)

**LLM Agents with Formal Temporal Constraints**

ℹ️ [About](#about) · 📚 [Features](#features) · 🚀 [Quick start](#quick-start) · 🤖 [Example Usage](#example-usage-of-agent-c) · 📜 [Citation](#citation) · ⚖️ [License](#license)

## About

**Agent-C** is a language-based framework for enforcing temporal and state-based constraints on tool-calling LLM agents at runtime. Before each proposed tool invocation, Agent-C checks whether the agent can still satisfy all pending obligations and terminate the session safely. The framework supports both open-weight and closed-source models. For open-weight models, it also integrates with constrained decoding frameworks to enable efficient backtracking during generation.

Use the `agent_c` Python checker in your own tool runner, or explore the
[τ²-bench example](#example-usage-of-agent-c) to see how an LLM agent can
retry a rejected call.

This repository has the implementation of Agent-C, published at [ICSE 2027](https://conf.researchr.org/home/icse-2027) and [VerifAI @ ICLR 2026](https://verifai-workshop.github.io/). For more details, see [Enforcing Temporal Constraints for LLM Agents](https://arxiv.org/abs/2512.23738).

## Features

| Feature | What you can do |
| --- | --- |
| 🛡️ Runtime enforcement | Block a proposed call before it changes application state. |
| ⏳ Temporal constraints | Require a prior action, forbid a sequence, or specify what must happen next. |
| 🔍 State-aware policies | Match call arguments against earlier tool results and current state observations. |
| 🧮 SMT-based reasoning | Use Z3 to check each proposal incrementally against the session history. |
| 🔌 Model independence | Check calls from any model that proposes tool names and arguments. |

## Quick start

Install the `agent-c` distribution from the repository root with Python 3.11 or newer.
The Python import is `agent_c` (with an underscore). If upgrading from an earlier
checkout, reinstall the package and update your imports.
The standalone checker needs no model, API key, or benchmark setup.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install .
```

<details>
<summary>Alternative installation: Conda or uv</summary>

Choose one of these methods instead of pip.

**Conda**

```bash
conda env create -f environment.yml
conda activate agent-c
```

**uv**

```bash
uv sync --locked
source .venv/bin/activate
```

</details>

<details>
<summary>Verify the installation and run the checker tests</summary>

The first command should print `sat`. Run both from the repository root.

```bash
python -c 'from agent_c import AgentCChecker; print(AgentCChecker({}, []).can_end())'
python -m unittest discover -s src/tests/checker -b
```

</details>

## Example Usage of Agent-C

**τ²-bench** ([Barres et al., 2025](https://arxiv.org/abs/2506.07982)) evaluates
tool-calling LLM agents in customer service scenarios across Airline, Retail,
and Telecom. Agents work with simulated customers to change flights, cancel
orders, or troubleshoot phone lines.

Our [τ²-bench integration](benchmarks/tau2-bench/) demonstrates how Agent-C
enforces [domain policies](benchmarks/tau2-bench/src/tau2/agent/agentc_spec/)
before a tool runs. If a proposed call does not conform to the specification,
Agent-C blocks it and the agent can propose a new tool call again. The τ²-bench integration uses constrained decoding frameworks to efficiently backtrack and resample tool call proposals when used with open-weight models. The integration also supports closed-source models through standard API calls.


### Install the benchmark

<details>
<summary>Set up τ²-bench and run the offline tests</summary>

Run these commands from the repository root. The [benchmark requirements](benchmarks/tau2-bench/requirements.txt)
install the checker, τ²-bench, [CRANE](src/crane/), and its local decoding
packages in a separate Python 3.11 environment. You can skip the standalone
checker installation above.

```bash
python3.11 -m venv ~/.venvs/agent-c-tau2
source ~/.venvs/agent-c-tau2/bin/activate

python -m pip install -r benchmarks/tau2-bench/requirements.txt
```

Verify the installation without a GPU, model server, or API credentials:

```bash
python -m pip check
python -m tau2.cli run --help
python -m unittest discover -s src/tests/benchmarks/tau2 -b
```

</details>

<details>
<summary>Run a live smoke test with an API-hosted model</summary>

The [smoke script](benchmarks/tau2-bench/scripts/run_agentc_smoke.sh) runs
one task per domain with `--agent agent-c`. It defaults to `openai/gpt-4.1-mini` for both the agent
and the simulated user. Set `OPENAI_API_KEY` in your environment first.
This makes real API calls and may incur charges.

```bash
./benchmarks/tau2-bench/scripts/run_agentc_smoke.sh
```

Override `AGENT_LLM` and `USER_LLM` to select other models. Results are saved
under `benchmarks/tau2-bench/data/simulations/agentc_smoke_<timestamp>/`.

</details>

## Citation

If you use Agent-C in your research, please cite our paper:

```bibtex
@inproceedings{kamath2027agentc,
  title     = {Agent-C: {LLM} Agents with Formal Temporal Constraints},
  author    = {Adharsh Kamath and Sishen Zhang and Calvin Xu and Mira Patel and Shubham Ugare and Gagandeep Singh and Sasa Misailovic},
  booktitle = {Proceedings of the 49th IEEE/ACM International Conference on Software Engineering (ICSE 2027)},
  year      = {2027}
}
```

Agent-C is released under the [Apache License 2.0](LICENSE).
Third-party components included in this repository retain their respective licenses.
