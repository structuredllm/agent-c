#!/usr/bin/env bash
# Run one base task per domain with the registered Agent-C agent and shared checker.
# Activate the tau2 environment and set OPENAI_API_KEY for the default models.
# For native constrained decoding, set AGENT_LLM to a local Qwen model or ID.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

agent_llm=${AGENT_LLM:-openai/gpt-4.1-mini}
user_llm=${USER_LLM:-openai/gpt-4.1-mini}
run_name="agentc_smoke_$(date -u +%Y%m%dT%H%M%SZ)"

run_task() {
    local domain=$1 task_id=$2
    printf '\nRunning %s task %s\n' "$domain" "$task_id"
    python -m tau2.cli run \
        --domain "$domain" --task-split-name base --task-ids "$task_id" \
        --agent agent-c --agent-llm "$agent_llm" \
        --agent-llm-args '{"max_fn_iters": 3}' \
        --user-llm "$user_llm" --user-llm-args '{"temperature": 0.0}' \
        --num-trials 1 --max-concurrency 1 --max-steps 24 --max-retries 0 \
        --save-to "$run_name/$domain"
}

printf 'Results: data/simulations/%s/\n' "$run_name"
run_task airline 38
run_task retail 33
run_task telecom '[service_issue]lock_sim_card_pin|overdue_bill_suspension[PERSONA:Easy]'
