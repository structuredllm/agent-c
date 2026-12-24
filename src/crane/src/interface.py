import time
import json
from crane import BaseLM
import sys
import os


def generate_tool_call_with_itergen(
    iter_gen, problem: dict, prompt_key: str, max_iter: int, backwards_limit: int
):
    start_time = time.time()
    # Get tools and prompt here and pass it to itergen
    iter_gen.start(
        problem[prompt_key],
        reasoning=problem.get("reasoning", None),
        tools=problem.get("tools", None),
    )
    out = iter_gen.forward(num=1, unit="fn_name")
    print(f"Function name token: {out}")
    fn_name = iter_gen.view("fn_name")[0]
    print(f"Function name: {fn_name}")

    out = iter_gen.forward(num=1, unit="fn_arg_name")
    fn_arg_name = iter_gen.view("fn_arg_name")[0][-1]
    print(f"arg1 name: {fn_arg_name}")
    out = iter_gen.forward(num=1, unit="fn_arg_val")
    fn_arg_val = iter_gen.view("fn_arg_val")[0][-1]
    print(f"arg1 value: {fn_arg_val}")

    print(f"Full output: {out}")
    iter_gen._metadata["time"] = time.time() - start_time
    iter_gen._metadata["tokens"] = iter_gen._metadata.pop("total_tokens")
    print(iter_gen._metadata)
    return out, iter_gen._metadata


grammar = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "json_tool_call.lark")
)
model_name = "Qwen/Qwen2.5-7B-Instruct"
recurrence_penalty = -20.0
stop_words = None
device = "cuda:0"

start_symbol = "<tool_call>"
start_in_grammar = True
end_symbol = "</tool_call>"
end_in_grammar = True
gen_kwargs = {
    "max_new_tokens": 512,
    "do_sample": True,
}

model = BaseLM(
    model_name=model_name,
    mode="adaptive",
    grammar=grammar,
    max_tokens=512,
    temperature=0.7,
    device=device,
    stop_words=stop_words,
    task="tool_call",
    recurrence_penalty=recurrence_penalty,
    max_itergen_iter=5,
    backwards_limit=10,
    num_return_sequences=1,
    start_symbol=start_symbol,
    start_in_grammar=start_in_grammar,
    end_symbol=end_symbol,
    end_in_grammar=end_in_grammar,
    constraint_fn=generate_tool_call_with_itergen,
    **gen_kwargs,
)
dataset = []
with open("test.json", "r") as f:
    dataset = json.load(f)
dataset = {"prompt": dataset["messages"], "tools": dataset["tools"]}
dataset = [dataset]

output = model(dataset)
print("Output:", output[0]["llm_response"])
