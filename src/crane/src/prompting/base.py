from jinja2 import Environment, FileSystemLoader
import yaml
import json 
from abc import ABC, abstractmethod
from textwrap import dedent
import os
from copy import deepcopy

tool_call_system_prompt = """You are an assistant that is capable of utilizing numerous tools and functions to complete the given task.

1. First, I will provide you with the task description, and your task will commence. Remember that I won't talk with you again after providing the task description. You need to finish the task on your own.
2. At each step, you need to analyze the current status and determine the next course of action and whether to execute a function call.
3. You should invoke only one tool at a time and wait for its return results before proceeding to the next tool invocation or outputting the final result. You should not call multiple tools or one tool with different arguments simultaneously before receiving the return result from a tool call.
4. If you choose to execute a function call, ONLY output the JSON format result and DO NOT output anything else. The json format is {"name": "function name", "arguments": {dictionary of argument name and its value}}. DO NOT use quotes to surround the actual arguments. For example, output {"name": "update_expiration_information", "arguments": {"product_id": "P1234", "new_expiration_level": 0}} instead of {"name": "update_expiration_information", "arguments": "{\\"product_id\\": \\"P5678\\", \\"new_expiration_level\\": 0}"}. Avoid inserting addtional lines between different keys in arguments.
5. DO NOT execute any function whose definition is not provided. You can only call the tools provided.
6. After the function call, you will receive the result, transitioning you to a new state. Subsequently, you will analyze your current status, make decisions about the next steps, and repeat this process.
7. Avoid repeating unnecessary function calls. For example, if you have already sent an email, do not send the same email again. Similarly, if you have obtained search results, refrain from performing the same search repeatedly.
8. After one or more iterations of function calls, you will ultimately complete the task and provide your final answer. Once you choose not to execute a function call, the task will be seen as completed, and your final output will be regarded as the result.
9. Note that the user can't see the tool call progress, so if the answer of the query is included in the result of tool calls, you should output the results to answer my question.
"""

class BasePrompter(ABC):
    def __init__(self, dataset, do_cot = True, instruct_type = 'text', num_shots=8) -> None:
        if dataset == 'tool_call':
            self.task_specification = None
            self.format_instruct = None
            self.prompt_str = None
            self.fewshots = []
            self.num_shots = 0
            self.config = None
            self.dataset = dataset
            return
        self.num_shots = num_shots
        with open(f'prompt_templates/{dataset}.yaml', 'r') as file:
            self.config = yaml.safe_load(file)
        self.fewshots = []
        if 'fewshots' in self.config:
            if do_cot:
                if 'cot' in self.config['fewshots'] and instruct_type in self.config['fewshots']['cot']:
                    self.fewshots = self.config['fewshots']['cot'][instruct_type]
            else:
                if 'std' in self.config['fewshots'] and instruct_type in self.config['fewshots']['std']:
                    self.fewshots = self.config['fewshots']['std'][instruct_type]

        self.task_specification = self.config.get('task_specification', None)
        self.task_specification = self.config.get('task_specification', None)
        self.format_instruct = None
        self.prompt_str = "[[QUESTION]]"
        if do_cot:
            if 'cot_instruct' in self.config and instruct_type in self.config['cot_instruct']:
                self.format_instruct = self.config['cot_instruct'][instruct_type]
            
            if 'cot_prompt' in self.config and  instruct_type in self.config['cot_prompt']:
                self.prompt_str = self.config['cot_prompt'][instruct_type]
            
        else:
            if 'std_instruct' in self.config and instruct_type in self.config['std_instruct']:
                self.format_instruct = self.config['std_instruct'][instruct_type]
            
            if 'std_prompt' in self.config and  instruct_type in self.config['std_prompt']:
                self.prompt_str = self.config['std_prompt'][instruct_type]
                
    def prompt(self, row, modify_system_prompt = True, chat_mode = True, tool_call = False):
        # if tool_call:
        if self.dataset == 'tool_call':
            return row["messages"], row["tools"]

        task_spec = "" 
        if self.task_specification is not None:
            task_spec += self.task_specification 
        if self.format_instruct:
            task_spec += '\n' + self.format_instruct
        
        messages = []
        if modify_system_prompt and chat_mode:
            if task_spec != "":
                messages = [
                {"role": "system",
                "content": dedent(task_spec.strip())}]
            for example in self.fewshots[:self.num_shots]:
                messages.append(
                    {
                        "role": "user",
                        "content": example['question']
                    }
                )
                messages.append(
                {
                    "role": "assistant",
                    "content": example['response']        
                })
            
            messages.append(
            {
                "role": "user",
                "content": self.prompt_str.replace('[[QUESTION]]', row['question'])
            })
            
            messages.append(
            {
                "role": "assistant",
                "content": ""
            }) 
            return messages
        
        else:
            if task_spec != "":
                messages.append(task_spec)
            prompt = '\n'.join(messages + [example['question'] + '\n' + example['response'] for example in self.fewshots[:self.num_shots]] + [self.prompt_str.replace('[[QUESTION]]', row['question'])])
            if chat_mode:
                prompt = [{'role': 'user', 'content': prompt}]
            return prompt


class BaseParser(ABC):
    def __init__(self, dataset, do_cot = True, instruct_type = 'text', reprompt_reasoning = False, lm_parser = None, regex_parser = False, num_return_sequences = 1, start_symbol = None, end_symbol = None) -> None:
        if dataset == 'tool_call':
            return
        with open(f'prompt_templates/{dataset}.yaml', 'r') as file:
            self.config = yaml.safe_load(file)
        if lm_parser is not None: 
            self.parser_prompt = self.config['parser_prompt'].get(instruct_type, None)
            self.parser = lm_parser 
        else:
            self.parser_prompt, self.parser = None, None
        self.dataset = dataset
        self.reprompt_reasoning = reprompt_reasoning
        self.regex_filter = regex_parser
        self.num_return_sequences = num_return_sequences
        self.start_symbol = start_symbol
        self.end_symbol = end_symbol
    
    def remove_tmp_paths(self):
        if hasattr(self, 'tmp_res_paths'):
            for path in self.tmp_res_paths:
                os.remove(path)
    
    def parse_completion_lm(self, batch, modify_system_prompt = True, chat_mode = True):
        if modify_system_prompt and chat_mode:
            for i in range(len(batch)):
                batch[i]['parser_prompt'] = [
                        {"role": "user", "content": batch[i]['llm_response'] + '\n\n' + self.parser_prompt}, 
                        {"role": "assistant", "content": ""}]
            new_batch = self.parser(batch, prompt_key = 'parser_prompt', response_key = 'parsed_completion', info_key = 'parse_info')
        else:
            for i in range(len(batch)):
                prompt = batch[i]['llm_response'] + '\n\n' + self.parser_prompt 
                if chat_mode:
                    prompt = [{"role": "user", "content": prompt}]
                batch[i]['parser_prompt'] = prompt
            new_batch = self.parser(batch, prompt_key = 'parser_prompt', response_key = 'parsed_completion', info_key = 'parse_info')
        completions = [ex['parsed_completion'] for ex in new_batch]
        parse_infos = [ex['parse_info'] for ex in new_batch]
        return completions, parse_infos

    def seperate_reasoning_answer(self, response):
        if self.dataset == 'spider':
            response = response.split('SELECT')
            if len(response) == 1:
                return response[0], ""
            return response[0].replace('```sql', '').strip(), 'SELECT' + response[1]
        elif self.dataset == 'fol':
            response = response.split('Predicates:')
            if len(response) == 1:
                return response[0], ""
            return response[0], 'Predicates:' + response[1]
        else:
            raise NotImplementedError(f"Dataset {self.dataset} not supported")

    def reprompt_with_reasoning(self, batch, modify_system_prompt = True, chat_mode = True):
        for i in range(len(batch)):
            reasoning, _ = self.seperate_reasoning_answer(batch[i]['llm_response'])
            batch[i]['parser_prompt'] = deepcopy(batch[i]['prompt'])
            batch[i]['reasoning'] = reasoning
        # import pdb; pdb.set_trace()
        new_batch = self.parser(batch, prompt_key = 'parser_prompt', response_key = 'parsed_completion', info_key = 'parse_info')
        
        completions = [ex['parsed_completion'] for ex in new_batch]
        parse_infos = [ex['parse_info'] for ex in new_batch]
        return completions, parse_infos    

    def parse_completion_regex(self, response):
        pass

    @abstractmethod
    def parse_answer(self, batch, modify_system_prompt = True, chat_mode = True):
        pass
    
    def _parse_answer(self, batch, modify_system_prompt, chat_mode):
        parse_infos = [{'time': 0, 'tokens': 0} for _ in range(len(batch))]
        if self.reprompt_reasoning:
            completions, parse_infos = self.reprompt_with_reasoning(batch, modify_system_prompt, chat_mode)
        elif self.parser_prompt is not None:
            completions, parse_infos = self.parse_completion_lm(batch, modify_system_prompt, chat_mode)
        elif self.regex_filter:
            completions = [self.parse_completion_regex(ex['llm_response']) for ex in batch]
        else:
            completions = [ex['llm_response'] for ex in batch]
        return completions, parse_infos