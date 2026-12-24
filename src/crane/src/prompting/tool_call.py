from .base import BaseParser


class ToolCallParser(BaseParser):

    def parse_answer(self, batch, modify_system_prompt=True, chat_mode=True):
        return [{"response": batch, "correct": True}]