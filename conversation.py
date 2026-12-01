
class Conversation:

    def __init__(self, system_prompt, max_messages=10):
        self.max_messages = max_messages

        self.messages = [
            {
                "role": "system",
                "content": system_prompt
            }
        ]

    def add_message(self, role, content):
        if role not in ("user", "assistant"):
            raise ValueError("Invalid message role.")

        self.messages.append({
            "role": role,
            "content": content
        })

        self.trim_history()

    def trim_history(self):
        system_message = self.messages[0]
        recent_messages = self.messages[1:][-self.max_messages:]

        self.messages = [system_message] + recent_messages

    def get_messages(self):
        return [message.copy() for message in self.messages]

    def clear(self):
        self.messages = [self.messages[0]]

    def update_system_prompt(self, system_prompt):
        self.messages[0] = {
            "role": "system",
            "content": system_prompt
        }
