"""
My first agent: an LLM in a loop that can call tools.

Setup:
    pip install anthropic
    export ANTHROPIC_API_KEY="your-key-here"     (Windows PowerShell: $env:ANTHROPIC_API_KEY="your-key-here")

Run:
    python agent.py
"""

import ast
import operator
import os

import anthropic

client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from your environment
MODEL = "claude-sonnet-5-5"


# ---------------------------------------------------------------
# 1. TOOLS: plain Python functions the agent is allowed to use
# ---------------------------------------------------------------

def calculator(expression: str) -> str:
    """Safely evaluate basic arithmetic like '(12 + 8) * 3 / 4'."""
    ops = {
        ast.Add: operator.add, ast.Sub: operator.sub,
        ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Pow: operator.pow, ast.USub: operator.neg,
    }

    def ev(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in ops:
            return ops[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in ops:
            return ops[type(node.op)](ev(node.operand))
        raise ValueError("Unsupported expression")

    return str(ev(ast.parse(expression, mode="eval").body))


def list_files(folder: str = ".") -> str:
    """List the files in a folder."""
    return "\n".join(os.listdir(folder))


def read_file(path: str) -> str:
    """Read the first 5000 characters of a text file."""
    with open(path, encoding="utf-8") as f:
        return f.read()[:5000]


# Map tool names to the real functions
FUNCS = {"calculator": calculator, "list_files": list_files, "read_file": read_file}


# ---------------------------------------------------------------
# 2. TOOL DESCRIPTIONS: how the model learns what tools exist
# ---------------------------------------------------------------

TOOLS = [
    {
        "name": "calculator",
        "description": "Evaluate an arithmetic expression such as '(12 + 8) * 3 / 4'.",
        "input_schema": {
            "type": "object",
            "properties": {"expression": {"type": "string"}},
            "required": ["expression"],
        },
    },
    {
        "name": "list_files",
        "description": "List the files in a folder on this computer.",
        "input_schema": {
            "type": "object",
            "properties": {"folder": {"type": "string", "description": "Folder path, default '.'"}},
        },
    },
    {
        "name": "read_file",
        "description": "Read the contents of a text file.",
        "input_schema": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
    },
]


# ---------------------------------------------------------------
# 3. THE AGENT LOOP: this is the whole idea
# ---------------------------------------------------------------

def run_agent(task: str, max_steps: int = 10) -> str:
    messages = [{"role": "user", "content": task}]

    for step in range(max_steps):
        # THINK: the model reads everything so far and decides what to do
        response = client.messages.create(
            model=MODEL, max_tokens=1000, tools=TOOLS, messages=messages
        )
        messages.append({"role": "assistant", "content": response.content})

        # DONE: no tool requested means this is the final answer
        if response.stop_reason != "tool_use":
            return "".join(b.text for b in response.content if b.type == "text")

        # ACT: run each tool the model asked for
        results = []
        for block in response.content:
            if block.type == "tool_use":
                print(f"[step {step + 1}] calling {block.name}({block.input})")
                try:
                    output = FUNCS[block.name](**block.input)
                except Exception as e:  # tell the model what went wrong, it can recover
                    output = f"Error: {e}"
                print(f"          -> {output[:100]}")
                results.append(
                    {"type": "tool_result", "tool_use_id": block.id, "content": output}
                )

        # OBSERVE: feed the results back, then loop again
        messages.append({"role": "user", "content": results})

    return "Stopped: hit the step limit."


if __name__ == "__main__":
    task = input("What should the agent do? ")
    print("\nFINAL ANSWER:\n" + run_agent(task))
