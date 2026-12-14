"""
My first agent, Gemini edition: an LLM in a loop that can call tools.

Setup (in the VS Code terminal, with your .venv active):
    pip install google-genai
    $env:GEMINI_API_KEY="your-key-here"          (PowerShell)

Get a free key at: https://aistudio.google.com/apikey

Run:
    python agent_gemini.py
"""

import ast
import operator
import os

from google import genai
from google.genai import types

client = genai.Client()  # reads GEMINI_API_KEY from your environment

# If you get a "model not found" error, this model name has been retired.
# Open Google AI Studio, pick a current Flash model, and paste its name here.
MODEL = "gemini-3.5-flash-lite"


# ---------------------------------------------------------------
# 1. TOOLS: plain Python functions the agent is allowed to use.
#    The SDK reads each function's name, type hints and docstring
#    to tell the model what the tool does, so write good docstrings.
# ---------------------------------------------------------------

def calculator(expression: str) -> str:
    """Evaluate an arithmetic expression such as '(12 + 8) * 3 / 4'."""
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
    """List the files in a folder on this computer."""
    return "\n".join(os.listdir(folder))


def read_file(path: str) -> str:
    """Read the first 5000 characters of a text file."""
    with open(path, encoding="utf-8") as f:
        return f.read()[:5000]


def get_time() -> str:
    """Return the current date and time on this computer."""
    from datetime import datetime
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

# Map tool names to the real functions so we can run them ourselves
FUNCS = {f.__name__: f for f in (calculator, list_files, read_file, get_time)}


# ---------------------------------------------------------------
# 2. CONFIG: hand the tools to the model.
#    By default the SDK would run the loop for you behind the scenes.
#    We switch that off so YOU write the loop and see every step.
# ---------------------------------------------------------------

CONFIG = types.GenerateContentConfig(
    tools=list(FUNCS.values()),
    automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
)


# ---------------------------------------------------------------
# 3. THE AGENT LOOP: this is the whole idea
# ---------------------------------------------------------------

def run_agent(task: str, max_steps: int = 10) -> str:
    contents = [types.Content(role="user", parts=[types.Part.from_text(text=task)])]

    for step in range(max_steps):
        # THINK: the model reads everything so far and decides what to do
        response = client.models.generate_content(
            model=MODEL, contents=contents, config=CONFIG
        )
        contents.append(response.candidates[0].content)

        # DONE: no tool requested means this is the final answer
        calls = response.function_calls
        if not calls:
            return response.text

        # ACT: run each tool the model asked for
        result_parts = []
        for call in calls:
            args = dict(call.args or {})
            print(f"[step {step + 1}] calling {call.name}({args})")
            try:
                output = FUNCS[call.name](**args)
            except Exception as e:  # tell the model what went wrong, it can recover
                output = f"Error: {e}"
            print(f"          -> {str(output)[:100]}")
            result_parts.append(
                types.Part.from_function_response(
                    name=call.name, response={"result": output}
                )
            )

        # OBSERVE: feed the results back, then loop again
        contents.append(types.Content(role="user", parts=result_parts))

    return "Stopped: hit the step limit."


if __name__ == "__main__":
    task = input("What should the agent do? ")
    print("\nFINAL ANSWER:\n" + run_agent(task))
