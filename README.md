# My First Agent

A minimal tool-using AI agent, written from scratch with no framework, to learn how agents work.

The agent is an LLM in a loop: it **thinks** (decides what to do), **acts** (calls a tool), and **observes** (reads the result), repeating until it has an answer.

## Tools
- `calculator` - safe arithmetic
- `list_files` - list a folder
- `read_file` - read a text file
- `get_time` - current date and time (Gemini version)

## Two versions
- `agent.py` - uses the Claude API (needs paid API credit)
- `agent_gemini.py` - uses the Gemini API (works on the free tier)

## Run it
```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
$env:GEMINI_API_KEY="your-key-here"
python agent_gemini.py
```
Get a free key at https://aistudio.google.com/apikey. Never commit your key.

## What I learned
- How the think / act / observe loop works
- How tool descriptions tell the model what it can do
- How errors returned as observations let the agent recover