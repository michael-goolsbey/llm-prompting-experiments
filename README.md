# LLM Prompting Experiments

## Description
This project compares four prompting techniques across two tasks using the OpenAI API:
- sentiment classification on scraped review articles
- reasoning on short logic and math problems

It collects the model response text along with latency and token usage for each run.

## Requirements
Install the dependencies:

```bash
pip install -r requirements.txt
```

Set your OpenAI API key:

```bash
# Windows Command Prompt
set OPENAI_API_KEY=sk-...

# PowerShell
$env:OPENAI_API_KEY="sk-..."

# Mac / Linux
export OPENAI_API_KEY="sk-..."
```

You can optionally override the model:

```bash
# Windows Command Prompt
set OPENAI_MODEL=gpt-4o

# Mac / Linux
export OPENAI_MODEL=gpt-4o
```

## How to Run
Test the API connection with the demo script:

```bash
python api_basics.py
```

Run the full experiment set:

```bash
python main.py
```

The full run will:
- scrape the review articles
- run all experiment combinations
- print the report to the terminal
- save the report to `experiment_results.txt`
