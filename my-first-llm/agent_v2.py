import json
from pathlib import Path

import requests
from google.genai import types

from agent_loop import MAX_STEPS, MODEL, client
from agent_loop import TOOLS as BASE_TOOLS
from agent_loop import declarations as BASE_DECLARATIONS

HISTORY_FILE = Path(__file__).parent / "history.json"
FACTS_FILE = Path(__file__).parent / "facts.json"
MAX_HISTORY_MESSAGES = 20


# ---------- JSON helpers ----------
def load_json(path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


# ---------- Long-term memory: facts about the user ----------
def remember_fact(fact):
    facts = load_json(FACTS_FILE, [])
    if fact not in facts:
        save_json(FACTS_FILE, facts + [fact])
    return {"status": "remembered", "fact": fact}


TOOLS = {**BASE_TOOLS, "remember_fact": remember_fact}
declarations = BASE_DECLARATIONS + [{
    "name": "remember_fact",
    "description": (
        "Saves a lasting fact about the user (name, goals, preferences) so it "
        "is remembered in future conversations. Only use it for facts the "
        "user states about themselves."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "fact": {
                "type": "string",
                "description": "One short fact, e.g. 'The user is learning AI agents'",
            },
        },
        "required": ["fact"],
    },
}]


def make_config():
    # Rebuilt for every question so newly saved facts are included
    facts = load_json(FACTS_FILE, [])
    facts_text = "\n".join(f"- {f}" for f in facts) or "(nothing yet)"
    return types.GenerateContentConfig(
        tools=[types.Tool(function_declarations=declarations)],
        system_instruction=(
            "You are a helpful assistant. Use the tools when you need facts, "
            "real-time data, maths, or to save and read notes. "
            "If a tool returns an error, tell the user honestly what went wrong. "
            "Never invent data that a tool failed to provide.\n\n"
            "When the user tells you a lasting fact about themselves (name, "
            "goals, preferences), save it with remember_fact.\n\n"
            f"What you already know about the user:\n{facts_text}"
        ),
    )


def run_tool(name, args):
    function = TOOLS.get(name)
    if function is None:
        return {"error": f"Unknown tool: {name}"}
    try:
        return function(**args)
    except requests.exceptions.Timeout:
        return {"error": "The request timed out. Try again later."}
    except requests.exceptions.RequestException as e:
        return {"error": f"Network problem: {e}"}
    except Exception as e:
        return {"error": str(e)}


# ---------- The agent loop ----------
def run_agent(question):
    history = load_json(HISTORY_FILE, [])
    contents = [
        types.Content(role=m["role"], parts=[types.Part(text=m["text"])])
        for m in history
    ]
    contents.append(types.Content(role="user", parts=[types.Part(text=question)]))

    config = make_config()
    for step in range(1, MAX_STEPS + 1):
        response = client.models.generate_content(
            model=MODEL, contents=contents, config=config
        )
        content = response.candidates[0].content
        contents.append(content)

        calls = [
            part.function_call
            for part in (content.parts or [])
            if part.function_call
        ]
        if not calls:
            answer = response.text or "(The model returned an empty reply.)"
            history += [
                {"role": "user", "text": question},
                {"role": "model", "text": answer},
            ]
            save_json(HISTORY_FILE, history[-MAX_HISTORY_MESSAGES:])
            return answer

        result_parts = []
        for call in calls:
            args = dict(call.args or {})
            print(f"[step {step}] calling {call.name}({args})")
            result = run_tool(call.name, args)
            print(f"[step {step}] result: {str(result)[:200]}")
            result_parts.append(
                types.Part.from_function_response(
                    name=call.name, response={"result": result}
                )
            )

        contents.append(types.Content(role="user", parts=result_parts))

    return "Stopped: reached the maximum number of steps."


# ---------- Chat with it ----------
if __name__ == "__main__":
    print("Agent ready! Commands: /facts (show memory), /forget (wipe memory), quit\n")
    while True:
        question = input("You: ").strip()
        if question.lower() == "quit":
            break
        if question.lower() == "/facts":
            print("Facts I remember:", load_json(FACTS_FILE, []), "\n")
        elif question.lower() == "/forget":
            HISTORY_FILE.unlink(missing_ok=True)
            FACTS_FILE.unlink(missing_ok=True)
            print("Memory cleared.\n")
        elif question:
            try:
                print(f"\nAgent: {run_agent(question)}\n")
            except Exception as e:
                print(f"Error: {e}\n")