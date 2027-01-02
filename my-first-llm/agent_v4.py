import json
from pathlib import Path

import requests
from google.genai import types

# v2: the model client and the base tools (weather, Wikipedia, calculator, notes)
from agent_v2 import MAX_STEPS, MODEL, client
from agent_v2 import TOOLS as BASE_TOOLS
from agent_v2 import declarations as BASE_DECLARATIONS

# v3: document search from your RAG bot
from rag_bot import load_index, search

HISTORY_FILE = Path(__file__).parent / "history.json"
FACTS_FILE = Path(__file__).parent / "facts.json"
MAX_HISTORY_MESSAGES = 20

INDEX = load_index()  # (chunks, vectors), or None if no index exists yet


# ---------- JSON helpers ----------
def load_json(path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


# ---------- New tool 2: search the user's documents ----------
def search_documents(query):
    if INDEX is None:
        return {"error": "No document index found. Run rag_bot.py first to build it."}
    chunks, vectors = INDEX
    hits = search(query, chunks, vectors)
    return {
        "results": [
            {"source": c["source"], "relevance": round(score, 3), "text": c["text"]}
            for c, score in hits
        ]
    }


# ---------- Combine the old tools with the new ones ----------
TOOLS = {
    **BASE_TOOLS,
    "search_documents": search_documents,
}

declarations = BASE_DECLARATIONS + [
    {
        "name": "search_documents",
        "description": (
            "Searches the user's own documents (their notes and files) and returns "
            "the most relevant passages with their source file names. Use it for "
            "any question that the user's documents might answer. You may call it "
            "several times with different wording."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "A short, focused search query, e.g. 'ridge regression penalty'",
                },
            },
            "required": ["query"],
        },
    },
]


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
            "You can search the user's documents with search_documents. Use it "
            "when a question could be answered from their notes or files. Write "
            "a focused search query, not the whole conversation. If the first "
            "results don't answer the question, try again with different "
            "wording. For document questions, answer only from the retrieved "
            "passages and name the source file. If nothing relevant is found, "
            "say so instead of guessing. Don't search the documents for "
            "weather, maths or general questions.\n\n"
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
    status = f"{len(INDEX[0])} chunks indexed" if INDEX else "NO INDEX FOUND"
    print(f"Agent ready ({status}). Commands: /facts, /forget, quit\n")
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