from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()
client = genai.Client()
MODEL = "gemini-3.5-flash-lite"
MAX_STEPS = 6


# ---------- Tool 1: weather (fake data) ----------
def get_weather(city: str) -> dict:
    fake_data = {
        "pune": {"temp_c": 28, "condition": "Sunny"},
        "mumbai": {"temp_c": 31, "condition": "Humid"},
        "delhi": {"temp_c": 15, "condition": "Foggy"},
    }
    return fake_data.get(city.lower(), {"error": f"No data for {city}"})


# ---------- Tool 2: calculator ----------
def calculate(a: float, b: float, operation: str) -> dict:
    if operation == "add":
        return {"answer": a + b}
    if operation == "subtract":
        return {"answer": a - b}
    if operation == "multiply":
        return {"answer": a * b}
    if operation == "divide":
        if b == 0:
            return {"error": "Cannot divide by zero"}
        return {"answer": a / b}
    return {"error": f"Unknown operation: {operation}"}


# ---------- Tool registry: name -> real function ----------
TOOLS = {
    "get_weather": get_weather,
    "calculate": calculate,
}

# ---------- Tool descriptions the model reads ----------
declarations = [
    {
        "name": "get_weather",
        "description": "Gets the current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "City name, e.g. Pune"},
            },
            "required": ["city"],
        },
    },
    {
        "name": "calculate",
        "description": "Does arithmetic on two numbers. Use this for any maths.",
        "parameters": {
            "type": "object",
            "properties": {
                "a": {"type": "number", "description": "First number"},
                "b": {"type": "number", "description": "Second number"},
                "operation": {
                    "type": "string",
                    "description": "One of: add, subtract, multiply, divide",
                },
            },
            "required": ["a", "b", "operation"],
        },
    },
]

config = types.GenerateContentConfig(
    tools=[types.Tool(function_declarations=declarations)],
    system_instruction="You are a helpful assistant. Use the tools when you need facts or maths.",
)


# ---------- The agent loop ----------
def run_agent(question: str) -> str:
    contents = [types.Content(role="user", parts=[types.Part(text=question)])]

    for step in range(1, MAX_STEPS + 1):
        # THINK: ask the model what to do next
        response = client.models.generate_content(
            model=MODEL, contents=contents, config=config
        )
        model_content = response.candidates[0].content
        contents.append(model_content)

        tool_calls = [
            part.function_call
            for part in (model_content.parts or [])
            if part.function_call
        ]

        # No tool requested -> the model is done
        if not tool_calls:
            return response.text

        # ACT: run every tool the model asked for
        result_parts = []
        for call in tool_calls:
            print(f"[step {step}] calling {call.name}({dict(call.args)})")

            function = TOOLS.get(call.name)
            if function is None:
                result = {"error": f"Unknown tool: {call.name}"}
            else:
                try:
                    result = function(**call.args)
                except Exception as e:
                    result = {"error": str(e)}

            print(f"[step {step}] result: {result}")
            result_parts.append(
                types.Part.from_function_response(
                    name=call.name, response={"result": result}
                )
            )

        # OBSERVE: send all results back, then loop again
        contents.append(types.Content(role="user", parts=result_parts))

    return "Stopped: reached the maximum number of steps."


# ---------- Chat with it ----------
if __name__ == "__main__":
    print("Agent ready! Type 'quit' to exit.\n")
    while True:
        question = input("You: ")
        if question.lower() == "quit":
            break
        try:
            answer = run_agent(question)
            print(f"\nAgent: {answer}\n")
        except Exception as e:
            print(f"Error: {e}\n")