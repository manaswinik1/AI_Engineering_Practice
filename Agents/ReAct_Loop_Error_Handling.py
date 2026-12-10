from tool_creation import TOOLS

def run_tool_safety(call):
    if call["name"] not in TOOLS:
        return f"Error: no tool names {call['name']}. Available: {list(TOOLS)}"
    try:
        return str(TOOLS[call["name"]].invoke(call["args"]))
    except Exception as err:
        return f"Error running {call['name']}: {err}".        