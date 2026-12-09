from langchain_core.messages import HumanMessage, ToolMessage
from tool_creation import TOOLS, llm_with_tools

MAX_TURNS=6

def react(question):
    messages=[HumanMessage(content=question)]
    for trun in range(MAX_TURNS):
        ai=llm_with_tools.invoke(messages)
        if not ai.tool_calls:
            return ai.content
        messages.append(ai)
        for call in ai.tool_calls:
            result=TOOLS[call["name"]].invoke(call["args"])
            print(f"Model chose tool: {call['name']} with args: {call['args']}")
            messages.append(ToolMessage(content=str(result), tool_call_id=call["id"]))
    return "Stopped: turn limit reached"

result=react('What percent of 400 is 90?')
print(result)