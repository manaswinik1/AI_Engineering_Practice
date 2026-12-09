from langchain_core.messages import HumanMessage, ToolMessage
from tool_creation import TOOLS, llm_with_tools

messages = [HumanMessage(content='What percent of 400 is 90?')]  #step 1: invoking he ask
ai=llm_with_tools.invoke(messages) #step2: attaching all the tools to the call
messages.append(ai) #step3: append the ai new call into messages( whole converstation)
for call in ai.tool_calls:
    result= TOOLS[call["name"]].invoke(call["args"])  #step4: running 
    print(f"Model chose tool: {call['name']} with args: {call['args']}")
    messages.append(ToolMessage(content=str(result), tool_call_id=call["id"])) #step5 report results in the messages by model

final=llm_with_tools.invoke(messages)
print(final.content) #step6: call the model again reads the tool results and answer and writes the answer or requests another tool if needed

