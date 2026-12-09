from langchain_core.tools import tool 
from langchain_anthropic import ChatAnthropic


from dotenv import load_dotenv
load_dotenv()
llm = ChatAnthropic(model="claude-haiku-4-5-20251001")

@tool 
def calculate_percent(part: float, whole: float) ->float:
    '''Calculate what percent part is of the whole. Use this for any percentage question.'''
    return 100 * part/whole

print(calculate_percent.name)
print(calculate_percent.args)


@tool
def file_reader(file: str) ->str:
    '''Read and return the full text form the file at the given file path.'''    
    with open (file, "r") as f:
        text = f.read()
    return text
print(file_reader.name)
print(file_reader.args)
llm_with_tools =llm.bind_tools([file_reader,calculate_percent])
TOOLS = {
    "calculate_percent": calculate_percent,
    "file_reader": file_reader,
}