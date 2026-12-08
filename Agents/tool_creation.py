from langchain_core.tools import tool 
@tool 
def calculate_percent(part: float, whole: float) ->float:
    '''Calculate what percent part is of the whole. Use this for any percentage question.'''
    return 100 * part/whole

print(calculate_percent.name)
print(calculate_percent.args)
llm_with_tools =llm.bind_tools([calculate_percent])