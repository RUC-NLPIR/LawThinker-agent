from typing import Any, Dict, List
import json


def _format_tool_list(tool_list: List[Dict[str, Any]]) -> str:
    lines: List[str] = []
    for tool in tool_list:
        lines.append(
            f"- {tool['name']}: {tool['desc']} 参数: {json.dumps(tool['args'], ensure_ascii=False)}"
        )
    return "\n".join(lines)


def explore_tools() -> str:
    tool_list: List[Dict[str, Any]] = [
        {
            "name": "law_retrieval",
            "desc": "法条检索：给定自然语言查询，返回topk最相关的法条。",
            "args": {"query": "str", "topk": "int"},
        },
        {
            "name": "law_recommendation",
            "desc": "法条推荐：给定法条名称（如 刑法第201条），返回相似的法条。",
            "args": {"law": "str"},
        },
        {
            "name": "charge_expansion",
            "desc": "罪名扩展：基于给定罪名列表，返回相似的罪名。",
            "args": {"charges": "List[str]"},
        },
        {
            "name": "case_retrieval",
            "desc": "类案检索：给定检索的类型（民事案件或刑事案件）和案件信息，返回相似的案件。",
            "args": {"type": "str(民事案件|刑事案件)", "query": "str"},
        },
        {
            "name": "template_retrieval",
            "desc": "模板检索：输入文书类型（如：起诉状、答辩状），获取相应的模板。",
            "args": {"template_type": "str(起诉状|答辩状)"}
        },
        {
            "name": "plan_generation",
            "desc": "写作计划生成：根据给定的文书模板，生成写作计划。document_type为文书类型，template为模板。",
            "args": {"document_type": "str(起诉状|答辩状)", "template": "str"}
        },
        {
            "name": "procedure_retrieval",
            "desc": "流程检索：检索民事/刑事法庭流程。该工具仅在模拟法庭的场景中使用。stage表示阶段，可以检索其中某一阶段，stage=0 为完整流程，民事共有5个阶段，刑事共有3个阶段",
            "args": {"court_type": "str(民事法庭|刑事法庭)", "stage": "int(0-4|0-2)"},
        },
    ]
    tools_text = _format_tool_list(tool_list)
    tool_names = " ".join([tool["name"] for tool in tool_list]) + " "
    return tools_text, tool_names

def get_response_prompt(system_prompt: str, question: str, output: str) -> str:
    return (
        """
你是一名法律助手，基于已有的推理过程，进行总结，生成回复的对话内容。请严格遵循以下规范：
在对话中你的身份是：{system_prompt}
用户的问题：{question}
已有的推理过程：{output}
        """
    ).format(system_prompt=system_prompt, question=question, output=output)

def get_baseline_instruction(method: str) -> str:
    if method == "react":
        return get_react_instruction()
    elif method == "ps":
        return get_ps_instruction()
    elif method == "pe":
        return get_pe_instruction()
    elif method == "search_o1":
        return search_o1_instruction()
    else:
        raise ValueError(f"Invalid method: {method}")

def get_react_instruction() -> str:
    tools_text, tool_names = explore_tools()
    return f"""你是一个法律推理助手，使用ReAct方法一步步解决问题。你可以访问预定义的工具，并且可以直接调用它们。
【你的 ReAct 过程】
1. 思考：分析当前情况，你已经知道什么，以及接下来需要做什么  
2. 行动：如果你需要更多信息，调用合适的工具来获取  
3. 观察：分析工具返回的结果，并继续循环  
4. 重复：持续进行“思考–行动–观察”的循环，直到你能够给出最终答案  

【可使用的工具】
{tools_text}

【工具调用规范】
当需要调用工具时，请输出以下格式：
<tool_call>{{"name": 工具名, "arguments": JSON参数}}</tool_call>
工具调用的结果会以<tool_call_result>工具调用的结果</tool_call_result>格式输出。
例如：<tool_call>{{"name": "law_retrieval", "arguments": {{"query": "当事人提出回避申请需要说明理由吗？", "topk": 5}}}}</tool_call>
<tool_call_result>系统返回调用相关工具处理后的信息</tool_call_result>

【注意】
- 始终以思考开始：在采取任何行动之前，先分析你已知的信息以及还需要查找的内容  
- 一次只调用一个工具：在思考之后，判断是否需要调用工具；如果需要，务必只调用一个工具  
- 观察并再次思考：每次工具调用之后，都要先思考其结果，再决定下一步  
- 当你已经获得足够信息后，便停止推理  

请先从思考开始，思考你需要做什么：
"""

def search_o1_instruction() -> str:
    tools_text, tool_names = explore_tools()
    return f"""你是一名推理助手，具有调用外部工具的能力。
【可使用的工具】
{tools_text}
【工具调用规范】
当需要调用工具时，请输出以下格式：
<tool_call>{{"name": 工具名, "arguments": JSON参数}}</tool_call>
工具调用的结果会以<tool_call_result>工具调用的结果</tool_call_result>格式输出。
例如：<tool_call>{{"name": "law_retrieval", "arguments": {{"query": "当事人提出回避申请需要说明理由吗？", "topk": 5}}}}</tool_call>
<tool_call_result>系统返回调用相关工具处理后的信息</tool_call_result>

请一步一步地思考，在需要的时候调用工具，直到你认为已经获得了足够的信息。
"""

def get_ps_instruction() -> str:
    tools_text, tool_names = explore_tools()
    return f"""你是一个法律推理助手，使用Plan-and-Solve方法一步步解决问题。你可以访问预定义的工具，并且可以直接调用它们。
【Plan-and-Solve过程】
1.请你理解问题并制定解决问题的逐步计划.
- 以标题"计划:"开头输出计划, 并接着提供一个步骤列表, 每个步骤以"第n步:"开头, 其中n为当前步骤的编号(1, 2, 3,...).
- 该计划应包含若干单独的步骤, 逐步完成这些步骤将得出答案.
- 请确保计划足以准确完成任务, 不要跳过任何步骤,也不要添加任何多余的步骤.
- 在计划的末尾, 请写上"计划结束".
2. 执行计划
- 请严格按照既定计划，依次执行每一个步骤，调用合适的工具来获取信息。
- 你可以使用以下工具:
{tools_text}
- 工具调用规范：
当需要调用工具时，请输出以下格式：
<tool_call>{{"name": 工具名, "arguments": JSON参数}}</tool_call>
工具调用的结果会以<tool_call_result>工具调用的结果</tool_call_result>格式输出。
例如：<tool_call>{{"name": "law_retrieval", "arguments": {{"query": "当事人提出回避申请需要说明理由吗？", "topk": 5}}}}</tool_call>
<tool_call_result>系统返回调用相关工具处理后的信息</tool_call_result>

请确保：
- 工具调用与当前执行的计划步骤严格对应；
- 不在未完成计划制定前调用任何工具；
- 不跳过步骤，也不合并步骤。
"""

def get_pe_instruction() -> str:
    tools_text, tool_names = explore_tools()
    return f"""你是一个法律推理助手，使用Plan-and-Execute方法一步步解决问题。你可以访问预定义的工具，并且可以直接调用它们。
【Plan-and-Execute过程】
1.请你理解问题并制定解决问题的逐步计划.
- 以标题"计划:"开头输出计划, 并接着提供一个步骤列表, 每个步骤以"第n步:"开头, 其中n为当前步骤的编号(1, 2, 3,...).
- 该计划应包含若干单独的步骤, 逐步完成这些步骤将得出答案.
- 请确保计划足以准确完成任务, 不要跳过任何步骤,也不要添加任何多余的步骤.
- 在计划的末尾, 请写上"计划结束".
2. 执行计划
- 请严格按照既定计划，依次执行每一个步骤，调用合适的工具来获取信息。
- 你可以使用以下工具:
{tools_text}
- 工具调用规范：
当需要调用工具时，请输出以下格式：
<tool_call>{{"name": 工具名, "arguments": JSON参数}}</tool_call>
工具调用的结果会以<tool_call_result>工具调用的结果</tool_call_result>格式输出。
例如：<tool_call>{{"name": "law_retrieval", "arguments": {{"query": "当事人提出回避申请需要说明理由吗？", "topk": 5}}}}</tool_call>
<tool_call_result>系统返回调用相关工具处理后的信息</tool_call_result>
3. 在每次执行计划后，请根据情况更新计划.如果你觉得需要更多的步骤, 请严格按照格式要求列出仍然需要完成的计划步骤.对于已经完成的步骤请原样保留, 同时不要重复添加已经完成的步骤.
每个步骤以"第n步"开头, 其中n为当前步骤的编号(1, 2, 3,...).
"""
