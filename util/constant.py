GPT_CHAT_MODELS = [
    'gpt-3.5-turbo', 'gpt-3.5-turbo-16k', 'gpt-4',
    'deepseek-chat', 'deepseek-reasoner', 'deepseek-v4-pro',
    'Qwen3-8B', 'Qwen3-4B', 'Qwen3-14B',   # [H5] local vllm cross-scale validation
]

GPT_COMPLETION_MODELS = ['code-davinci-002', 'text-davinci-003']

MAX_LENS = {
    'gpt-3.5-turbo': 7000,
    'gpt-3.5-turbo-16k': 35000,
    'gpt-4': 14000,
    'code-davinci-002': 14000,
    'text-davinci-003': 7000,
    'deepseek-chat': 60000,
    'deepseek-reasoner': 60000,
    'deepseek-v4-pro': 60000,
    'Qwen3-8B': 30000,
    'Qwen3-4B': 30000,
    'Qwen3-14B': 30000,
}

DEFAULT_MAX_LEN = 60000

AGGS = [None, 'MAX', 'MIN', 'COUNT', 'SUM', 'AVG']

COND_OPS = [None, 'BETWEEN', '=', '>', '<', '>=', '<=', '!=', 'IN', 'LIKE', 'IS']

OPS = [None, '-', '+', '*', '/']

SET_OPS = ['intersect', 'union', 'except']

EDIT_RULES = [
    'EditIUE',
    'EditFromTable',
    'EditJoinCondition',
    'EditJoinLogicalOperator',
    'EditNestedFromClause',
    'EditSelectItem',
    'EditWhereCondition',
    'EditWhereLogicalOperator',
    'EditGroupByColumn',
    'EditHavingCondition',
    'EditHavingLogicalOperator',
    'EditOrderByItem',
    'EditOrder',
    'EditLimit'
]
