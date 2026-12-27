from cases import *

SUFFIXES = {
    'arc': '最终答案必须是一个合法的 JSON 二维数字数组。直接输出数组，第一字符为 [，最后一个字符为 ]。不要分析、解释、Markdown、代码围栏或其他文字。\nReturn only the final JSON 2D array, no explanation or markdown.',
    'picture': '最终答案只输出题目要求的一个答案（成语、词语、人物姓名、城市名或歇后语等，以原题要求为准），不加引号、标点、序号、解释或备选答案。\nReturn only the requested answer, with no explanation or alternatives.',
    'poem': '最终答案只输出完整诗文正文，包含题目已给出的诗句和待填的诗句，按原序排列。不要诗名、出处、作者、标题、注释、译文、Markdown 或其他文字。\nReturn only the complete original poem body.',
    'riddle': '最终答案只输出一个简短谜底，不加答案标签、解释、引号或备选答案。\nReturn only one short answer.',
    'math': '最终答案只允许一个十进制数值，可含负号和小数点。不要单位、公式、选项字母、等号或解释。\nReturn only one decimal number.',
    'code': '最终答案必须是完整的可运行 Python 3 源代码，含必要的 import 和题目要求的函数签名。不要 Markdown 代码围栏、额外测试、解说或输出标签。保留 Python 缩进。\nReturn only executable Python source code.',
    'cast': '最终答案只输出候选名单中的一个完整角色名称，不加答案标签、解释、标点或备选角色。\nReturn only one character name.',
    'object': '最终答案只输出一个最可能的物品名称，不提问，不加标签、解释、标点或备选名称。\nReturn only one object name.',
}
def reinforce(item):
    return dict(item, txt=item['txt']+'\n'+SUFFIXES[item['kind']])

