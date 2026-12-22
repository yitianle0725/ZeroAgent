from __future__ import annotations

import ast
import re

from decimal import Context, Decimal
from fractions import Fraction

from pydantic import Field

from tools.base import BaseTool, ToolArgs, ToolResult


# ==================== 计算器配置 ====================

# 数学表达式允许的最大字符数
MAX_LENGTH = 256

# 表达式允许的最大运算次数
# 包括二元运算及一元正负号
MAX_OPERATIONS = 32

# 非整数结果最多显示的有效数字位数
DISPLAY_DIGITS = 28


# ==================== 计算器参数模型 ====================

class CalculatorArgs(ToolArgs):
    """计算器工具的输入参数。"""

    # 需要执行计算的数学表达式
    expression: str = Field(
        min_length=1,
        max_length=MAX_LENGTH,
        description=(
            "十进制四则运算表达式，"
            "例如 (12 + 3) * 5。"
        ),
    )


# ==================== AST 表达式求值 ====================

def _evaluate(
    node: ast.expr,
    source: str,
) -> Fraction:
    """递归计算 AST 中的数学表达式。

    仅允许数字常量、四则运算以及一元正负号。
    默认拒绝所有未明确支持的 AST 节点。

    Args:
        node: 当前需要计算的 AST 节点。
        source: 原始数学表达式。

    Returns:
        使用 Fraction 表示的精确计算结果。

    Raises:
        ValueError: 表达式包含不支持的语法或运算符。
        ZeroDivisionError: 除数为零。
    """

    # ==================== 数字常量 ====================

    # 只允许整数和浮点数
    # 使用 type 精确匹配，避免将 bool 当作整数处理
    if (
        isinstance(node, ast.Constant)
        and type(node.value) in (int, float)
    ):
        # 获取数字在原始表达式中的文本
        # 避免先转换为 float 导致精度损失
        text = ast.get_source_segment(
            source,
            node,
        )

        if text is None:
            raise ValueError("无法读取数字")

        # 根据原始数字字符串构建精确分数
        return Fraction(text)

    # ==================== 一元运算 ====================

    # 支持正负号，例如 -5、+3、-(1 + 2)
    if isinstance(node, ast.UnaryOp):

        # 一元正号
        if isinstance(node.op, ast.UAdd):
            return _evaluate(
                node.operand,
                source,
            )

        # 一元负号
        if isinstance(node.op, ast.USub):
            return -_evaluate(
                node.operand,
                source,
            )

    # ==================== 二元运算 ====================

    if isinstance(node, ast.BinOp):

        # 先校验当前运算符是否合法
        # 禁止幂运算、整除以及其他未支持的运算
        if not isinstance(
            node.op,
            (
                ast.Add,
                ast.Sub,
                ast.Mult,
                ast.Div,
            ),
        ):
            raise ValueError(
                "仅支持 +、-、*、/ 四种运算符"
            )

        # 递归计算左侧表达式
        left = _evaluate(
            node.left,
            source,
        )

        # 递归计算右侧表达式
        right = _evaluate(
            node.right,
            source,
        )

        # 加法
        if isinstance(node.op, ast.Add):
            return left + right

        # 减法
        if isinstance(node.op, ast.Sub):
            return left - right

        # 乘法
        if isinstance(node.op, ast.Mult):
            return left * right

        # 除法
        # 前面已经完成运算符白名单校验
        # 除数为零时由 Fraction 抛出 ZeroDivisionError
        return left / right

    # ==================== 拒绝其他节点 ====================

    # 默认拒绝所有未明确支持的语法
    # 例如函数调用、变量引用、属性访问等
    raise ValueError(
        "表达式包含不支持的语法"
    )


# ==================== 计算结果格式化 ====================

def _format_result(
    value: Fraction,
) -> str:
    """将精确计算结果转换为字符串。

    整数直接返回完整结果。
    非整数在最终展示阶段转换为十进制小数。
    如果发生舍入，则添加近似值标识。

    Args:
        value: Fraction 类型的计算结果。

    Returns:
        格式化后的结果字符串。
    """

    # 分母为 1，说明计算结果为整数
    if value.denominator == 1:
        return str(value.numerator)

    # 创建独立的十进制计算上下文
    # 避免修改项目其他模块使用的 Decimal 精度
    context = Context(
        prec=DISPLAY_DIGITS,
    )

    # 使用分子和分母计算十进制结果
    rounded = context.divide(
        Decimal(value.numerator),
        Decimal(value.denominator),
    )

    # 使用普通十进制格式输出
    # 避免使用科学计数法
    text = format(
        rounded,
        "f",
    )

    # 将展示结果重新转换为 Fraction
    # 判断最终结果是否发生舍入
    if Fraction(rounded) == value:
        return text

    # 对非精确展示的结果添加近似值标识
    return f"≈ {text}"


# ==================== 计算器工具 ====================

class CalculatorTool(BaseTool[CalculatorArgs]):
    """安全的四则运算工具。

    通过 AST 解析数学表达式，
    使用运算符白名单及 Fraction 完成计算。

    该工具无状态，不读取或修改会话数据。
    """

    # 工具唯一名称
    name = "calculator"

    # 工具功能描述
    # 用于帮助模型判断何时调用计算器
    description = (
        "计算整数和小数的四则运算，"
        "支持正负号和括号。"
        "乘除使用 * 和 /，"
        "不支持幂、整除、变量或函数。"
    )

    # 绑定工具参数模型
    args_model = CalculatorArgs

    # ==================== 工具执行入口 ====================

    def execute(
        self,
        arguments: CalculatorArgs,
        *,
        session_id: str,
    ) -> ToolResult:
        """执行数学表达式计算。

        Args:
            arguments: 经过 Pydantic 校验的计算器参数。
            session_id: 当前会话 ID，保留统一工具执行接口。

        Returns:
            包含计算结果或错误说明的 ToolResult。
        """

        # ==================== Step 1：标准化表达式 ====================

        # 将常见数学乘除符号转换为 Python 运算符
        source = (
            arguments.expression
            .replace("×", "*")
            .replace("÷", "/")
        )

        # ==================== Step 2：字符合法性校验 ====================

        # 只允许数字、小数点、括号、四则运算符、
        # 普通空格及制表符
        # 在 AST 解析之前过滤字母、引号、注释以及换行等内容
        if not re.fullmatch(
            r"[0-9.()+*/ \t-]+",
            source,
        ):
            return ToolResult(
                ok=False,
                content="请只使用十进制数字、四则运算符和括号",
            )

        try:
            # ==================== Step 3：解析 AST ====================

            # 将表达式解析为抽象语法树
            # mode="eval" 表示只解析单个表达式
            # 此处不会执行原始表达式
            tree = ast.parse(
                source,
                mode="eval",
            )

            # ==================== Step 4：限制运算次数 ====================

            # 遍历所有 AST 节点
            # 统计二元运算及一元运算的总次数
            count = sum(
                isinstance(
                    node,
                    (
                        ast.BinOp,
                        ast.UnaryOp,
                    ),
                )
                for node in ast.walk(tree)
            )

            # 限制计算复杂度
            # 避免过深递归以及过大的中间计算结果
            if count > MAX_OPERATIONS:
                return ToolResult(
                    ok=False,
                    content=(
                        f"最多支持 {MAX_OPERATIONS} 次运算"
                    ),
                )

            # ==================== Step 5：递归计算 ====================

            # 从表达式根节点开始计算
            value = _evaluate(
                tree.body,
                source,
            )

            # ==================== Step 6：返回计算结果 ====================

            return ToolResult(
                ok=True,
                content=_format_result(value),
            )

        except SyntaxError:
            # 表达式不符合合法的数学语法
            return ToolResult(
                ok=False,
                content="表达式语法错误，请检查数字、括号和运算符",
            )

        except ZeroDivisionError:
            # 数学运算中出现除零错误
            return ToolResult(
                ok=False,
                content="除数不能为零",
            )

        except ValueError as exc:
            # 表达式中存在不支持的节点或运算符
            return ToolResult(
                ok=False,
                content=str(exc),
            )