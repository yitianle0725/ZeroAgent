from __future__ import annotations

import json

from common.config import PROJECT_ROOT
from common.logger import configure_logging

from core.message import ToolCall

from tools.registry import ToolRegistry
from tools.weather import WeatherTool


def main() -> None:
    """手动测试 Open-Meteo 天气查询工具。"""

    # ==================== 初始化日志 ====================

    configure_logging("INFO")

    # ==================== 初始化数据库 ====================

    db_path = (
        PROJECT_ROOT
        / ".zeroagent"
        / "sessions.sqlite3"
    )

    # 确保数据库目录存在
    db_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ==================== 注册天气工具 ====================

    registry = ToolRegistry(
        db_path=db_path,
    )

    registry.register(
        WeatherTool()
    )

    # ==================== 查看工具 Schema ====================

    print("\n========== Tool Schema ==========\n")

    print(
        json.dumps(
            registry.schemas(),
            ensure_ascii=False,
            indent=4,
        )
    )

    # ==================== 构造天气测试用例 ====================

    cases = [

        # 查询当前天气
        {
            "city": "广州",
            "when": "now",
        },

        # 测试中文城市名称补查
        {
            "city": "厦门",
            "when": "tomorrow",
        },

        # 测试后天天气
        {
            "city": "北京",
            "when": "day_after_tomorrow",
        },

        # 测试地名歧义处理
        {
            "city": "朝阳",
            "when": "today",
        },

        # 测试跨时区查询
        {
            "city": "New York",
            "region": "New York",
            "when": "tomorrow",
        },
    ]

    # ==================== 执行工具调用 ====================

    for index, arguments in enumerate(cases):

        print(
            f"\n========== Weather Test {index + 1} ==========\n"
        )

        print("调用参数：", arguments)

        # 模拟模型生成的工具调用
        call = ToolCall(
            id=f"manual_weather_{index}",
            name="weather",
            arguments=json.dumps(
                arguments,
                ensure_ascii=False,
            ),
        )

        # 通过 Registry 执行工具
        result = registry.execute(
            call,
            session_id="manual_weather",
        )

        # 输出工具执行结果
        print("执行状态：", result.ok)

        print(result.content)


if __name__ == "__main__":
    main()