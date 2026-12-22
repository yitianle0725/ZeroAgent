from __future__ import annotations

import json

from common.config import PROJECT_ROOT, load_settings
from common.logger import configure_logging

from core.message import ToolCall
from core.token_counter import TokenCounter

from tools.registry import ToolRegistry
from tools.search import SearchTool


def main() -> None:
    """手动测试 Tavily 真实联网搜索。"""

    # ==================== 加载项目配置 ====================

    settings = load_settings()

    configure_logging(settings.logging_level)

    # 检查搜索服务是否已经配置
    if not settings.tavily_api_key:
        print("请先在 .env 中配置 TAVILY_API_KEY")
        return

    # ==================== 初始化 TokenCounter ====================

    counter = TokenCounter()

    # ==================== 初始化数据库路径 ====================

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

    # ==================== 初始化工具注册管理器 ====================

    registry = ToolRegistry(
        db_path=db_path,
    )

    # 注册真实联网搜索工具
    registry.register(
        SearchTool(
            api_key=settings.tavily_api_key,
            counter=counter,
        )
    )

    # ==================== 查看自动生成的 Schema ====================

    print("\n========== Tool Schema ==========\n")

    print(
        json.dumps(
            registry.schemas(),
            ensure_ascii=False,
            indent=4,
        )
    )

    # ==================== 模拟模型工具调用 ====================

    call = ToolCall(
        id="manual_search_001",
        name="search",
        arguments=json.dumps(
            {
                "query": "DeepSeek 官方 API Tool Calls 文档",
                "topic": "general",
                "max_results": 3,
            },
            ensure_ascii=False,
        ),
    )

    # ==================== 执行联网搜索 ====================

    result = registry.execute(
        call,
        session_id="manual_search",
    )

    # ==================== 输出搜索结果 ====================

    print("\n========== Search Result ==========\n")

    print("执行状态：", result.ok)

    print(result.content)

    # ==================== 计算结果 Token ====================

    tokens = counter.count_text(
        result.to_content()
    )

    print("\n========== Token Usage ==========\n")

    print("工具返回 Token 数量：", tokens)


if __name__ == "__main__":
    main()