from __future__ import annotations

import re

from dataclasses import dataclass

from memory.storage import MemoryStore


# ==================== 记忆召回结果 ====================

@dataclass(frozen=True)
class Recall:
    """一次记忆召回的结果。"""

    # 记忆类别，例如姓名、项目名
    label: str

    # 记忆的实际内容
    value: str

    # 该条记忆之后，已经完成了多少轮对话
    # 用于判断记忆是否已经存在于近期上下文中
    newer_turns: int


# ==================== 记忆召回规则 ====================

# 每条规则包含：
# 1. 记忆类别
# 2. 用户提问的匹配规则
# 3. 从历史用户声明中提取事实的规则

RULES = (

    # ==================== 用户姓名 ====================

    (
        "姓名",

        # 判断用户是否在询问自己的姓名
        re.compile(
            r"我叫什么|我的名字|我的姓名"
        ),

        # 从历史消息中提取用户姓名
        re.compile(
            r"^(?:我叫|我的名字是|我现在叫|我改名叫)"
            r"(?!什么|啥)"
            r"(?P<value>[\u4e00-\u9fffA-Za-z·]{1,24})"
            r"(?<!吗)(?<!呢)"
            r"(?=[，,。！!]|$)"
        ),
    ),

    # ==================== 项目名称 ====================

    (
        "项目名",

        # 判断用户是否在询问项目名称
        re.compile(
            r"项目(?:叫|名)|开发(?:的)?(?:是)?什么项目|哪个项目"
        ),

        # 从历史消息中提取项目名称
        re.compile(
            r"^(?:我的项目叫|项目名是|我正在开发|我在开发)"
            r"\s*"
            r"(?P<value>[A-Za-z][A-Za-z0-9_-]{0,47})"
            r"(?=[，,。！!]|$)"
        ),
    ),
)


# ==================== 记忆管理模块 ====================

class Memory:
    """ZeroAgent 记忆管理器。

    根据用户当前的问题判断是否需要召回历史记忆，
    并从当前会话中提取相关事实。
    """

    def __init__(self, store: MemoryStore) -> None:
        """初始化记忆管理器。"""

        # 注入记忆存储模块
        self.store = store

    def recall(
        self,
        session_id: str,
        version: int,
        query: str,
    ) -> Recall | None:
        """根据当前问题召回相关记忆。

        Args:
            session_id: 当前会话 ID。
            version: 当前会话版本号。
            query: 用户当前输入。

        Returns:
            召回成功时返回 Recall 对象。
            当前问题没有相关记忆时返回 None。
        """

        # 遍历当前支持的记忆规则
        for label, question, statement in RULES:

            # 当前问题没有匹配此类记忆
            if not question.search(query):
                continue

            # 查询历史记录中最近的有效声明
            result = self.store.find_latest(
                session_id=session_id,
                version=version,
                pattern=statement,
            )

            # 成功找到对应记忆
            if result:

                turn_no, value = result

                # 返回结构化记忆对象
                return Recall(
                    label=label,
                    value=value,
                    newer_turns=version - turn_no,
                )

        # 当前问题无需召回，或没有找到相关记忆
        return None