from __future__ import annotations

from dataclasses import dataclass

from core.context import Turn


# ==================== 会话数据结构 ====================

@dataclass(frozen=True)
class Session:
    """ZeroAgent 会话快照。

    表示从数据库读取时的会话状态。

    包含：
        1. 会话唯一标识
        2. 当前会话版本号
        3. 本次加载的历史对话
    """

    # 会话唯一标识
    session_id: str

    # 当前会话最新的对话轮次编号
    # 用于检测并发写入冲突
    version: int

    # 本次加载的历史对话
    # 使用 tuple 防止历史记录被意外修改
    history: tuple[Turn, ...]