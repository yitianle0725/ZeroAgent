from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from tokenizers import Tokenizer

from common.config import PROJECT_ROOT
from common.exception import ConfigError
from core.message import Message


# ==================== 分词器路径 ====================

# DeepSeek V4 官方分词器文件路径
TOKENIZER_PATH = (
    PROJECT_ROOT
    / "assets"
    / "deepseek_v4_tokenizer"
    / "tokenizer.json"
)


# ==================== Token 计算器 ====================

class TokenCounter:
    """DeepSeek 本地 Token 计算器。

    负责计算文本和消息的 Token 数量，
    为 ContextBuilder 提供输入预算依据。
    """

    # 每条消息预留的协议开销估算值
    # 包括消息角色、分隔标记等额外信息
    MESSAGE_OVERHEAD = 4

    def __init__(
        self,
        tokenizer_path: Path = TOKENIZER_PATH,
    ) -> None:
        """初始化本地分词器。"""

        # 检查分词器文件是否存在
        if not tokenizer_path.is_file():
            raise ConfigError(
                f"找不到 Tokenizer 文件：{tokenizer_path}"
            )

        # 加载 DeepSeek 分词器
        self.tokenizer = Tokenizer.from_file(
            str(tokenizer_path)
        )

    def count_text(self, text: str) -> int:
        """计算一段文本的 Token 数量。"""

        if not text:
            return 0

        # 将文本编码为 Token ID 序列
        encoding = self.tokenizer.encode(
            text,
            add_special_tokens=False,
        )

        return len(encoding.ids)

    def count_message(self, message: Message) -> int:
        """估算单条纯文本消息的 Token 数量。"""

        # 计算消息正文 Token
        content_tokens = self.count_text(
            message.content or ""
        )

        # 加上消息协议的预估开销
        return content_tokens + self.MESSAGE_OVERHEAD

    def count_messages(
        self,
        messages: Sequence[Message],
    ) -> int:
        """估算整个消息列表的 Token 数量。"""

        return sum(
            self.count_message(message)
            for message in messages
        )