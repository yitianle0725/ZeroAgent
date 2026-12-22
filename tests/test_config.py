import os
import unittest
from dataclasses import FrozenInstanceError
from unittest.mock import patch

from common.config import load_settings
from common.exception import ConfigError, ZeroAgentError
from common.logger import configure_logging, get_logger


class TestConfig(unittest.TestCase):
    """测试配置加载与异常处理。"""

    def setUp(self) -> None:
        """为每个测试用例准备独立的模拟配置。"""

        self.env = {
            "LOGGING_LEVEL": "INFO",
            "DEEPSEEK_API_KEY": "",
            "DEEPSEEK_BASE_URL": "https://api.deepseek.com",
            "DEEPSEEK_CHAT_MODEL": "deepseek-v4-flash",
        }

        # 使用模拟配置，避免依赖本地真实环境变量
        env_patch = patch.dict(os.environ, self.env)
        env_patch.start()
        self.addCleanup(env_patch.stop)

    def test_load_settings(self):
        """测试正常加载配置。"""

        settings = load_settings()

        self.assertEqual(settings.logging_level, "INFO")
        self.assertEqual(
            settings.deepseek_base_url,
            "https://api.deepseek.com",
        )
        self.assertEqual(
            settings.deepseek_chat_model,
            "deepseek-v4-flash",
        )

    def test_invalid_logging_level(self):
        """测试非法日志级别。"""

        with patch.dict(os.environ, {"LOGGING_LEVEL": "INVALID"}):
            with self.assertRaises(ConfigError):
                load_settings()

    def test_invalid_base_url(self):
        """测试非法 API 地址。"""

        with patch.dict(
            os.environ,
            {"DEEPSEEK_BASE_URL": "invalid-url"},
        ):
            with self.assertRaises(ConfigError):
                load_settings()

    def test_missing_model(self):
        """测试模型名称为空。"""

        with patch.dict(
            os.environ,
            {"DEEPSEEK_CHAT_MODEL": ""},
        ):
            with self.assertRaises(ConfigError):
                load_settings()

    def test_missing_api_key(self):
        """测试缺少 API Key。"""

        settings = load_settings()

        with self.assertRaises(ConfigError):
            settings.require_api_key()

    def test_api_key_hidden(self):
        """测试配置对象默认显示时隐藏 API Key。"""

        with patch.dict(
            os.environ,
            {"DEEPSEEK_API_KEY": "test-secret-value"},
        ):
            settings = load_settings()

            self.assertNotIn(
                "test-secret-value",
                repr(settings),
            )

    def test_settings_readonly(self):
        """测试配置对象是否只读。"""

        settings = load_settings()

        with self.assertRaises(FrozenInstanceError):
            settings.logging_level = "DEBUG"

    def test_exception_inheritance(self):
        """测试自定义异常继承关系。"""

        with self.assertRaises(ZeroAgentError):
            raise ConfigError("配置错误")

    def test_logger_integration(self):
        """测试配置模块与日志模块的配合。"""

        settings = load_settings()

        configure_logging(settings.logging_level)

        logger = get_logger(__name__)

        logger.info(
            "config_loaded",
            logging_level=settings.logging_level,
            model=settings.deepseek_chat_model,
        )


if __name__ == "__main__":
    unittest.main()