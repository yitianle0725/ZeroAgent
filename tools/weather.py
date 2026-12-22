from __future__ import annotations

import re

from typing import Literal

import httpx

from pydantic import BaseModel, Field

from tools.base import BaseTool, ToolArgs, ToolResult


# ==================== Open-Meteo 接口配置 ====================

# 地理编码 API
GEO_URL = "https://geocoding-api.open-meteo.com/v1/search"

# 天气预报 API
WEATHER_URL = "https://api.open-meteo.com/v1/forecast"

# 网络请求超时时间，单位为秒
WEATHER_TIMEOUT = 10.0

# 查询未来三天的天气，包含今天
FORECAST_DAYS = 3

# 相对日期与天气预报数组下标之间的映射
DAY_INDEX = {
    "today": 0,
    "tomorrow": 1,
    "day_after_tomorrow": 2,
}


# ==================== 天气参数模型 ====================

class WeatherArgs(ToolArgs):
    """天气查询工具的输入参数。"""

    # 用户需要查询的城市名称
    city: str = Field(
        min_length=1,
        max_length=80,
        description="需要查询的城市名称，例如厦门、广州、北京。",
    )

    # 可选的一级行政区域
    # 用于区分不同省份或州的同名城市
    region: str = Field(
        default="",
        max_length=80,
        description="城市所属的省或州，地点重名时补充。",
    )

    # 天气查询时间
    when: Literal[
        "now",
        "today",
        "tomorrow",
        "day_after_tomorrow",
    ] = Field(
        default="now",
        description=(
            "now 表示当前天气，"
            "today 表示今天全天，"
            "tomorrow 表示明天，"
            "day_after_tomorrow 表示后天。"
            "日期以查询城市的当地时间为准。"
        ),
    )


# ==================== 地理位置响应模型 ====================

class _Place(BaseModel):
    """Open-Meteo 返回的单个地理位置。

    仅保留天气查询及地点匹配所需要的字段。
    """

    # 地点名称
    name: str

    # 一级行政区域，例如福建省
    admin1: str | None = None

    # 国家名称
    country: str | None = None

    # 地理位置类型
    feature_code: str = ""

    # 纬度
    latitude: float

    # 经度
    longitude: float

    @property
    def label(self) -> str:
        """生成便于阅读的完整地点名称。"""

        # 例如：中国 · 福建省 · 厦门市
        return " · ".join(
            value
            for value in (
                self.country,
                self.admin1,
                self.name,
            )
            if value
        )


# ==================== 地理位置查询 ====================

def _locate(
    client: httpx.Client,
    args: WeatherArgs,
) -> _Place | ToolResult:
    """根据用户提供的城市名称查询地理位置。

    支持中文城市名称补查、行政区域过滤、
    同名地点判断及经纬度获取。

    Args:
        client: HTTP 请求客户端。
        args: 已经过校验的天气查询参数。

    Returns:
        查询成功时返回地理位置对象。
        查询失败或存在歧义时返回 ToolResult。
    """

    # 优先使用用户提供的原始城市名称
    names = [args.city]

    # ==================== 中文城市名称补查 ====================

    # 部分中文城市需要带有“市”字才能匹配
    # 例如“厦门”可能无法匹配，而“厦门市”可以匹配
    if re.fullmatch(
        r"[\u4e00-\u9fff]+",
        args.city,
    ):

        # 构建备用城市名称
        if args.city.endswith("市"):
            alternative = args.city[:-1]
        else:
            alternative = args.city + "市"

        if alternative:
            names.append(alternative)

    # ==================== 查询地理编码 ====================

    for name in names:

        response = client.get(
            GEO_URL,
            params={
                # 查询城市名称
                "name": name,

                # 获取多个候选地点
                "count": 20,

                # 根据城市名称选择返回语言
                "language": "en" if name.isascii() else "zh",
            },
        )

        # HTTP 请求异常交给 WeatherTool 统一处理
        response.raise_for_status()

        # 解析并校验候选地理位置
        places = [
            _Place.model_validate(item)
            for item in response.json().get("results", [])
        ]

        # ==================== 城市名称匹配 ====================

        # 去除末尾的“市”后进行比较
        # 避免将模糊匹配得到的其他城市直接作为结果
        places = [
            place
            for place in places
            if (
                place.name.removesuffix("市").casefold()
                == args.city.removesuffix("市").casefold()
            )
        ]

        # ==================== 行政区域过滤 ====================

        # 如果用户提供了省份或州，则进一步过滤候选地点
        if args.region:

            places = [
                place
                for place in places
                if (
                    (place.admin1 or "").rstrip("省市").casefold()
                    == args.region.rstrip("省市").casefold()
                )
            ]

        # 当前名称未查询到匹配地点
        # 继续尝试备用城市名称
        if not places:
            continue

        # ==================== 优先匹配主要行政中心 ====================

        # PPLC：首都
        # PPLA：一级行政区行政中心
        # PPLA2：二级行政区行政中心
        cities = [
            place
            for place in places
            if place.feature_code in {
                "PPLC",
                "PPLA",
                "PPLA2",
            }
        ]

        # 存在主要行政中心时优先选择
        choices = cities or places

        # 只有一个匹配地点，直接返回
        if len(choices) == 1:
            return choices[0]

        # ==================== 处理同名地点 ====================

        # 对候选地点名称进行去重
        labels = list(
            dict.fromkeys(
                place.label
                for place in choices
            )
        )

        # 返回候选地点，供模型向用户追问
        # 限制候选数量，避免占用过多上下文
        return ToolResult(
            ok=False,
            content=(
                "地点重名，请确认省州或更具体的地名："
                + "；".join(labels[:4])
            ),
        )

    # 所有城市名称均未匹配成功
    return ToolResult(
        ok=False,
        content="未找到该城市，请确认城市名和省州，或改用当地名称",
    )


# ==================== 天气代码转换 ====================

def _condition(
    code: int | None,
) -> str:
    """将 Open-Meteo 返回的 WMO 天气代码转换为中文描述。

    Args:
        code: WMO 天气现象代码。

    Returns:
        中文天气描述。
    """

    # 天气现象数据缺失
    if code is None:
        return "天气现象暂无数据"

    # 晴天及云量情况
    if code in (0, 1, 2, 3):
        return (
            "晴",
            "大致晴朗",
            "局部多云",
            "阴",
        )[code]

    # 常见天气现象代码映射
    for codes, label in (
        ((45, 48), "雾"),
        ((51, 53, 55), "毛毛雨"),
        ((56, 57, 66, 67), "冻雨或冻毛毛雨"),
        ((61, 63, 65), "雨"),
        ((71, 73, 75, 77), "雪"),
        ((80, 81, 82), "阵雨"),
        ((85, 86), "阵雪"),
        ((95, 96, 99), "雷暴"),
    ):

        if code in codes:
            return label

    # 未识别的天气代码
    return f"天气代码 {code}"


# ==================== 天气查询工具 ====================

class WeatherTool(BaseTool[WeatherArgs]):
    """基于 Open-Meteo 的真实天气查询工具。

    支持城市地理位置解析、当前天气查询、
    今天及未来两天的天气预报。
    """

    # 工具唯一名称
    name = "weather"

    # 工具功能描述
    description = (
        "查询指定城市的当前天气或今明后天的天气预报。"
        "适用于查询气温、天气情况、湿度及降水概率。"
        "日期以目标城市的当地时间为准。"
        "如果缺少明确地点，请先向用户询问。"
    )

    # 绑定工具参数模型
    args_model = WeatherArgs

    # ==================== 工具执行入口 ====================

    def execute(
        self,
        arguments: WeatherArgs,
        *,
        session_id: str,
    ) -> ToolResult:
        """执行天气查询。

        Args:
            arguments: 已通过 Pydantic 校验的查询参数。
            session_id: 当前会话 ID，保留统一执行接口。

        Returns:
            包含天气信息或错误说明的 ToolResult。
        """

        try:
            # 使用同一个 HTTP 客户端管理本次工具调用
            # 退出 with 作用域后自动释放网络资源
            with httpx.Client(
                timeout=WEATHER_TIMEOUT,
            ) as client:

                # ==================== Step 1：解析地理位置 ====================

                place = _locate(
                    client,
                    arguments,
                )

                # 地点不存在或存在歧义时直接返回
                if isinstance(place, ToolResult):
                    return place

                # ==================== Step 2：请求天气数据 ====================

                response = client.get(
                    WEATHER_URL,
                    params={
                        # 查询城市的经纬度
                        "latitude": place.latitude,
                        "longitude": place.longitude,

                        # 根据经纬度自动确定当地时区
                        "timezone": "auto",

                        # 查询今天、明天及后天的天气
                        "forecast_days": FORECAST_DAYS,

                        # 当前天气数据
                        "current": (
                            "temperature_2m,"
                            "relative_humidity_2m,"
                            "weather_code"
                        ),

                        # 每日天气预报数据
                        "daily": (
                            "weather_code,"
                            "temperature_2m_min,"
                            "temperature_2m_max,"
                            "precipitation_probability_max"
                        ),
                    },
                )

                # 校验 HTTP 状态码
                response.raise_for_status()

                # 解析天气响应
                data = response.json()

            # ==================== Step 3：构建位置信息 ====================

            # 明确返回目标城市及当地时区
            header = (
                f"{place.label}"
                f"（{data['timezone']}）"
            )

            # ==================== Step 4：处理当前天气 ====================

            if arguments.when == "now":

                now = data["current"]

                text = (
                    f"{now['time']} 当前，"
                    f"{_condition(now['weather_code'])}，"
                    f"{now['temperature_2m']:g}°C，"
                    f"相对湿度 {now['relative_humidity_2m']:g}%"
                )

            # ==================== Step 5：处理每日预报 ====================

            else:

                daily = data["daily"]

                # 获取目标日期对应的数组下标
                index = DAY_INDEX[arguments.when]

                # 提取当日最高降水概率
                rain = daily[
                    "precipitation_probability_max"
                ][index]

                # 构建天气预报内容
                text = (
                    f"{daily['time'][index]} 全天预报，"
                    f"{_condition(daily['weather_code'][index])}，"
                    f"{daily['temperature_2m_min'][index]:g}～"
                    f"{daily['temperature_2m_max'][index]:g}°C"
                )

                # 部分地区可能没有降水概率数据
                # 明确区分没有数据和降水概率为 0%
                if rain is not None:
                    text += f"，当日最高降水概率 {rain:g}%"

            # ==================== Step 6：返回工具结果 ====================

            return ToolResult(
                ok=True,
                content=(
                    f"{header}\n"
                    f"{text}\n"
                    "来源：Open-Meteo（https://open-meteo.com/）"
                ),
            )

        except httpx.TimeoutException:
            # 网络连接或请求超时
            return ToolResult(
                ok=False,
                content="天气服务请求超时",
            )

        except httpx.HTTPStatusError as exc:
            # 天气服务返回异常 HTTP 状态码
            return ToolResult(
                ok=False,
                content=(
                    "天气服务返回 HTTP "
                    f"{exc.response.status_code}"
                ),
            )

        except httpx.RequestError:
            # 网络连接失败、DNS 解析失败等
            return ToolResult(
                ok=False,
                content="天气服务连接失败",
            )

        except (
            ValueError,
            TypeError,
            KeyError,
            IndexError,
            AttributeError,
        ):
            # JSON 解析失败、响应字段缺失或数据格式异常
            return ToolResult(
                ok=False,
                content="天气服务数据缺失或格式异常",
            )