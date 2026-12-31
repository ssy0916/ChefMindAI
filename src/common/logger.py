"""统一日志配置：所有服务日志输出到 stdout，由 Docker / 进程管理器收集。

格式：时间 - 级别 - 模块 - 消息（例如
`2026-12-31 23:20:01,123 - INFO - document_ingestion - Indexed document ...`）。
日志级别由环境变量 LOG_LEVEL 控制，默认 INFO；排查问题时可临时设为 DEBUG。
"""

import logging
import os
import sys

# 配置日志格式：时间 - 级别 - 模块 - 消息
LOG_FORMAT = "%(asctime)s - %(levelname)s - %(name)s - %(message)s"


def setup_logging(level: str | None = None) -> None:
    resolved_level = (level or os.getenv("LOG_LEVEL", "INFO")).strip().upper() or "INFO"
    logging.basicConfig(
        level=resolved_level,
        format=LOG_FORMAT,
        handlers=[
            logging.StreamHandler(sys.stdout),  # 输出到控制台（容器日志统一采集）
            # logging.FileHandler("app.log")    # 如需落盘可开启并挂载日志卷
        ],
    )


# 创建一个全局的 logger 实例
logger = logging.getLogger("personal_chef")
