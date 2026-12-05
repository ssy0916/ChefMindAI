from fastapi import APIRouter, Depends, HTTPException
import alibabacloud_oss_v2 as oss
import os
from datetime import timedelta

from services.auth import get_current_user

router = APIRouter()

# 从环境变量中加载凭证信息，用于身份验证
credentials_provider = oss.credentials.EnvironmentVariableCredentialsProvider()

# 加载SDK的默认配置，并设置凭证提供者
cfg = oss.config.load_default()
cfg.credentials_provider = credentials_provider

# 方式一：只填写Region (推荐)
# 必须指定Region ID，SDK会根据Region自动构造HTTPS访问域名
cfg.region = 'cn-beijing'

# 使用配置好的信息创建OSS客户端
client = oss.Client(cfg)

OSS_BUCKET = os.getenv("OSS_BUCKET")


@router.get("/oss/presign")
def chat_endpoint(filename: str, user: dict[str, object] = Depends(get_current_user)):
    expected_prefix = f"users/{user['id']}/uploads/"
    object_name = filename.removeprefix(expected_prefix)
    if (
        not filename.startswith(expected_prefix)
        or not object_name
        or "/" in object_name
        or ".." in object_name
    ):
        raise HTTPException(
            status_code=403,
            detail="Upload keys must be scoped to the authenticated user.",
        )
    # 根据文件扩展名判断 Content-Type
    content_type_map = {
        "jpg": "image/jpeg",
        "jpeg": "image/jpeg",
        "png": "image/png",
        "gif": "image/gif",
        "webp": "image/webp",
    }
    ext = filename.split(".")[-1].lower() if "." in filename else "jpg"
    content_type = content_type_map.get(ext, "application/octet-stream")

    # 浏览器使用短时签名地址直接上传文件，避免图片内容经过应用服务器中转。
    pre_result = client.presign(oss.PutObjectRequest(
        bucket=OSS_BUCKET,
        key=filename,
        content_type=content_type,
    ), expires=timedelta(seconds=3600))
    read_result = client.presign(oss.GetObjectRequest(
        bucket=OSS_BUCKET,
        key=filename,
    ), expires=timedelta(seconds=3600))

    # 桶保持私有；另发一个有时效的读取地址，供模型处理图片。
    return {
        "uploadUrl": pre_result.url.strip('"'),
        "contentType": content_type,
        "accessUrl": read_result.url.strip('"'),
    }
