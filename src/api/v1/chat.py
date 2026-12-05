import json

from fastapi import APIRouter
from fastapi import Depends, HTTPException
from fastapi.responses import StreamingResponse

from common.logger import logger
from models.schemas import ChatRequest
from agents.personal_chef import clear_messages, get_messages, search_recipes
from services.auth import get_chat_thread, get_current_user, resolve_chat_thread

router = APIRouter()


@router.post("/chat/stream")
async def chat_endpoint(
    request: ChatRequest,
    user: dict[str, object] = Depends(get_current_user),
):
    thread = resolve_chat_thread(
        int(user["id"]),
        request.thread_id,
        request.knowledge_base_id,
    )

    def stream_events():
        try:
            for content in search_recipes(
                request.message,
                request.image_url,
                str(thread["graph_thread_id"]),
                int(thread["knowledge_base_id"]),
            ):
                # 每个 SSE 事件用空行结束，前端据此区分流中的消息帧。
                event = {"type": "token", "content": content}
                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
            yield f"data: {json.dumps({'type': 'done'})}\n\n"
        except Exception:
            logger.exception("Chat stream failed (thread_id=%s)", request.thread_id)
            # 流开始后无法再更改 HTTP 状态码，因此用 error 事件告知客户端失败。
            error = {"type": "error", "message": "生成失败，请检查模型配置或服务端日志。"}
            yield f"data: {json.dumps(error, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        stream_events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )

@router.get("/chat/messages")
async def get_chat_messages(
    thread_id: str,
    user: dict[str, object] = Depends(get_current_user),
):
    """获取历史消息"""
    thread = get_chat_thread(int(user["id"]), thread_id)
    messages = get_messages(str(thread["graph_thread_id"])) if thread else []
    return {"messages": messages}


@router.delete("/chat/messages")
async def clear_chat_messages(
    thread_id: str,
    user: dict[str, object] = Depends(get_current_user),
):
    """清空历史消息"""
    thread = get_chat_thread(int(user["id"]), thread_id)
    if thread is not None:
        clear_messages(str(thread["graph_thread_id"]))
    return {"success": True}