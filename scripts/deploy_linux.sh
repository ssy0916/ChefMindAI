#!/usr/bin/env bash
# ChefMind AI Linux 生产部署脚本（Docker Compose + Nginx 统一入口）
#
# 用法：
#   ./scripts/deploy_linux.sh            # 校验配置 -> 构建 -> 启动 -> 健康检查
#   ./scripts/deploy_linux.sh --config   # 仅校验配置（不启动）
#   ./scripts/deploy_linux.sh --logs     # 查看服务日志
#   ./scripts/deploy_linux.sh --down     # 停止并移除容器（保留数据卷）
#
# 安全约束：
#   - 拒绝使用 .env.example 占位符或过短密钥部署
#   - 生产 compose 只发布 Nginx 端口，PostgreSQL / FastAPI / Worker 仅内部网络可达
#   - 请勿把 .env 提交到版本库；公开部署前替换所有默认/演示凭据
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

COMPOSE_FILE="docker-compose.prod.yml"
ENV_FILE=".env"

die() { echo "[ERROR] $*" >&2; exit 1; }
info() { echo "[INFO] $*"; }

[[ -f "$ENV_FILE" ]] || die "缺少 .env，请先执行：cp .env.example .env 并填写配置"
command -v docker >/dev/null 2>&1 || die "未找到 docker"
docker compose version >/dev/null 2>&1 || die "未找到 docker compose 插件"

# 读取 .env 中的指定键（忽略注释与空行）
env_value() {
  local key="$1"
  grep -E "^${key}=" "$ENV_FILE" | tail -n 1 | cut -d= -f2- | tr -d '\r' || true
}

validate_env() {
  local postgres_password redis_password jwt_secret http_port
  postgres_password="$(env_value POSTGRES_PASSWORD)"
  redis_password="$(env_value REDIS_PASSWORD)"
  jwt_secret="$(env_value JWT_SECRET_KEY)"
  http_port="$(env_value HTTP_PORT)"

  [[ -n "$postgres_password" ]] || die "POSTGRES_PASSWORD 不能为空"
  [[ "$postgres_password" != *"replace-with"* && "$postgres_password" != "wms" && "$postgres_password" != "postgres" ]] \
    || die "POSTGRES_PASSWORD 仍为默认/占位值，请更换为强密码"
  [[ -n "$redis_password" ]] || die "REDIS_PASSWORD 不能为空"
  [[ "$redis_password" != *"replace-with"* && "$redis_password" != "redis" ]] \
    || die "REDIS_PASSWORD 仍为默认/占位值，请更换为强密码"
  [[ ${#redis_password} -ge 8 ]] || die "REDIS_PASSWORD 至少需要 8 个字符"
  [[ "$redis_password" != *"@"* && "$redis_password" != *":"* && "$redis_password" != *"/"* ]] \
    || die "REDIS_PASSWORD 不能包含 @ : / 等会破坏 REDIS_URL 的字符"
  [[ ${#jwt_secret} -ge 32 ]] || die "JWT_SECRET_KEY 至少需要 32 个字符"
  [[ "$jwt_secret" != *"replace-with"* ]] || die "JWT_SECRET_KEY 仍为占位值，请更换"
  if grep -qE "^DEFAULT_ACCOUNT_PASSWORD=(.+)$" "$ENV_FILE"; then
    info "检测到 DEFAULT_ACCOUNT_USERNAME/PASSWORD：公开部署请勿启用或复用演示账号密码"
  fi
  info "环境变量校验通过（HTTP_PORT=${http_port:-80}，密钥不打印）"
}

case "${1:-}" in
  --config)
    validate_env
    docker compose -f "$COMPOSE_FILE" config >/dev/null
    info "docker compose 配置有效"
    exit 0
    ;;
  --logs)
    docker compose -f "$COMPOSE_FILE" logs -f --tail=200
    exit 0
    ;;
  --down)
    docker compose -f "$COMPOSE_FILE" down
    info "服务已停止（数据卷 postgres_data / redis_data / chef_uploads 保留）"
    exit 0
    ;;
  "")
    ;;
  *)
    die "未知参数：$1（可选 --config / --logs / --down）"
    ;;
esac

validate_env
info "构建镜像..."
docker compose -f "$COMPOSE_FILE" build

info "启动服务..."
docker compose -f "$COMPOSE_FILE" up -d

HTTP_PORT_VALUE="$(env_value HTTP_PORT)"
HTTP_PORT_VALUE="${HTTP_PORT_VALUE:-80}"
info "等待 Nginx 健康检查（最长 120s）..."
for _ in $(seq 1 40); do
  if curl -fsS "http://127.0.0.1:${HTTP_PORT_VALUE}/health" >/dev/null 2>&1; then
    info "服务已就绪：http://<服务器IP>:${HTTP_PORT_VALUE}"
    docker compose -f "$COMPOSE_FILE" ps
    exit 0
  fi
  sleep 3
done

docker compose -f "$COMPOSE_FILE" ps
docker compose -f "$COMPOSE_FILE" logs --tail=80 app nginx
die "健康检查超时，请检查上方日志"
