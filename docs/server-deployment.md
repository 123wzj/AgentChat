# AgentChat 服务器部署

本指南以 Ubuntu 22.04 上的单人实例为例。前端在开发机打包，服务器上的 Nginx 提供静态网页和 HTTPS。FastAPI 由 systemd 管理，关系数据保存在 SQLite，向量索引保存在 Chroma，上传文件保存在本地磁盘。模型推理由外部 API 提供。

| 项目 | 当前部署 |
|---|---|
| 代码仓库 | `123wzj/AgentChat` |
| 公网入口 | `https://116.62.141.237/` |
| 后端工作目录 | `/home/ecs-user/agentchat/src/backend` |
| 后端监听 | `127.0.0.1:7860`，单 Uvicorn worker |
| 前端静态目录 | `/var/www/agentchat` |
| 部署配置 | `/etc/nginx/conf.d/agentchat-public.conf`、`agentchat.service` |

以下命令使用当前部署的账号、目录和公网 IP。部署到另一台机器时，替换对应值。首次安装步骤面向空目录，现有实例的更新步骤见文末。

## 1. 构建前端并传到服务器

在已安装 Git 和 Node.js 22 的开发机执行。生产构建保持 `VITE_API_BASE_URL` 为空，浏览器会向当前页面所在域名发出 `/api/` 请求。

```powershell
git clone https://github.com/123wzj/AgentChat.git
Set-Location AgentChat/src/frontend
npm ci
npm run lint
npm run build
tar -czf agentchat-frontend.tar.gz -C dist .
scp agentchat-frontend.tar.gz ecs-user@116.62.141.237:~/
```

在服务器安装 Nginx 并发布静态文件。

```bash
sudo apt-get update
sudo apt-get install -y nginx git rsync python3-venv openssl
mkdir -p "$HOME/agentchat-frontend-stage"
tar -xzf "$HOME/agentchat-frontend.tar.gz" -C "$HOME/agentchat-frontend-stage"
test -f "$HOME/agentchat-frontend-stage/index.html"
sudo install -d -m 0755 /var/www/agentchat
sudo rsync -a --chmod=D755,F644 "$HOME/agentchat-frontend-stage/" /var/www/agentchat/
```

## 2. 安装并配置后端

在服务器安装 `uv`，然后拉取 fork 并按 `uv.lock` 安装运行依赖。若服务器拉取 GitHub 较慢，可以在开发机用 `git archive` 打包同一提交的源码，再用 `scp` 上传。当前服务器实例就是通过源码归档部署的。

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
```

```bash
git clone https://github.com/123wzj/AgentChat.git "$HOME/agentchat"
app="$HOME/agentchat"
mkdir -p "$app/.runtime"
export UV_PYTHON_INSTALL_DIR="$app/.runtime/python"
uv python install 3.12
cd "$app/src/backend"
uv export --locked --no-hashes --no-dev --no-emit-project -o "$app/.runtime/requirements.txt"
uv venv --python 3.12 "$app/.runtime/venv"
uv pip sync --python "$app/.runtime/venv/bin/python" "$app/.runtime/requirements.txt"
install -m 0600 agentchat/config.simple.yaml agentchat/config.local.simple.yaml
```

如果 PyPI 下载较慢，可以在 `uv pip sync` 命令上追加 `--default-index https://pypi.tuna.tsinghua.edu.cn/simple`。

编辑 `src/backend/agentchat/config.local.simple.yaml`。模型密钥和 Tavily 密钥填在服务器本地文件中。模型配置的 `base_url` 截止到 `/v1`，客户端会附加 `/chat/completions`。

```yaml
simple_mode: true
server:
  host: "127.0.0.1"
  port: 7860
database:
  url: "sqlite:///data/agentchat.db"
redis:
  endpoint: null
multi_models:
  chat_model:
    api_key: "REPLACE_WITH_MODEL_API_KEY"
    base_url: "https://coderapi.vip/v1"
    model_name: "gpt-6.2-sol"
tools:
  tavily:
    api_key: "REPLACE_WITH_TAVILY_API_KEY"
storage:
  mode: "local"
  local:
    path: "data/uploads"
    base_url: "https://116.62.141.237/uploads/"
rag:
  vector_db:
    mode: "chroma"
```

`storage.local.base_url` 是浏览器访问附件的地址，要和 Nginx 的 HTTPS 入口一致。知识库和长期记忆所需的 embedding、rerank 等服务按提供商另配，所需字段见 [简易配置](simple-config.md#模型继承与能力边界)。

### JWT 和 systemd

首次部署时生成随机 JWT 签名密钥，存放在 root 专用环境文件中。轮换密钥会使旧会话失效。

```bash
sudo install -d -m 0700 /etc/agentchat
sudo sh -c 'umask 077; set -C; { printf "AUTHJWT_SECRET_KEY="; openssl rand -hex 64; } > /etc/agentchat/jwt.env'
```

保存为 `/etc/systemd/system/agentchat.service`。

```ini
[Unit]
Description=AgentChat backend
After=network.target

[Service]
Type=simple
User=ecs-user
WorkingDirectory=/home/ecs-user/agentchat/src/backend
Environment=AGENTCHAT_CONFIG=agentchat/config.local.simple.yaml
Environment=PYTHONUTF8=1
Environment=PYTHONUNBUFFERED=1
EnvironmentFile=/etc/agentchat/jwt.env
ExecStart=/home/ecs-user/agentchat/.runtime/venv/bin/python -m uvicorn agentchat.main:app --host 127.0.0.1 --port 7860 --workers 1
Restart=on-failure
RestartSec=3
UMask=0077

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now agentchat.service
curl -fsS http://127.0.0.1:7860/health
```

首次启动会初始化 SQLite 数据表和默认资源。若健康检查暂未通过，用 `sudo journalctl -u agentchat -n 50 --no-pager` 查看启动进度。当前实例通过 `agentchat.service.d/10-jwt.conf` 加载相同的环境文件，重建时可按上面的完整单元配置。

## 3. 配置 HTTP 和签发 IP 证书

阿里云 ECS 安全组对公网 IPv4 放行入方向 TCP `80` 和 `443`，来源设为 `0.0.0.0/0`。`22` 用于 SSH 管理，可按管理员公网 IP 限制。后端 `7860` 以及曾用于首次注册的 `18090` 都只用于本机访问。

先创建 ACME 验证目录，再把下面的 HTTP server 块保存为 `/etc/nginx/conf.d/agentchat-public.conf`。

```bash
sudo install -d -m 0755 /var/www/agentchat-acme/.well-known/acme-challenge
```

```nginx
server {
    listen 80;
    server_name 116.62.141.237;

    location ^~ /.well-known/acme-challenge/ {
        root /var/www/agentchat-acme;
        try_files $uri =404;
    }

    location / {
        return 308 https://116.62.141.237$request_uri;
    }
}
```

```bash
sudo nginx -t && sudo systemctl reload nginx
sudo python3 -m venv /opt/agentchat-certbot
sudo /opt/agentchat-certbot/bin/python -m pip install 'certbot==5.10.0'
sudo /opt/agentchat-certbot/bin/python -c 'from certbot.main import main; raise SystemExit(main())' certonly \
  --non-interactive --agree-tos --register-unsafely-without-email \
  --webroot --webroot-path /var/www/agentchat-acme \
  --required-profile shortlived --ip-address 116.62.141.237 --cert-name agentchat-ip
```

Let’s Encrypt 给公网 IP 签发短期证书，证书文件位于 `/etc/letsencrypt/live/agentchat-ip/`。续期也用 HTTP 验证，所以保留 `80` 和 `/.well-known/acme-challenge/`。

## 4. 配置 HTTPS 和反向代理

签发成功后，把下面的 HTTPS server 块追加到同一个 Nginx 配置文件。

```nginx
server {
    listen 443 ssl http2;
    server_name 116.62.141.237;

    ssl_certificate /etc/letsencrypt/live/agentchat-ip/fullchain.pem;
    ssl_certificate_key /etc/letsencrypt/live/agentchat-ip/privkey.pem;
    ssl_protocols TLSv1.2 TLSv1.3;

    root /var/www/agentchat;
    index index.html;
    client_max_body_size 32m;

    location / {
        try_files $uri $uri/ /index.html;
    }

    location = /register {
        return 302 /login;
    }

    location = /api/v1/user/register {
        default_type application/json;
        return 403 '{"detail":"此实例已关闭注册，请使用已有账号登录。"}';
    }

    location /api/ {
        proxy_pass http://127.0.0.1:7860;
        proxy_http_version 1.1;
        proxy_set_header Host $host;
        proxy_set_header X-Forwarded-Proto $scheme;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_cookie_path ~^/$ "/; Secure; SameSite=Lax";
        proxy_buffering off;
        proxy_read_timeout 600s;
    }

    location /uploads/ {
        proxy_pass http://127.0.0.1:7860;
    }

    location = /health {
        proxy_pass http://127.0.0.1:7860;
    }
}
```

`try_files` 允许直接打开 `/login` 等前端路由。`proxy_pass` 保留 `/api/` 和 `/uploads/` 路径，`proxy_buffering off` 让对话的 SSE 事件即时到达浏览器。登录响应的 Cookie 通过 Nginx 加上 `Secure` 和 `SameSite=Lax`。

```bash
sudo nginx -t && sudo systemctl reload nginx
curl -I http://116.62.141.237/
curl -fsS https://116.62.141.237/health
```

从服务器外验证。HTTP 首页应返回 `308`，HTTPS 健康检查应返回 `{"status":"OK"}`。登录后上传小文件，检查返回的 URL 以 `https://116.62.141.237/uploads/` 开头，并能在浏览器访问。

### 首次注册和日常登录

AgentChat 会把首个注册账号设为管理员。首次部署时，本站通过 `127.0.0.1:18090` 的临时 Nginx 入口和 SSH 隧道来创建管理员，同时保持公网注册关闭。重建空实例时，可将下面的临时配置保存为 `/etc/nginx/conf.d/agentchat-private.conf`，再运行 `sudo nginx -t && sudo systemctl reload nginx`。

```nginx
server {
    listen 127.0.0.1:18090;
    server_name localhost;
    root /var/www/agentchat;
    index index.html;

    location / {
        try_files $uri $uri/ /index.html;
    }

    location /api/ {
        proxy_pass http://127.0.0.1:7860;
    }
}
```

在开发机的 PowerShell 里启动隧道。

```powershell
ssh -N -L 127.0.0.1:18090:127.0.0.1:18090 ecs-user@116.62.141.237
```

在 `http://127.0.0.1:18090/register` 建好账号并确认可以在 HTTPS 站点登录后，从 Nginx `conf.d` 移除临时站点配置，运行 `sudo nginx -t && sudo systemctl reload nginx`，再关闭 SSH 隧道。当前实例已完成这一步，日常使用直接打开 `https://116.62.141.237/login`。

## 5. 证书自动续期

创建 `/etc/letsencrypt/renewal-hooks/deploy/10-agentchat-nginx` 并设为可执行。证书更新后，Certbot 会运行它，让 Nginx 重新加载证书。

```sh
#!/bin/sh
set -eu
/usr/sbin/nginx -t -q
/usr/bin/systemctl reload nginx
```

保存 `/etc/systemd/system/agentchat-cert-renew.service`。

```ini
[Unit]
Description=Renew the AgentChat public IP certificate
After=network-online.target
Wants=network-online.target

[Service]
Type=oneshot
ExecStart=/opt/agentchat-certbot/bin/python -c "from certbot.main import main; raise SystemExit(main())" renew --cert-name agentchat-ip --quiet
```

保存 `/etc/systemd/system/agentchat-cert-renew.timer`。

```ini
[Unit]
Description=Check the AgentChat IP certificate for renewal every six hours

[Timer]
OnCalendar=*-*-* 00,06,12,18:00:00
Persistent=true
RandomizedDelaySec=15m

[Install]
WantedBy=timers.target
```

```bash
sudo chmod 0755 /etc/letsencrypt/renewal-hooks/deploy/10-agentchat-nginx
sudo systemctl daemon-reload
sudo systemctl enable --now agentchat-cert-renew.timer
systemctl list-timers agentchat-cert-renew.timer
sudo /opt/agentchat-certbot/bin/python -c 'from certbot.main import main; raise SystemExit(main())' renew \
  --cert-name agentchat-ip --dry-run --run-deploy-hooks \
  --non-interactive --agree-tos --register-unsafely-without-email
```

## 6. 更新现有实例和查看日志

1. 从 fork 选择一个提交，用该提交同时构建前端和准备后端源码。当前部署目录由源码归档解出，更新时可以继续上传 `git archive` 产物，在临时目录解压，再将受版本管理的源码覆盖到部署目录。
2. 更新前备份 `agentchat/config.local.simple.yaml`、`data/`、`vector_db/` 和存在时的 `memory_db/`。冷备可以先停后端再复制这些目录，确保 SQLite 和向量数据在同一时间点保存。同步后端源码时保留这些部署数据。
3. `uv.lock` 有变化时重新导出并同步依赖。发布前端 `dist/` 后重启 `agentchat`。修改 Nginx 配置时先 `nginx -t` 再 reload。然后复验公网 `/health`、登录和附件访问。

```bash
systemctl status agentchat nginx agentchat-cert-renew.timer --no-pager
sudo journalctl -u agentchat -n 80 --no-pager
sudo journalctl -u agentchat-cert-renew.service -n 30 --no-pager
sudo tail -n 50 /var/log/nginx/error.log
```
