# 潮汐·铸模（ChaoXi Foundry）部署指南（Linux）

> 适用版本：v1.6+。默认面向 Linux 服务器；macOS/Windows 仅建议开发使用。
> 相关文档：[快速开始](./guide/getting-started.md)、[自动化流水线设计](./automation-workflow-design.md)。

---

## 0. 选型建议

| 场景 | 推荐方式 | 说明 |
|---|---|---|
| 有 NVIDIA GPU，追求交付一致 | **Docker Compose + NVIDIA override** | 镜像自带 CUDA 版 torch，需宿主机装 nvidia-container-toolkit |
| 无 GPU / 只用 Jev 远程标注 | **Docker Compose（默认）** | 默认就是 CPU 安全配置 |
| AMD ROCm | **主机部署** | ROCm 运行时依赖宿主机 `/opt/rocm` 与匹配的 torch 轮子，容器路径不保证 |
| 需要本地大模型 / 频繁调依赖 | **主机部署 + systemd** | 与训练、SAM3 独立 venv 的兼容性最好 |
| 开发调试 | `./start.sh` | Vite 热更新，不是生产路径 |

两种方式都使用同一份 `backend/.env`，切换方式不需要改代码。

端口约定：

| 端口 | 用途 | 默认暴露 |
|---|---|---|
| 8080（Compose）/ 80（主机+nginx） | UI + API | 是 |
| 8000 | 后端 API | Compose 仅绑定 `127.0.0.1`；主机部署由 nginx 反代 |
| 8002 | SAM3 独立服务 | 仅容器/本机内部 |
| 5432 | PostgreSQL | 不对外暴露 |

---

## 1. Docker Compose

### 1.1 准备

```bash
cp .env.example .env
cp backend/.env.example backend/.env

# 必改：数据库密码；建议同时把 HTTP 端口改成未被占用的
vi .env

# 必配：Jev Key（或 OpenRouter Key），否则只能走本地模型
vi backend/.env
```

`backend/.env` 是应用配置的唯一来源；`.env` 只放 Compose 的端口、数据库和镜像参数。

> 从旧版 Compose 升级：项目名已从 `jev-autoyolo` 改为 `chaoxi-foundry`，数据卷前缀随之变化。
> 想继续使用旧卷，可在 `.env` 加 `COMPOSE_PROJECT_NAME=jev-autoyolo`；
> 否则请先备份，再把 `jev-autoyolo_*` 卷内容复制到 `chaoxi-foundry_*` 卷。

### 1.2 启动（CPU）

```bash
docker compose up -d --build
docker compose ps
curl -fsS http://127.0.0.1:8000/api/health
```

访问 `http://<host>:8080`。首次启动会执行 Alembic 迁移，健康检查有 90 秒的 `start_period`。

### 1.3 启动（NVIDIA GPU）

宿主机要求：

```bash
nvidia-smi
docker run --rm --gpus all nvidia/cuda:12.4.0-base-ubuntu22.04 nvidia-smi
```

第二条命令失败说明没装 [nvidia-container-toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)。

```bash
docker compose -f docker-compose.yml -f docker-compose.gpu-nvidia.yml up -d --build
```

override 会把 `DEVICE` 设为 `cuda` 并申请 GPU。验证：

```bash
docker compose exec backend python -c \
  "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

### 1.4 AMD ROCm

不推荐走 Compose：`python:slim` 基础镜像不含 ROCm 运行时，而 `rocm/pytorch` 镜像的 Python/torch 版本组合又与本项目的 `transformers==4.57.1` 约束强相关。AMD 请按第 2 节主机部署，`cli.py setup` 会自动检测 `/opt/rocm` 并安装 ROCm 版 torch。

若坚持容器化，需要自行基于 `rocm/pytorch` 构建，并至少满足：

- 传入 `TORCH_INDEX_URL`，或基础镜像已自带匹配的 torch；
- 挂载 `/dev/kfd`、`/dev/dri`，加入 `video`/`render` 组；
- 必要时设置 `HSA_OVERRIDE_GFX_VERSION`；
- 先跑通 `torch.cuda.is_available()` 再启动业务。

### 1.5 SAM3（可选）

SAM3 体积大且需要 HuggingFace gated 仓库权限：

```bash
# .env
INSTALL_SAM3=true
HF_TOKEN=hf_xxx
```

```bash
docker compose build backend
docker compose up -d
```

镜像内的 SAM3 使用独立 venv（`/app/sam3-venv`），模型缓存落在 `hf-cache` 卷。

### 1.6 日常运维

```bash
docker compose logs -f backend
docker compose exec backend alembic current
docker compose exec db psql -U postgres -d autolabeling

# 备份数据库（推荐，不依赖业务进程）
docker compose exec -T db pg_dump -U postgres -d autolabeling -Fc > backup.dump

# 升级代码后
docker compose up -d --build

# 停止但保留数据
docker compose down
# 连数据卷一起删（危险）
# docker compose down -v
```

数据卷：

| 卷 | 容器路径 | 内容 |
|---|---|---|
| `pgdata` | `/var/lib/postgresql/data` | PostgreSQL |
| `uploads` | `/app/uploads` | 上传的图片/视频 |
| `artifacts` | `/app/storage` | 导出、工具产物 |
| `training-runs` / `trained-models` | `/app/training_runs`、`/app/trained_models` | 训练过程与权重 |
| `model-cache` / `modelscope-cache` / `hf-cache` | `/app/model`、`/app/modelscope_models`、HF 缓存 | 本地模型 |
| `pretrained` / `external-models` | `/app/pretrained`、`/app/external_models` | 基础权重与外来模型 |
| `import-chunks` / `import-progress` | `/app/import_chunks`、`/app/import_progress` | 分片导入临时数据 |

---

## 2. 主机部署（推荐用于 AMD / 本地模型）

### 2.1 系统依赖（Ubuntu 22.04 / 24.04）

```bash
sudo apt update
sudo apt install -y \
  python3.12 python3.12-venv python3-pip \
  build-essential libpq-dev ffmpeg git nginx \
  postgresql postgresql-contrib

# Node.js 22 + pnpm
curl -fsSL https://deb.nodesource.com/setup_22.x | sudo -E bash -
sudo apt install -y nodejs
sudo corepack enable
sudo corepack prepare pnpm@latest --activate
```

AMD 另需安装 ROCm 驱动/运行时（参考官方文档），并确认：

```bash
rocm-smi
cat /opt/rocm/.info/version
```

### 2.2 数据库

```bash
sudo -u postgres psql <<'SQL'
CREATE USER jev WITH PASSWORD 'change-me';
CREATE DATABASE autolabeling OWNER jev;
SQL
```

写入 `backend/.env`：

```dotenv
DATABASE_URL=postgresql+psycopg2://jev:change-me@127.0.0.1:5432/autolabeling
```

> 不配置 `DATABASE_URL` 会退化为本地 SQLite，适合单机试用，不适合多人/生产。

### 2.3 安装与启动

```bash
git clone <repo> /opt/chaoxi-foundry
cd /opt/chaoxi-foundry

cp backend/.env.example backend/.env
vi backend/.env                     # 数据库、DEVICE、Jev Key、HF_TOKEN

./deploy.sh setup                   # venv + 依赖 + 迁移 + 前端构建
./deploy.sh doctor                  # 环境自检
./deploy.sh start
./deploy.sh status
```

默认 `./deploy.sh start` 用 **单 worker** 启动，这是刻意设计：任务中心、模型状态、训练队列都在进程内，多 worker 会导致状态分裂。

设置项：

| 变量 | 默认 | 说明 |
|---|---|---|
| `HOST` | `0.0.0.0` | 监听地址；配合 nginx 时可改 `127.0.0.1` |
| `BACKEND_PORT` | `8000` | 后端端口 |
| `DEPLOY_LOG` | `./deploy.log` | 日志文件 |
| `DEVICE` | 空 | `cuda`/`mps`/`cpu`/空=自动；AMD 也用 `cuda` |

### 2.4 systemd

```bash
sudo SERVICE_USER="$USER" ./deploy/install-systemd.sh
```

默认安装并启动 `chaoxi-foundry.service`，日志走 journald：

> 从旧版升级：先执行 `sudo systemctl disable --now jev-autoyolo.service`，再安装新服务。

```bash
systemctl status chaoxi-foundry
journalctl -u chaoxi-foundry -f
```

可选密钥文件（避免写进仓库）：`/etc/chaoxi-foundry.env`，权限 `600`。

> 使用 systemd 后，**不要再执行 `./deploy.sh start/stop/restart`**，两者会争抢
> 8000 端口，且 PID 文件不互通。日常操作改用：
>
> ```bash
> sudo systemctl restart chaoxi-foundry
> sudo systemctl status chaoxi-foundry
> journalctl -u chaoxi-foundry -f
> ```
>
> 升级时：
>
> ```bash
> git pull
> ./deploy.sh build
> cd backend && .venv/bin/pip install -r requirements.txt
> PYTHONPATH=. .venv/bin/alembic upgrade head
> sudo systemctl restart chaoxi-foundry
> ```

### 2.5 nginx 与 HTTPS

```bash
sudo cp deploy/nginx/chaoxi-foundry.conf /etc/nginx/sites-available/chaoxi-foundry
sudo ln -s /etc/nginx/sites-available/chaoxi-foundry /etc/nginx/sites-enabled/
sudo vi /etc/nginx/sites-available/chaoxi-foundry   # 改 server_name
sudo nginx -t && sudo systemctl reload nginx

sudo apt install -y certbot python3-certbot-nginx
sudo certbot --nginx -d label.example.com
```

模板已处理两件容易踩坑的事：

- `client_max_body_size 4096m`：否则数据集 zip / 视频上传会 413。
- SSE 路径关闭 `proxy_buffering`：否则任务进度、训练曲线、模型状态不会实时刷新。

### 2.6 防火墙

```bash
sudo ufw allow OpenSSH
sudo ufw allow 'Nginx Full'
sudo ufw enable
```

不要对公网开放 8000/8002/5432。

---

## 3. 配置速查

| 变量 | 作用 | 备注 |
|---|---|---|
| `DATABASE_URL` | PostgreSQL / SQLite | 生产必须显式配置 |
| `DEVICE` | 推理/训练设备 | 空=自动；AMD ROCm 用 `cuda` |
| `TYPESAFE_API_KEY` / `OPENROUTER_API_KEY` | Jev 渠道 | 二选一 |
| `JEV_PROVIDER` | `typesafe` / `openrouter` | 与 Key 对应 |
| `HF_TOKEN` | SAM3 gated 仓库 | 建议放 `/etc/chaoxi-foundry.env` |
| `ANNOTATION_ONLY` | 关闭训练入口 | 纯标注节点使用 |
| `CORS_ORIGINS` | 跨域白名单 | UI 与 API 同源时可保持默认 |
| `MAX_TOOL_UPLOAD_SIZE_MB` | 工具/数据集上传上限 | 要与 nginx 的 `client_max_body_size` 一致 |
| `MODEL_IDLE_TIMEOUT_SECONDS` | 本地模型闲置卸载 | 默认 600s |
| `INSTALL_SAM3` | 镜像内构建 SAM3 venv | 仅 Compose |
| `SHM_SIZE` | DataLoader 共享内存 | 训练大 batch 时调大 |

注意：

- Compose 的 `POSTGRES_PASSWORD` 会拼进 `DATABASE_URL`，请使用 URL 安全字符（字母/数字/`-`/`_`），或自行做百分号编码。
- `HF_TOKEN` 只会被读取进程环境。Compose 通过 `env_file` 注入容器环境；主机部署请放进 systemd 的 `EnvironmentFile=/etc/chaoxi-foundry.env` 或手动 `export`，写进 `backend/.env` 对 SAM3 子进程无效。

---

## 4. 备份与恢复

### 4.1 主机

```bash
./deploy.sh backup
# 自定义：BACKUP_DIR=/data/backups BACKUP_DIRS="uploads storage trained_models" ./deploy.sh backup
```

产物在 `backups/<timestamp>/`：

- `db.dump`（PostgreSQL custom format）或 `db.sqlite`
- `uploads.tar.gz`、`storage.tar.gz`
- `manifest.txt`（时间、git revision、目录列表）

恢复 PostgreSQL：

```bash
pg_restore --clean --if-exists -d "$DATABASE_URL" backups/<ts>/db.dump
```

恢复目录：

```bash
tar -xzf backups/<ts>/uploads.tar.gz -C backend/
```

### 4.2 Compose

```bash
docker compose exec -T db pg_dump -U postgres -d autolabeling -Fc > backups/db.dump
docker run --rm -v chaoxi-foundry_uploads:/data -v "$PWD/backups":/backup alpine \
  tar czf /backup/uploads.tar.gz -C /data .
```

卷名以 `docker volume ls` 为准（默认带 compose 项目前缀）。

---

## 5. 升级与回滚

```bash
git pull                      # 仅在你确认要升级时
./deploy.sh upgrade           # 依赖 + 迁移 + 前端构建 + 重启
./deploy.sh doctor
```

回滚：

1. `git checkout <上一个 tag/commit>`
2. 恢复升级前的数据库备份（迁移可能不可逆）
3. `./deploy.sh upgrade`

Compose：

```bash
git pull
docker compose up -d --build
```

升级前务必先 `./deploy.sh backup` 或 `pg_dump`。

---

## 6. 故障排查

| 现象 | 原因 | 处理 |
|---|---|---|
| 上传大文件 413 | nginx 限制 | `client_max_body_size` 调到 ≥ `MAX_TOOL_UPLOAD_SIZE_MB` |
| 任务进度不动、训练曲线不刷新 | 反代缓冲了 SSE | 对 `/api/v1/jobs/events`、`/model/events`、`/train/jobs/*/progress/stream` 关闭 `proxy_buffering` |
| 页面能开、API 502 | 后端未健康 | `./deploy.sh status` / `docker compose ps` / 看日志 |
| `Blocked request ... allowedHosts` | Vite 开发服务器限制 | 仅开发模式；生产用构建产物，不走 Vite |
| GPU 没被使用 | `DEVICE` 写错或 torch 不对 | `./deploy.sh doctor`；确认 `torch.cuda.is_available()`；AMD 看 `torch.version.hip` |
| 数据库连不上 | 密码/端口/权限 | `psql "$DATABASE_URL"`；检查 `pg_hba.conf` |
| 迁移落后 | 升级未执行 | `./deploy.sh upgrade` 或 `alembic upgrade head` |
| 重启后任务一直"运行中" | 进程被强杀 | 启动时会自动把遗留任务标记失败，重新发起即可 |
| SAM3 起不来 | 模型未下载 / 无 HF_TOKEN | 看 `docker compose logs backend`，确认已同意 gated 仓库 |
| 磁盘涨满 | 训练产物/模型缓存 | 清理 `training_runs`、旧 `trained_models`、HF 缓存；先做备份 |

自检命令：

```bash
./deploy.sh doctor
curl -fsS http://127.0.0.1:8000/api/health
curl -fsS http://127.0.0.1:8000/api/v1/config
```

---

## 7. 上线检查清单

- [ ] `POSTGRES_PASSWORD` / 数据库密码已改，且不在仓库里
- [ ] `backend/.env` 权限 `600`，属主为服务用户
- [ ] UI 走 HTTPS，HTTP 自动跳转
- [ ] 8000 / 8002 / 5432 不对公网开放
- [ ] nginx 上传上限与 `MAX_TOOL_UPLOAD_SIZE_MB` 一致
- [ ] SSE 路径关闭缓冲
- [ ] `./deploy.sh doctor` 全绿（警告需确认）
- [ ] 备份任务已配置，且做过一次恢复演练
- [ ] 服务配置为开机自启（systemd 或 `restart: unless-stopped`）
- [ ] 日志有轮转（systemd/journald 或 Compose `json-file` 限制）
