# 数据库快照

`autolabeling.db` 是 2026-11-25 的 SQLite 快照，包含项目、检测记录、训练任务、任务历史等数据。

**API Key 已全部清空**，避免把真实密钥写入 Git 历史。首次使用后请在「设置 → 模型接入」重新填写。

恢复：

```bash
cp backend/data/autolabeling.db backend/autolabeling.db
```

或在 `backend/.env` 中指定：

```dotenv
DATABASE_URL=sqlite:///./data/autolabeling.db
```

> 快照是二进制文件，后续更新数据库后需要重新生成，不建议在运行时直接覆盖正在使用的库。
