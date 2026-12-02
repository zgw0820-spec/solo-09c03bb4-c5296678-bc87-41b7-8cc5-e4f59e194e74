# 笔记续写服务（可中断恢复 / 动态合批）

一个用 FastAPI + NumPy 实现的词级文本生成试跑服务。内置**固定权重**的小型
RNN（权重由硬编码种子确定性生成，无需训练），按用户提供的**种子**采样生成
指定长度的 token。重点能力：

- 生成过程中可以随时插入新请求，动态**合批**；
- 同一输入「单跑」与「混跑」产出的 token 序列**逐 token 完全一致**；
- 进度持久化到 SQLite，网页凭**请求号 + 最后收到的序号**续读，不重号、不跳号；
- 服务重启后从已存进度接着生成，**不重算**任何已保存的 token，最终结果与
  全程不中断时逐个一致；
- 每生成 4 个 token 至少落盘一次（完成/停止时再强制落盘一次）；
- **提交停滞看门狗**：续写迟迟不刷新时，可在试跑页填入正在生成的请求号与
  落盘时限（毫秒）。首次等提交超时即冻结现场（最近 16 个解码步的 token 序号
  与实际批大小、已提交最大序号、正在保存进度的请求号），现场只存在内存中，
  SQLite 写锁未释放也能查看，且后续进度不会改写它；现场可落盘，重启后可查
  最近一份，保存失败时旧报告仍在、本次现场保留并可重试。

## 目录结构

```
app/
  vocab.py       固定词表与文本编解码
  model.py       固定权重 RNN（NumPy），保证与批次形状无关的位级确定性
  db.py          SQLite 持久层（请求 / token / 生成状态 / 看门狗报告）
  scheduler.py   后台单 worker：合批推进、按 4 token 落盘、重启恢复
  watchdog.py    提交停滞看门狗：采样计时、超时冻结现场、报告落盘
  main.py        FastAPI 应用工厂、JSON API 与试跑网页
scripts/
  build_weights.py    生成确定性权重文件 weights.npz
  smoke_real_server.py 对真实 uvicorn 进程的黑盒自测（混批/重启）
tests/           pytest：模型确定性、API、合批一致性、重启恢复
Dockerfile, docker-compose.yml
```

## 用 Docker Compose 启动

```bash
docker compose up --build
# 打开 http://localhost:8000
```

SQLite 数据库位于命名卷 `note-data:/data`，因此容器重启或重建后进度仍在。
健康检查访问 `GET /api/requests`。

网页上可以：

1. 输入提示词、种子、生成长度，提交后通过长轮询流式读取；
2. 在「断点续读」区填入请求号（如 `R000001`）和最后收到的序号，从该序号
   之后继续读取已保存的 token；
3. 连接中断（含服务重启）后，页面会按当前游标自动重连，不丢、不重、不跳；
4. 在「提交停滞看门狗」区填入正在生成的请求号和落盘时限（毫秒）后开启监控：
   - 每个新 token 从采样完成起计时；首次有 token 等待提交超过时限即触发，
     冻结现场，状态显示「已触发」；
   - 现场包含最近 16 个解码步各自的 token 序号与实际批大小、当时已提交的
     最大序号、以及当时正在尝试保存生成进度的请求号（若有）；
   - 现场只保存在看门狗自己的内存锁后，不经过 SQLite 锁，因此写锁未释放
     （写入受阻）时页面仍可随时「刷新现场」；冻结后的现场不会被后续进度改写；
   - 续写正常完成且未超时显示「未触发」；
   - 「保存现场」把现场写入 `watchdog_reports` 表，重启后自动加载最近一份；
     保存失败（如写锁被占）时上次报告仍可查、本次现场保留，可直接重试。

## HTTP API

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| POST | `/api/generate` | 入参 `{prompt, seed, length}`，返回 `request_id` |
| GET  | `/api/requests/{id}` | 查状态与已保存 token 数 |
| GET  | `/api/requests/{id}/tokens?after_seq=N&wait=S` | 读 `seq > N` 的已存 token；`wait` 为长轮询秒数（内部上限 10s） |
| GET  | `/api/requests` | 列出全部请求 |
| POST | `/api/watchdog/arm` | 入参 `{request_id, deadline_ms}`（时限 1–600000 毫秒），开启/重置监控；未知请求号返回 404 |
| GET  | `/api/watchdog` | 查看看门狗状态与冻结现场（纯内存读，不占 SQLite 锁） |
| POST | `/api/watchdog/save` | 把触发现场落盘；无现场返回 409，写入失败返回 500 且现场保留 |

token 序号 `seq` 从 1 开始连续编号。续读只需要把上一次收到的最大 `seq`
作为 `after_seq` 传回即可。

## 确定性设计要点（为什么单跑和混跑一致）

- 所有线性层都用**显式特征轴归约**
  `np.sum(x[..., :, None] * W, axis=-2)`，而不是 `dot/matmul`，累加顺序
  只取决于特征维、与批次维无关；偏置显式 reshape 成 `(1, O)`，避免
  `(B,O)+(O,)` 广播在不同 B 下走不同的成对加法路径。
- 单请求就是批次大小为 1 的同一条代码路径，不存在两套实现。
- 每个请求持有独立的 `numpy.random.Generator`，每个生成 token 只调用一次
  `choice`；合批/插入/退出都不会触碰其他请求的 RNG 状态。
- 提示词只做前向（不采样、不消耗 RNG），因此生成流是 `(种子, 提示词)`
  的纯函数。

## 持久化与恢复

- 三张表：`requests`（请求参数与状态）、`tokens`（按 `(request_id, seq)`
  主键，天然防重号）、`gen_state`（RNG 状态 pickle、RNN hidden、上一 token、
  下一序号）。另有 `watchdog_reports` 表单独存放看门狗冻结现场，与生成写入
  共用同一把库锁——写锁被占时报告保存会失败并返回 500，但内存现场不受影响、
  可重试；重启时加载该表最近一行作为「最近一份现场」。
- 落盘在单条事务里完成 token 写入、状态更新和状态机切换，读到的快照不会
  出现「状态已 done 但 token 没写完」。
- 重启时对仍是 `running` 的请求，从 `gen_state` 重建 RNG/hidden/prev，从
  `next_seq` 继续；崩溃时未落盘的在途 token（不足 4 个）会从上个检查点重新
  生成，已保存的 token 永不重算。

## 本地自测（无 Docker 时）

依赖安装到独立目录后：

```bash
python scripts/build_weights.py app/weights.npz
PYTHONPATH=<依赖目录> python -m pytest tests/
SMOKE_PYLIBS=<依赖目录> python -I scripts/smoke_real_server.py
```

`smoke_real_server.py` 会真实拉起/杀掉 uvicorn 子进程，覆盖：单跑/混批
token 一致性、游标续读、生成中途重启、以及三次连续重启后的逐 token 一致性。

## 可调环境变量

| 变量 | 默认 | 说明 |
| --- | --- | --- |
| `APP_DATA_DIR` | `/data` | SQLite 存放目录 |
| `APP_WEIGHTS_PATH` | 应用目录下 `weights.npz` | 固定权重文件 |
| `APP_TICK_INTERVAL` | `0.05` | 每个批次步的间隔秒数（自测可调慢以便中途杀进程） |
