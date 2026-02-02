# AlphaGPT 快速启动指南

本文档将帮助你从零开始配置并运行 AlphaGPT 系统。

## 1. 环境准备

确保你的系统已安装：
- **Python**: 3.10 或 3.11 (推荐)
- **PostgreSQL**: 数据库服务
- **Git**

### 克隆项目
```bash
git clone https://github.com/imbue-bit/AlphaGPT.git
cd AlphaGPT
```

## 2. 安装依赖

```bash
# 1. 创建虚拟环境 (可选但推荐)
python3 -m venv venv
source venv/bin/activate  # Mac/Linux
# .\venv\Scripts\activate # Windows

# 2. 安装 Python 依赖
pip install -r requirements.txt
```

## 3. 配置文件 (.env)

复制示例配置文件并填入你的信息。

```bash
cp .env.example .env
```

打开 `.env` 文件，修改以下关键项：

*   **数据库配置** (`DB_USER`, `DB_PASSWORD`, 等): 填入你本地 Postgres 的信息。
*   **BIRDEYE_API_KEY**: 必须项！去 [Birdeye](https://birdeye.so/) 申请一个免费 Key。
*   **SOLANA_PRIVATE_KEY**: 仅实盘需要。**强烈建议**使用一个小资金的新钱包进行测试。

## 4. 初始化数据库

运行除了数据库表结构的脚本：

```bash
python setup_db.py
```

如果看到 `Schema initialization complete` 字样，说明数据库配置成功。

## 5. 运行项目

AlphaGPT 分为三个阶段运行：

### 第一阶段：数据积累 (Data Pipeline)
开始抓取数据并存入数据库。**注意**：在进行策略训练前，你需要至少积累几天的数据，或者修改配置拉取历史数据。

```bash
# 运行数据管线
python -m data_pipeline.run_pipeline
```
*日志会显示正在拉取 SOL 链上热门代币的价格信息。*

### 第二阶段：策略挖掘 (Model Core)
当你数据库里有足够数据（比如 7 天以上）后，可以运行模型来“寻找”赚钱的公式。

```bash
# 训练并生成最佳策略文件
python -m model_core.alphagpt
```
*运行成功后，会在根目录生成 `best_meme_strategy.json`。*

### 第三阶段：实盘/模拟盘 (Strategy Manager)
有了策略文件后，就可以启动实盘引擎了。

```bash
# 启动策略管理器
python -m strategy_manager.runner
```
*它会加载 `best_meme_strategy.json`，实时监控市场，满足条件时自动调用 Execution 模块下单。*

---

## 常见问题

*   **ImportError**: 确保你在项目根目录下运行命令 (例如 `python -m data_pipeline.run_pipeline`)，而不是进入子目录运行。
*   **Database Error**: 检查 Postgres 服务是否开启，以及 `.env` 里的密码是否正确。
*   **Missing API Key**: Birdeye Key 是必须的，否则无法获取行情数据。

祝交易愉快！
