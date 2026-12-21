# 测试套件

VideoCaptioner 的 CLI、字幕、ASR、配音和发布测试。以下命令在仓库根目录运行。

## 离线测试

依赖由 `pyproject.toml` 和 `uv.lock` 管理，开发依赖默认包含 pytest、ruff 和 pyright。

```bash
uv sync --frozen --python 3.12
uv run python scripts/test_offline.py
```

该入口自动收集整个 tests/ 目录，包括 Qt、模拟 LLM 和 L1–L4 联合离线测试。它在收集前清理继承的服务配置并阻断网络 socket、DNS 查询和 UDP 发送，Qt 使用 offscreen 平台。integration 和 slow 只排除已分类的真实服务或本地模型测试，失败直接返回非零退出码。CI 和发布前质量检查调用同一入口。

目录范围、依赖和排除原因见[离线门禁分类](OFFLINE.md)。Windows asyncio 所需的 socketpair 内部回环连接允许使用，其他回环服务连接仍被阻断。

文档本地链接和命令目标可单独检查：

```bash
uv run pytest tests/test_cli/test_setup_docs.py -q
```

## 📁 测试文件

```
tests/test_translate/
├── test_google_translator.py   # Google 翻译器（免费 API）
├── test_bing_translator.py     # Bing 翻译器（免费 API）
├── test_llm_translator.py      # LLM 翻译器（需要 API 密钥）
└── test_deeplx_translator.py   # DeepLX 翻译器（可选）
```

## 🚀 运行测试

### 翻译服务测试（需要网络）

```bash
# Google + Bing 翻译器（无需 API Key，需要外部服务）
uv run pytest tests/test_translate/test_google_translator.py tests/test_translate/test_bing_translator.py -v
```

### 翻译模块测试（包含需要 API 密钥的服务测试）

```bash
# 1. 配置环境变量
export OPENAI_BASE_URL=https://api.openai.com/v1
export OPENAI_API_KEY=sk-your-key

# 2. 运行所有测试
uv run pytest tests/test_translate/ -v
```

### 运行特定测试

```bash
# 只运行 Google 翻译器
uv run pytest tests/test_translate/test_google_translator.py::TestGoogleTranslator::test_translate_simple_text -v

# 跳过需要 API 的测试
uv run pytest tests/test_translate/ -m "not integration" -v
```

## ⚙️ 环境变量

### 本地开发

创建 `.env` 文件（已在 .gitignore 中）：

```bash
# LLM 翻译器测试（必需）
OPENAI_BASE_URL=https://api.openai.com/v1
OPENAI_API_KEY=sk-your-api-key

# DeepLX 翻译器测试（可选）
DEEPLX_ENDPOINT=https://api.deeplx.org/translate
```

### CI/CD

GitHub Actions 中通过 **Settings → Secrets** 配置：

- `OPENAI_BASE_URL`
- `OPENAI_API_KEY`
- `DEEPLX_ENDPOINT`（可选）

仓库当前 CI 命令见 [GitHub Actions 工作流](../.github/workflows/ci.yml)。本地完整离线测试使用本页顶部的命令。

## 📊 测试结果示例

```
=================== 6 passed, 6 skipped ===================

✅ test_google_translator.py    3 passed
✅ test_bing_translator.py      3 passed
⏭️ test_llm_translator.py       4 skipped (no API key)
⏭️ test_deeplx_translator.py    2 skipped (no endpoint)
```

## 🐛 常见问题

### 测试被跳过

**原因**: 缺少环境变量

**解决**:

```bash
export OPENAI_BASE_URL=...
export OPENAI_API_KEY=...
```

### ImportError

**原因**: 缺少依赖

**解决**:

```bash
uv sync --frozen --python 3.12
```

### 翻译测试失败

**原因**: 免费 API 可能不稳定或有频率限制

**解决**:

- Google/Bing 测试失败是正常的（免费服务）
- 等待几分钟后重试
- 只运行 LLM 测试（更稳定）

## 📝 添加新测试

```python
# tests/test_translate/test_my_translator.py
import pytest
from videocaptioner.core.translate.my_translator import MyTranslator

@pytest.mark.integration
class TestMyTranslator:
    @pytest.fixture
    def translator(self, target_language):
        return MyTranslator(
            thread_num=2,
            batch_num=5,
            target_language=target_language,
            update_callback=None,
        )

    def test_translate(self, translator, sample_asr_data):
        result = translator.translate_subtitle(sample_asr_data)
        assert len(result.segments) == len(sample_asr_data.segments)
        for seg in result.segments:
            assert seg.translated_text  # 确保有翻译结果
```

## 🔗 相关文档

- [CI 工作流](../.github/workflows/ci.yml)
- [贡献指南](../docs/dev/contributing.md)
- [ASR 测试指南](test_asr/README.md)
