# arxiv-trans

`arxiv-trans` 是一个面向 arXiv 论文的源码级翻译原型工具。

它的目标不是直接翻译 PDF，而是：

1. 下载 arXiv 的 LaTeX 源码
2. 识别主 `tex` 文件和依赖关系
3. 抽取需要翻译的自然语言片段
4. 保护公式、引用、命令、标签等高风险 LaTeX 结构
5. 调用大模型完成翻译
6. 将译文回写到原始 TeX 工程
7. 重新编译生成中文 PDF

当前版本更适合作为 `alpha / experimental` 开源项目使用。

## 当前能力

- 支持根据 `arXiv ID` 下载源码包并解压
- 支持识别主 `tex` 文件并构建 `\input / \include / \subfile` 依赖关系
- 支持抽取标题、章节标题、正文段落、图表标题等高价值文本
- 支持跳过公式、代码环境、参考文献等高风险区域
- 支持对数学、引用、未知宏等内容做占位保护
- 支持对部分内联文本宏保留结构、只翻译内部文本
- 支持调用任意兼容 `chat/completions` 的模型接口进行整篇翻译
- 支持结合 [AI Glossary in Mandarin](https://github.com/eugenesiow/ai-glossary-mandarin) 做术语约束
- 支持翻译结果校验、失败重试、断点续跑
- 支持回写 TeX 工程并本地编译 PDF
- 支持检测长行溢出等版面问题
- 提供一个简单的双栏 PDF 查看器，支持左侧原版英文 PDF、右侧本地中文 PDF 并排查看

## 当前命令

- `fetch <arxiv_id>`
  下载 arXiv 源码，解压到工作目录，并生成 `manifest.json`

- `inspect <project_dir>`
  检测主 `tex` 文件，输出候选入口和依赖图

- `extract <project_dir>`
  扫描 TeX 工程，输出结构化文本片段

- `prepare <project_dir>`
  对待翻译片段做预处理，生成保护后的文本、占位符和内联标记

- `translate <project_dir>`
  调用大模型翻译，自动校验占位符、断点续跑，并输出翻译结果 JSON

- `rewrite <project_dir> <translated_json> <output_dir>`
  复制原始工程，并将译文回写到新的 TeX 工程中

- `compile <project_dir>`
  编译改写后的 TeX 工程，生成 PDF 和编译日志

- `check-layout <project_dir>`
  分析编译日志中的版面问题，例如 `Overfull \hbox`

- `fix-layout <project_dir>`
  对当前已实现的版面问题做一轮自动修复，然后重新检查

## 工作流

推荐按下面的顺序使用：

```bash
python3 -m arxiv_trans fetch 2506.17188 --workdir ./workspace
python3 -m arxiv_trans inspect ./workspace/2506.17188/source
python3 -m arxiv_trans extract ./workspace/2506.17188/source --output ./workspace/segments.json
python3 -m arxiv_trans prepare ./workspace/2506.17188/source --output ./workspace/prepared.json
DEEPSEEK_API_KEY=... python3 -m arxiv_trans translate ./workspace/2506.17188/source --output ./workspace/translated.json --workers 4
python3 -m arxiv_trans rewrite ./workspace/2506.17188/source ./workspace/translated.json ./workspace/2506.17188-cn
python3 -m arxiv_trans compile ./workspace/2506.17188-cn
python3 -m arxiv_trans check-layout ./workspace/2506.17188-cn
```

## 翻译策略

这个项目的核心思路是：`程序保结构，模型管语言`。

### 1. 抽取阶段

工具会尽量抽取这些内容：

- `\title{...}`
- `\section{...}` / `\subsection{...}` / `\subsubsection{...}`
- `\caption{...}`
- 正文段落
- 列表项中的自然语言

默认会跳过这些内容：

- 数学环境，如 `equation`、`align`
- 代码环境，如 `verbatim`、`lstlisting`、`minted`
- 复杂图形环境，如 `tikzpicture`
- 参考文献环境

### 2. 保护阶段

`prepare` 会把文本转换成更适合大模型翻译的形式：

- `[[P*]]`
  用于保护引用、公式、未知宏、路径等不应被翻译的结构

- `[[M*_START]] ... [[M*_END]]`
  用于保留 `\emph{...}`、`\textbf{...}`、`\href{...}{...}` 等内联文本宏的结构，只翻译其内部文本

### 3. 翻译阶段

当前默认预设是：

- 提供商：`deepseek`
- 模型：`deepseek-chat`
- 术语表：[AI Glossary in Mandarin](https://github.com/eugenesiow/ai-glossary-mandarin)

但开源使用时并不要求必须使用 DeepSeek。当前支持三种方式：

- `--provider deepseek`
  使用 DeepSeek 预设

- `--provider openai`
  使用 OpenAI 预设

- `--provider compatible`
  使用任意兼容 `chat/completions` 的接口，例如代理服务、聚合网关或自建兼容层

`translate` 命令支持：

- 批量翻译多个片段
- 当批量结果破坏占位符时自动回退到单段翻译
- 对坏结果做结构修复重试
- 断点续跑
- 并发翻译

### 4. 校验阶段

每个翻译片段在回写前都会做结构校验，当前主要检查：

- 占位符和内联标记是否完整保留
- 恢复后是否还有残留 token
- 是否引入了额外 LaTeX 命令
- 是否出现明显的括号不平衡

### 5. 回写与编译

`rewrite` 会把译文写回原始工程副本中。

`compile` 会尝试自动使用本机可用的编译器，例如：

- `latexmk`
- `xelatex`
- `pdflatex`
- `lualatex`

## 依赖要求

### Python

- Python `>= 3.9`

### 翻译接口

`translate` 命令支持任意兼容 `chat/completions` 的接口。

#### 方式 1：DeepSeek

```bash
export DEEPSEEK_API_KEY=你的密钥
python3 -m arxiv_trans translate ./workspace/2506.17188/source \
  --output ./workspace/translated.json \
  --provider deepseek \
  --model deepseek-chat
```

#### 方式 2：OpenAI

```bash
export OPENAI_API_KEY=你的密钥
python3 -m arxiv_trans translate ./workspace/2506.17188/source \
  --output ./workspace/translated.json \
  --provider openai \
  --model 你的模型名
```

#### 方式 3：任意 OpenAI 兼容接口

```bash
export LLM_API_KEY=你的密钥
python3 -m arxiv_trans translate ./workspace/2506.17188/source \
  --output ./workspace/translated.json \
  --provider compatible \
  --api-base https://你的接口地址/v1 \
  --model 你的模型名
```

如果你的密钥不想放在默认环境变量里，也可以通过 `--api-key-env` 指定变量名。

额外可选环境变量：

```bash
export ARXIV_TRANS_MODEL=你的默认模型名
```

这样在 `--provider openai` 或 `--provider compatible` 时，如果没有显式传 `--model`，也可以直接复用这个默认值。

### LaTeX 编译环境

如果你希望在本地生成 PDF，需要安装 TeX 编译环境。

macOS 常见选择：

- `MacTeX`
- `BasicTeX`

Linux 常见选择：

- `TeX Live`

## 并排 PDF 查看

项目自带一个最小查看器：

- 左侧显示 arXiv 原版英文 PDF
- 右侧显示本地生成的中文 PDF

启动方式：

```bash
python3 -m http.server 8000
```

然后打开：

[http://localhost:8000/viewer/index.html](http://localhost:8000/viewer/index.html)

查看器文件在：

- [viewer/index.html](/Users/sakimi/Desktop/arxiv-trans/viewer/index.html)

## 测试

运行测试：

```bash
python3 -m unittest discover -s tests
```

## 当前状态

这个项目当前已经验证过多篇真实 arXiv 论文，能够跑通完整链路：

- 下载源码
- 抽取和保护可翻译文本
- 调用模型翻译
- 回写源码
- 编译生成中文 PDF

但它仍然是一个原型系统，主要限制包括：

- 不能保证所有 arXiv 论文都一次跑通
- 中文文本会改变换行和分页，无法保证与原文页码完全一致
- 某些复杂自定义宏、复杂表格、TikZ 内文本仍可能需要继续增强
- 少数论文仍可能出现长行溢出等版面问题

如果你要把它开源到 GitHub，建议把版本描述成：

- `v0.1.0`
- `alpha`
- `experimental`

## Demo 范围

当前仓库包含一个可用的最小 Demo：

- 可以输入英文 PDF 地址和中文 PDF 地址
- 可以将 arXiv 原版英文 PDF 与本地中文 PDF 并排显示
- 适合用来快速验证翻译结果是否可读、版面是否大致正常

但这个查看器目前仍然只是 Demo，不应被理解为完整前端产品。

## TODO

### 前端 / 查看器

- 支持直接输入 `arXiv ID`，自动生成左侧英文 PDF 地址
- 自动发现并加载本地生成的中文 PDF
- 增加 PDF 加载失败提示
- 增加更清晰的路径输入和状态展示
- 用 `pdf.js` 替换当前 `iframe` 方案，提升阅读体验
- 增加更适合 Demo 演示的工具栏和页面布局

### 翻译链路

- 增强术语一致性控制，支持论文级术语表和用户覆盖词表
- 继续提升复杂宏、复杂表格、TikZ 文本的处理能力
- 为更多不同模板的 arXiv 论文做回归测试
- 继续降低长行溢出、版面警告和局部排版异常

### 工程化

- 增加 `LICENSE`
- 补充更完整的 CLI 示例和配置说明
- 支持更明确的模型提供商配置说明
- 整理更适合公开仓库的发布说明

## 仓库建议提交内容

建议提交这些文件：

- `arxiv_trans/`
- `tests/`
- `viewer/`
- `README.md`
- `pyproject.toml`
- `.gitignore`

不要提交这些内容：

- `workspace/`
- 本地生成的 PDF、JSON、日志
- `.env`
- 任何 API key

## 开源前建议补充

如果准备公开到 GitHub，建议在推送前再补两项：

1. `LICENSE`
2. `pyproject.toml` 中的作者信息
