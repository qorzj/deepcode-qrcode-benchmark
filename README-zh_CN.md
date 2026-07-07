# deepcode-qrcode-benchmark

[English README](README.md)

这是一个小型、可复现的 benchmark，用来展示在一个真实且有难度的 Python 需求上，**Deep Code + DeepSeek + `/plan` 模式**在本仓库中产出的结果优于 **Claude Code + DeepSeek**。

这个任务不是demo示例，而是一个比较完整的工程问题：只依赖 Python 标准库、Pillow (`PIL`) 和 `numpy`，实现二维码识别算法，并跑通仓库里的图片测试用例。

## Benchmark 结论

| Agent 组合 | 提交的方案 | 图片用例结果 |
| --- | --- | --- |
| Deep Code + DeepSeek + `/plan` 模式 | `deepcode_solution/qrdecoder.py` | 4 张图片全部通过 |
| Claude Code + DeepSeek | `claudecode_solution/qrcode_decoder.py` | 4 张图片均返回 `None` |

这不是一个通用排行榜，而是一个针对单个高难度软件工程需求的具体记录。代码、测试图片和 Deep Code 会话记录都保留在仓库中，方便复查和重现。

## 原始需求

> 在只依赖标准库 + PIL + numpy 的情况下，用 Python 语言写一个二维码识别算法，并且测试通过，跑通我提供的几张图片测试用例。

Deep Code 运行过程中确认的实现范围是：

- 支持 QR Code 版本 1-6
- 只输出解码后的文本
- 以 Byte 模式为主，同时支持 Numeric 和 Alphanumeric 模式
- 依赖限制为 Python 标准库、Pillow 和 numpy

## 仓库结构

```text
.
├── deepcode_solution/
│   ├── qrdecoder.py       # Deep Code 方案
│   └── test_decode.py     # Deep Code 运行时留下的原始测试脚本
├── claudecode_solution/
│   └── qrcode_decoder.py  # Claude Code 方案
├── test_data/
│   ├── 1.png
│   ├── 2.png
│   ├── 3.png
│   └── 4.jpg
├── 24e9cfa1-2bed-4bac-a53b-e5143b130c0d.jsonl  # Deep Code 会话记录
├── LICENSE
├── README.md
└── README-zh_CN.md
```

## 复现对比结果

观测到的结果：

```text
== Deep Code ==
1.png: 'https://www.douban.com'
2.png: 'https://binfer.net/share/how-to-use'
3.png: 'whosyourdad'
4.jpg: 'https://chat.deepseek.com/'

== Claude Code ==
1.png: None
2.png: None
3.png: None
4.jpg: None
```

## License

见 [LICENSE](LICENSE)。
