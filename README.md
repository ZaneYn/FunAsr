# voice2Text

批量音频转文字工具，支持说话人分离。基于 FunASR 本地运行。

## 安装

```bash
pip install -r requirements.txt
```

需要 Python >= 3.8，推荐有 NVIDIA GPU。

## 使用

```bash
# 转写单个文件
python main.py voices/call001.mp3

# 批量转写整个文件夹
python main.py voices/ -o output/

# 指定选项
python main.py voices/ -o output/ --lang en --no-speaker --device cpu
```

## 参数

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `input` | 输入文件或文件夹路径 | 必需 |
| `-o, --output` | 输出目录 | `./output` |
| `--lang` | 语言 (zh/en) | `zh` |
| `--no-speaker` | 禁用说话人分离 | False |
| `--device` | cuda / cpu | 自动检测 |

## 输出

每个音频文件生成：
- `文件名.json` — 结构化数据（时间戳、说话人、文本）
- `文件名.txt` — 可读的会议纪要格式

另外生成汇总文件：
- `summary.json` / `summary.txt`

## 支持格式

mp3, aac, wav, m4a, flac, ogg
