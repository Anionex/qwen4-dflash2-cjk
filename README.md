# Qwen4 DFlash2 CJK

面向中文、日文和韩文的 Qwen4-35B-A3B 投机解码草稿。项目以同一冻结教师对比两套公开初始化，验证中文收益以及英文、代码和长上下文的变化。草稿需要主模型提供词嵌入、输出头及五层特征。

- [实验约定与指标定义](docs/experiment.md)
- [研究笔记与实验取舍](docs/research-notes.md)
- [模型版本和文件校验值](configs/models.lock.json)
- [训练提示来源](data/sources.json) 和 [公开评测来源](data/public_sources.json)
- [未训练权重往返检查](evidence)
