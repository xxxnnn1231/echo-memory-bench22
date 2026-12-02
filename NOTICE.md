# 来源与许可

回声记忆的存储、抽取和时间处理源自本项目的日常版 v1.9.3-daily22.8。该版本安装包的 SHA-256 为 9856fdbdd5d8d3f28fd32a99e97f46a6a09ff88dea32855527a8a1bfa011eb28。后续版本对日期、去重和计数做了修订。本项目自有源码按根目录 MIT LICENSE 发布。当前分支所用的发布基线及其安装包校验值见 MODEL-MANIFEST.json。


独立评测使用主办方发布的 [Bench 2.2](https://github.com/Ornn8/chat-memory-benchmark/tree/23e44f3880ad665622c895d5a11d82439acf1a57/benchmark-2.2)，评测程序和题库由主办方单独提供。

中文分词词频表采用 Sun Junyi 的 Jieba 通用词典（MIT）。原版权声明和许可证随词典存放在 competition/echo_competition/word_data/LICENSE.txt。分词与检索代码由本项目实现。[词典来源](https://github.com/fxsjy/jieba/blob/67fa2e36e72f69d9134b8a1037b83fbb070b9775/jieba/dict.txt)

本地推理由 llama.cpp b12816 提供，采用 MIT 许可。许可原文见 model_service/LLAMA-CPP-LICENSE.txt。

原文向量采用 Qwen 团队发布的 Qwen3-Embedding-4B 和官方 Q4_K_M GGUF，许可为 Apache-2.0。量化修订与 SHA-256 分别记录在 MODEL-MANIFEST.json 和 model_service/passage-assets.json。[原始模型](https://huggingface.co/Qwen/Qwen3-Embedding-4B) · [官方量化权重](https://huggingface.co/Qwen/Qwen3-Embedding-4B-GGUF)

本分支修改了本项目存储核心的话题禁谈解析：独立指令结束后单独的表情不作为话题名，原有禁止记录的要求保持有效。

本版修正中文物件交接记录中紧随逗号的包装位置被当成人名而截去的问题。



本版不分发 NumPy wheel、原生推理后端或模型权重。请从列明的固定上游来源获取并按各自许可使用。NumPy 安装文件由 PyPI 提供；其所含运行库的许可证和声明在 wheel 内。项目 MIT 不替代第三方条款。

CPU 和 CUDA 示例使用 llama.cpp b12816。可选 CUDA 运行库由上游单独提供，按 NVIDIA 运行库条款使用。
