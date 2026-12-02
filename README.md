# 榆忆 · Bench 2.2 独立记忆系统 v0.37.15-rc.1

榆忆原名「回声记忆」。[报名时的源码](https://github.com/xxxnnn1231/echo-memory-bench22/tree/eb82702195f8a07f590be42ebafd2e5e678ff2cd)和[经过完整公开 Dev 测试的轻量安装包](https://raw.githubusercontent.com/xxxnnn1231/echo-memory-bench22/c226dda64475e6a9a921f83a788726829857b9e6/echo-memory-bench22-v0.37.8-rc.1%2Bslim.1.zip)保留原名。安装包的 SHA-256 是 `148bc9cea1229b1aeeb2e8aefe3307fd7dd38962c0b31a8d868a6143a295a5e3`。

这是主办方 Bench 2.2 `System` 接口的轻量源码包，入口 `echo-memory-comp-single-encoder`。它从已写入的对话中检索原话，只用一个本地 4B 向量模型。答题和判分由评测方提供。

**主办方可在 CPU、CUDA 或 Vulkan 上提供同一个本地千问服务。** [离线安装与预检](安装与验证.md)列出了分平台的预置文件和校验方法。 离线评测不下载依赖。若没有环境准备环节，请先与网关操作者确认。

回看旧时间点会使用当时已完成的向量批次。检索时只统计有权读取的原段。个人资料追问保留当轮问法及相应历史原话。

默认 `bench.py` 在独立进程里运行记忆系统，使用不含评测令牌、供应商密钥、题库路径和代理配置的环境。工作进程只接收逐轮历史、当前问题、逻辑时间与截止轮；它请求的本地向量由评测侧适配器用参赛身份转交官方网关。网关操作者设置 `BENCH22_LOCAL_URL`；评测进程设置 `OPENAI_BASE_URL`。模型服务运行账户不设置 `BENCH22_EVAL_TOKEN`。

自定义评测驱动时，将本仓库 `competition/` 加入模块路径，使用：

```python
from echo_entry import registered_entry
from bench22.systems import REGISTRY

with registered_entry(REGISTRY) as system_name:
    # 在这个上下文中用 system_name 运行主办方的驱动程序。
    ...
```

[接口与账本说明](离线安装与评测.md) · [模型清单](MODEL-MANIFEST.json) · [来源与许可](NOTICE.md)

每次独立评测请使用新的运行编号，预检另用一个编号。启动器会在模型预检前检查已有记录。完整性检查与同题参照的要求见离线评测说明。

原话在写入时建立词索引。查询重用可见原句的词；书名大小写和表情会保留原话的匹配方式。模型、网关与安装方法见上文。

提醒是否说过以已写入的助手发言为依据。对外举例涉及他人私事时，记忆系统可以不附带私人聊天原文。

较长的原话材料中，系统可把与当前提问直接相关的完整对话和紧邻的改口移到前面，保留出处、日期和其余引文。

多个日期的聊天摘录可以按发言当地日期分组，保留双方原话、时刻和出处。生成对外流转的人员资料时避免带出私人细节。日程会区分当日的回顾和仍待履行的约定。

当前检出支持从同一段原话中分开处理普通物品和私人联系方式。回看过去时按当时已经可见的向量批次查询。
