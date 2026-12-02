# 建模推荐技术索引

## 步数怎么决定

通用推荐器每轮在同一个 decoder-only Transformer 上预测下一条 CAD 指令。训练为完整历史追加 `OP.FINISH`。推断从可调用的操作中按模型概率和当前版本的可建模性排序，取候选交给 OCCT 重放。当前本地权重对操作名分类，参数槽复用语料中的调用签名与独立符号或符号关系。界面显示的三条候选是同一决策点的备选。已完成前缀可直接收到 `FINISH`，新增操作为零。[训练和候选](sequence_model.py) · [因果注意力](command_lm.py) · [原生重放、回退与停止](sequence_runtime.py)

CLI 与工作台默认自动停止。指定 `--horizon 8` 表示最多采用八次编辑。默认保护预算为 32 步，每次搜索最多展开两倍于步数上限的决策点。通用报告中 `executed_actions` 只计已执行动作，`rollout` 还可能包含一条待绑定提议。旧键 `steps` 是当前输入的简化步数。

| `stop_reason` | 触发条件 |
| --- | --- |
| `model_finish` / `assisted_finish` | 当前首选可行候选为结束，记录决策来源。若较高排序的动作全部重放失败且只剩结束，尝试回退或报告无可行续步。 |
| `stage_complete` | 已验证当前阶段的退出谓词，停在这一阶段的边界。 |
| `needs_binding` | 当前前缀、工艺前置条件或推荐操作等待尺寸，报告符号名。 |
| `no_valid_continuation` | 当前候选和保留的备选分支均无法推进。 |
| `user_limit` / `safety_limit` / `search_budget` | 用户上限、默认步数保护、备选搜索保护分别截断预测。 |

## 让工艺控制推荐范围

文档可以附带 `process_stage`，或通过 Python 的 `predict(..., stage=...)` 指定。下面的工艺要求在现有实体上选面并建立基准。契约仅接受允许的操作；阶段开始和每个已执行动作后都检查活动结果的操作名、所需内核 token 和符号绑定。满足全部条件后立即返回，下一阶段由下一次请求启动。当前权重未按阶段步数重训；工艺约束作用于运行时的候选筛选和原生退出判定。[工艺谓词](process_stage.py) · [内核状态词](kernel_tokens.py)

```json
{
  "id": "face_datum",
  "objective": "在既有实体上建立工作平面",
  "allowed_ops": ["faces", "workplane"],
  "exit": {"active_op": "workplane", "kernel_all": ["BODY.ONE_SOLID"]}
}
```

需要主动规划时，设置 `"process_planning": "auto"` 或在 `cad_studio.py` 加 `--plan-stage`。assist/teacher 模式根据任务、内核环境和符号目录请求一个工艺阶段。未完成的计划可以继续使用。local 模式从文档的 `stage_plan` 离线重放。输出目录中的 `stage-plan.json` 保存计划，`simplified.json` 保留后续推荐所用文档。涉及配合尺寸时，阶段的 `relation_focus`、几何来源和符号历史进入关系选择与重放。[阶段规划](stage_planning.py) · [符号关系推断](relation_runtime.py) · [CLI 和图形入口](cad_studio.py)

## 三种验证范围

| 路径 | 证据覆盖 |
| --- | --- |
| 本地通用序列推荐 | 同一 Zero-To-CAD 测试件在第 3、4、5 条操作之后进入上面的同一阶段，分别新增 2、1、0 步。完整 17 条指令的前缀在无阶段模式下由模型主动结束。该案例专门用来展示停止机制。运行 `python decoder_stopping_audit.py --out out/ship-engineering/decoder-stopping.json` 可以复验。[复验脚本](decoder_stopping_audit.py) · [实验结果](out/ship-engineering/decoder-stopping.json) |
| 公开数据单步排名 | 固定真实前缀，考察下一条参考指令在候选中的排名。长链几何成功率、提前/延迟停止率需要逐条重放并独立评价。[推荐评价与数据偏好](ARCHITECTURE.md#推荐器评价与数据偏好) |
| 船舶工程程序 | KCS 案例分四个工程阶段，DeepSeek 在相应工艺语法里生成各阶段的符号操作与引用，再由领域编译器、OCCT 与装配验收逐项检查。[行业架构与验证深度](SURFACE_ENGINEERING.md) · [船舶工程语法](naval_program.py) |

## 阶段规划与符号注意力

通用序列可启用在线阶段分析。DeepSeek 接收任务、可选工艺环境、已有操作、内核观测、带量纲的符号目录与基准角色，输出当前阶段目标、可用操作、退出条件，以及关系推断应关注的目标符号、来源角色与运算。尺寸绑定保存在本地。工艺环境的 `processes`、`materials`、`datums`、`constraints` 均使用文字标签或符号描述，归入文档的 `process_environment` 字段。已生成的结构化计划可离线重放。[阶段规划器](stage_planning.py) · [工艺阶段判定](process_stage.py)

关系模型使用带因果遮罩的自注意力编码操作前缀、任务和内核状态，再对候选符号表计算注意力。两个操作数指针与运算分类头共同选择关系表达式。阶段计划提供相关的基准角色和运算提示，几何和量纲检查决定关系能否采用。当前训练过的局部接口覆盖孔径、半径和槽长。工艺条件在推理时接入，模型权重沿用已有训练结果。[符号注意力网络](symbol_pointer.py) · [候选关系的验证与应用](relation_runtime.py)

自行车转接板的实跑生成了 `slot_width = double(tube_radius)` 和 `slot_length = sum(slot_width, tube_stroke)`。在本地只修改基准孔半径，两项尺寸随关系重新求值，OCCT 两次回放均得到有效实体。船舶工程语法的表达式由 DeepSeek 直接生成，另有三处阶段内截点的独立单步实测。[自行车阶段输入](out/ship-engineering/symbolic-stage-plan/verified/stage-plan.json) · [重绑及几何验证](out/ship-engineering/symbolic-stage-plan/verified/relation-proof.json) · [KCS 前缀评测](out/ship-engineering/prefix-completion/result.json) · [公开论文对照](RESEARCH_POSITION.md)

## CAE 与建模历史的后续研究想法

2026 年 12 月 2 日记录。当前交付范围为 CAD 建模序列补全。后续可研究两个方向。

- 在候选序列评分中加入面向目标物理问题的仿真可信度。同一成品若有多种建模方式，可比较特征简化、接触表示和载荷传递路径对分析结果的影响。评价时应分别记录网格收敛或参考解误差，以及与实验测量的吻合程度。
- 研究由建模历史原生驱动 CAE。把材料域、接触面、载荷和边界条件绑定到可追踪的特征或区域，让改参及拓扑变化后的分析保留来源和引用关系。载荷、工况与实测依据需由工程任务提供。

此条为研究备忘。本轮指标与实例均来自 CAD 执行、几何及交换文件检查。

## 符号关系的保留与增量简化

2026 年 12 月 2 日记录。当前程序保存具名关系及操作数引用，改动绑定后可以沿依赖关系重新求值。后续可保留一份用户可编辑、能追溯到特征和工程基准的关系图，再由它生成求值用的简化表达式。两版表达式之间应有映射。例如可以缓存公共子表达式，同时保留槽宽依赖基准孔半径的关系。两个独立设计尺寸即使当前数值相等，也应保留为两个可独立修改的符号。

可先对带量纲的等价改写、公共子表达式消除和受影响子图的增量求值做对照实验。比较改参前后的几何、定义域、约束状态、引用可追溯性及耗时。有性能数据后再选择符号计算库或专用算子。本条为设计备忘。
