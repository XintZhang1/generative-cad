# 生成式 CAD 推荐与公开研究的重合度

核查截至 2026 年 12 月 2 日。**公开研究已覆盖按建模前缀补全、生成几何约束、自适应结束、执行后修复，以及根据几何反馈训练策略。** 值得验证的研究问题更具体：设计师停在一个真实前缀时，如果系统同时知道任务、当前精确边界表示（B-rep）、局部近切和约束状态，以及当前软件版本的已知失败，它能否推荐更有用且能连续执行的操作，并判断本阶段何时已经完成？

下表选取作者或出版者可核对的原始研究。检索涵盖 CAD program completion、sketch constraint generation、kernel feedback、solver-grounded assembly、stage termination、topological references 和 kernel-version-conditioned recommendation。表中对差异的判断限于这些工作的公开任务与实验，仍可能有采用不同术语的相关工作。

| 公开工作 | 已经做到了什么 | 和本项目要测的问题如何区别 |
|---|---|---|
| CAD-SIGNet，CVPR 2024 | 可将设计师的部分 CAD 程序与目标零件点云共同输入，补全后续建模序列。这是前缀补全的直接先例。 | 在探索设计时，系统通常只有当前前缀执行出的形体。目标点云含有尚未建出的特征，须区分这两种信息条件。[出版者论文](https://openaccess.thecvf.com/content/CVPR2024/html/Khan_CAD-SIGNet_CAD_Language_Inference_from_Point_Clouds_using_Layer-wise_Sketch_CVPR_2024_paper.html) |
| Fusion 360 Gallery，SIGGRAPH 2021；SkexGen，ICML 2022 | 前者发布真实草图／拉伸历史和可逐步执行的环境，并用神经引导搜索重建目标。后者用自回归模型生成草图与拉伸，将拓扑、几何、拉伸信息分别编码。 | 操作语言、拓扑编码、可执行评测都有先例。可比较在相同历史上增加当前局部几何后的推荐收益。[Autodesk 作者页](https://www.research.autodesk.com/publications/fusion-360-gallery/) · [SkexGen 出版者论文](https://proceedings.mlr.press/v162/xu22k.html) |
| Computer-Aided Design as Language，NeurIPS 2021；Vitruvion，ICLR 2022 | 均将草图图元及其几何约束表示成模型可生成的序列。Vitruvion 可以从部分草图接续生成，并包含停止标记。 | 在二维草图上学习约束、引用其他实体或决定停止已有实证。仍须测量三维局部近切、容差和装配约束对下一步选择的额外作用。[NeurIPS 论文](https://papers.neurips.cc/paper_files/paper/2021/hash/2e92962c0b6996add9517e4242ea9bdc-Abstract.html) · [Vitruvion 作者页](https://lips.cs.princeton.edu/vitruvion/) |
| CADParser，IJCAI 2023；CAD-Assistant，ICCV 2025 | 前者从成品 B-rep 推断草图、拉伸、旋转、倒角及圆角历史。后者让模型在多步任务中用 FreeCAD 查看当前几何、截面及约束分析并选择后续操作。 | 前者说明采用 B-rep 并非首创。后者是更接近的交互式基线，应比较同样工具预算下，明确输入局部几何残差和版本证据的价值。[CADParser](https://www.ijcai.org/proceedings/2023/0200.pdf) · [CAD-Assistant](https://openaccess.thecvf.com/content/ICCV2025/html/Mallis_CAD-Assistant_Tool-Augmented_VLLMs_as_Generic_CAD_Task_Solvers_ICCV_2025_paper.html) |
| Aligning Constraint Generation with Design Intent，ICCV 2025；State-CAD，Computer-Aided Design，2026 | 前者用求解器反馈改进二维草图约束与设计意图的一致性。后者已有结构化几何状态与基于几何、拓扑反馈的强化学习。 | 将强化学习或求解器反馈作为方法名称，无法区分贡献。可检验同一合法几何在不同任务意图下，推荐能否按意图改变，同时保持多步执行成功率。[ICCV 论文](https://openaccess.thecvf.com/content/ICCV2025/html/Casey_Aligning_Constraint_Generation_with_Design_Intent_in_Parametric_CAD_ICCV_2025_paper.html) · [State-CAD](https://doi.org/10.1016/j.cad.2026.104128) |
| From text to design，ICED 2025；Req2CAD，CHI 2026 | 前者由 LLM 持续选工具并主动发出 `Finished` 结束 CAD 生成，还比较了规划和目视检查流程。后者把需求分解、功能到结构的推理、可编辑 CAD 建模联成概念设计流程。 | 阶段分工和由模型选择结束均有先例。更细的实验是区分应继续、应请求用户确认后转阶段、整项任务已完，并评估过早结束造成的漏项。[ICED 出版者全文，第 3.2–3.3 节](https://www.cambridge.org/core/journals/proceedings-of-the-design-society/article/from-text-to-design-a-framework-to-leverage-llm-agents-for-automated-cad-generation/5BD8D63CFCED28BDD7A01313162FFBE7) · [Req2CAD](https://doi.org/10.1145/3772318.3791949) |
| Embodied CAD、ReliCAD、CADIR，2026 年作者预印本 | Embodied CAD 用分层技能、类型化动作、精确内核及约束求解器循环处理参数化装配。ReliCAD 将设计意图、内核和求解器执行证据用于建模及修复。CADIR 在 OCCT 上显式记录操作依赖、拓扑引用和细粒度执行诊断。 | 三者与我们的总体路线高度重合。本次核查未找到它们用同一真实用户前缀跨内核修复版本重放，测量失败风险校准、任务可接受性及阶段停止三项的联合结果。这是待做的实验。[Embodied CAD](https://arxiv.org/abs/2606.31252) · [ReliCAD](https://arxiv.org/abs/2609.22325) · [CADIR](https://arxiv.org/abs/2608.00891) |

## 船舶实例中可归因给模型的部分

成功运行 `model-run-25tebjcn` 保存了四个阶段的请求、原始响应、服务回执、已验证前缀和几何检查。逐份重算的 20 个文件哈希均与运行清单一致。四个响应里的 `stage` 对象逐一等于最终程序的对应阶段，合并响应内的 `relations` 后也与程序完全相等。GA 复用了此前一次真实运行的响应并重新验证，其余三个阶段在本次运行取回。运行配置记录 `DeepSeek-V4.1-Flash`、`assist`、`low`，服务原始回执均标识 `deepseek-flash` 并带响应 ID 和用量。客户端每次生成前向服务的模型列表核对别名与家族名的映射。单次聊天回执没有不可变的权重版本标识。仓库提供可分享的清单与程序，原始回执保存在本地运行目录。[服务标识核验](deepseek_api.py) · [归档清单](examples/kcs_shoulder_run/result.json) · [最终程序](examples/kcs_shoulder_run/program.json)

| 阶段 | 模型返回的高层操作 | 示例 |
|---|---:|---|
| 总布置 GA | 11 | 7 个站位、2 个水线、2 条管线 |
| 详细设计 DETAIL | 13 | 6 个框架、1 个分隔板、2 层平台／甲板、4 根纵骨 |
| 生产设计 PRODUCTION | 4 | 2 个管段操作、2 个穿孔。第二个穿孔显式引用第一个穿孔操作的结果，保留已有孔。 |
| 舾装 OUTFIT | 2 | 两条管路各一项入口法兰 |

模型还写出两条具体的加法关系：`ballast_passage_diameter = ballast_od + diametral_clearance` 和 `water_passage_diameter = water_od + diametral_clearance`。这说明此次模型确实产生了可回放的指令、对象引用和符号表达式。任务输入已有 39 个数值绑定，含指定站位、船段范围、甲板标高、管道规格和可选绕行位置。两条简单加法仅覆盖这一道设计计算。[归档输入](examples/kcs_shoulder_run/local_input.json) · [工程简报](examples/kcs_shoulder.json)

输入船壳来自公开 KCS 曲面，阀体来自既有 STEP 零件。四个阶段及其词表、绘图要求与验收规则由工程师制定。框架截交、腹板偏置、管道直段与弯头展开、标准零件实例化及导出由执行器实现。因而这次结果可称为**模型生成了受工程规格约束的 30 条工作指令，CAD 内核把它们执行成 60 个装配件**。64 项几何验收和 96 项交换验收衡量交付物的几何表现。它们无法单独证实推荐器的泛化或得分偏好。[阶段语法与生成](naval_program.py) · [结构实现](naval_structure.py) · [管系实现](naval_piping.py) · [装配执行](naval_build.py)

四个阶段一次各返回完整列表，长度分别为 11、13、4、2。服务的 `finish_reason=stop` 只记录该次响应正常结束；要确认模型何时应结束工程阶段，须另用完整与未完整前缀验证。单步实验入口已把“再生成一条”和 `stage_end` 作为显式选择，按当前前缀执行几何。另有模块提取近切和拓扑信号，并按代码版本及运行环境记录失败。四阶段归档本身无法量化这些模块对逐步推荐的作用。[单步实验](naval_completion.py) · [内核状态提取](kernel_tokens.py) · [版本证据](evidence.py)

## 可以证伪的评测

1. **固定可见信息和计算预算。** 推理输入仅含任务简报、用户当前操作及其执行状态。与历史检索、仅前缀的 decoder-only、前缀加任务文本、仅拓扑邻接、执行失败后重试五种基线比较。面向完整目标点云的 CAD-SIGNet 另设可见成品的条件组。各组使用相同候选数、执行预算和时限，公布首次调用及重试后的结果。
2. **分别去掉每一种信号。** 对同一前缀依次测试删除拓扑追踪、局部容差及近切量、约束残差及自由度、任务语义、版本失败证据的变化。用同一零件前缀配两种确实需要不同后续动作的需求，另用同一前缀在缺陷修复前后两版内核重放。记录可建模性概率的 Brier 分数、校准误差和排序变化。
3. **允许多个正确后续。** 独立工程师盲评建议是否推进当前任务，同时执行并记录前 k 项中可执行且推进任务的比例、连续多步存活率、最终功能约束满足率、中位编辑时间及延迟。单列“与原作者下一步相同”的成绩。用零件族和操作频率分层，检验训练集常见画法是否挤走同样合理的替代方案。
4. **单独评停止。** 对已完成阶段、仍缺一个依赖的阶段，以及可合理继续或移交的阶段分别建样本。与固定步数、按历史长度结束、仅见文本前缀的停止分类器比较，报告误停、拖延、最终漏项和确认次数。检测模型提出停止与工程门禁接受停止两个事件。
5. **按工程项目划分训练与测试。** 将同一装配、派生模板、几何近重复零件及其所有前缀放在同一集合，再按日期留出跨领域项目和内核版本。冻结评审口径，禁止给推理过程看到未来特征、最终成品或事后故障标签。将运输层失败和模型真正返回了不可执行指令分别计数。完成这些对照后，才能判断整合方法是否优于最接近的公开路线。
