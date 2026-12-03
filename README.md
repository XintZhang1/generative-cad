# 符号生成式 CAD

主任务是补全用户正在编辑的建模序列。输入包括已有操作、当前几何、任务语义和工艺阶段。推荐器逐步给出带符号参数的 CAD 操作，由约束与几何内核检查可执行性，并在合适的位置交回给用户。真实船壳、机翼、车身与夹爪用于验证这些操作能否落到工程几何上。[技术文档索引](TECHNICAL_INDEX.md) · [真实曲面与模型架构](SURFACE_ENGINEERING.md) · [公开文献对照](RESEARCH_POSITION.md)

当前补全由 **DeepSeek V4.1 Flash 无思考模式**逐步决策。编译器、符号求解、OCCT、装配和 CAE 检查提供可追溯的环境反馈。设计师修改会产生新修订。支持直接运行和独立 stdio MCP 工具服务。[当前架构、运行命令与验证方法](DEEPSEEK_ENVIRONMENT_LOOP.md) · [本地 GPU 决策器与 AI 偏好训练](LOCAL_TRACE_DECODER.md)

```powershell
.\.venv\Scripts\python.exe cad_next_step.py --mcp --document examples/bicycle_pivot_sleeve.json --rollout 8
.\.venv\Scripts\python.exe cad_studio.py examples/flanged_sleeve.json --mode local
```

## 从设计简报生成完整序列

在「通用序列」新建米制文档，在「设计任务」写明产品、部件和布局要求。在编辑区的 `bindings` 填入设计已经确定的尺寸，并在 `quantities` 声明对应类型。例如，升降展台的底座宽度可以写作 `"base_width": 0.16`，量纲写作 `"base_width": "length"`。从空白开始时 `history` 为 `[]`。

选择 `assist` 或 `teacher` 后点「在线生成完整序列」。工作台调用 DeepSeek V4.1 Flash 生成建模指令。成功重放后，右侧显示成品预览和指令顺序，点「采用完整序列」即可继续改参数或保存。这个入口使用已有的 DeepSeek 凭据配置。

也可以把带任务说明和符号绑定的文档保存为 `brief.json`，从命令行生成。执行输出含本次结果目录，成功时还含可编辑文档。

~~~powershell
python cad_studio.py brief.json --generate-scene --mode assist --out out/scenes
~~~

生成器只得到任务、符号名和量纲、已有关系、操作目录及当前前缀的内核反馈。每一条指令的接收对象、参数、先后顺序和最终实体都来自模型答复。每次尝试在本地保存请求、原始提案、摘要和回放诊断。交互式工作台在所有纠正机会用尽后，将最终失败的原生操作送入版本化维护队列。离线试验独立留存诊断。输入的显式尺寸在本地换算成米。成品同时导出可编辑历史、GCAD、STEP 和几何条件扩散预览。

八份民用桌面模型简报分为四对，分别改变工作艇甲板室前后、滑翔机主翼高低、旅行车顶箱前后和机器人托盘左右。评分器只读取重新导入的 STEP，量测截面、部件接触、轮廓与位置。可用以下命令重新在线生成，离线重放原始提案、改变全部驱动尺寸并制作成品对照图。两个试验输出目录均须新建。

~~~powershell
python scene_trials.py --out out/fresh-trials --jobs 2
python scene_replay_audit.py --source out/fresh-trials --out out/replay-trials
python scene_gallery.py out/replay-trials
~~~

本轮八份独立在线生成的结果共有 138 项初版 STEP 检查通过，四份在第一次答复即通过，八份均在三次以内通过。加入每侧平尾半展与弦长量测后，同一批实体通过了 142 项检查。将每件的全部输入长度放大 1.25 倍，八份原程序的实体体积均变为 1.953125 倍。每个设计来自合成简报，测量范围是桌面比例展示件的布局、截面和尺寸响应。[试验统计](quality/free_scene_audit.json) · [模型原始提案](quality/scene_proposals)

## 历史研究记录

<details>
<summary>展开 64d3b20 及以前的实验、命令与模型结果</summary>

以下命令与默认行为属于对应历史版本。CPU 推荐实验入口已迁至 `cad_cpu_session.py`，通用本地序列策略在 `legacy_sequence_runtime.py`。

## 从设计任务开始

打开「通用序列」，点「新建任务」，在「设计任务」输入“设计一辆自行车”，再点「重放并预测」。空文档会先给出车架、轮轴和附件安装三种设计方向。选择水壶架后，可以采用随项目提供的下管双孔样件，也可以从基准面开始自行建模。样件的尺寸和整车布局都可编辑。「保存」把任务、当前选择、符号及建模历史保存在同一文件中。

~~~powershell
python cad_studio.py --gui --context "设计一辆自行车"
python cad_studio.py examples/bicycle_mount.json --context "自行车水壶架需要固定定位"
python cad_studio.py examples/bicycle_mount.json --context "自行车水壶架试装时需要沿下管连续调位" --mode teacher
~~~

同一块毛坯和安装座对应两种首选。固定定位采用双圆孔，连续调位采用双长槽。工作台列出各方案的装配约束、剩余自由度和评分理由。只指定产品类别时，会保留可行的选择。选择 `assist` 或 `teacher` 可以用 DeepSeek V4.1 Flash 解释其他产品任务并评价候选。预览将求解后的零件放回场景，再从安装位置生成近景。

![自行车下管位置及两种任务的装配近景](quality/bicycle_context_comparison.png)

本地模式识别明确的固定和直线调位要求。可在 `mount.datum_names` 中填写当前安装基准的项目名称。遇到“最多能滑多远”一类带范围的表述，可以绑定行程符号，或在工作台比较候选后选定运动方式。

可用 `python assembly_benchmark.py synthetic` 重建 72 条带预期结果的参数化序列。准备好公开数据后，分别运行 `python assembly_benchmark.py zero`、`python assembly_benchmark.py fusion` 和 `python assembly_benchmark.py deepcad`，再运行 `python assembly_benchmark.py summary`，即可重建跨来源汇总。公开测试中的配对夹具由几何生成。数据来源、抽样口径和通过的零件 ID 见[装配实验记录](quality/assembly_context_audit.json)。

## 用任务和内核推断符号关系

在工作台打开 [自行车转接板的可编辑序列](examples/symbol_relations_m.json)，点「重放并预测」。板上最后两步准备加工一个长槽，槽宽与槽长留空。四个参考开口在上表面看起来一样大。参考体的建模历史保留了每个开口来自哪个符号，OCCT 沿孔轴检查整个孔径是否贯通。文件中的 `symbol_sources` 为这些来源和行程标明各自所属的安装基准。

将任务设为“自行车转接板的配合尺寸跟随下管座的贯通孔。”，模型选出 `槽宽 = 2 × 下管孔半径`、`槽长 = 槽宽 + 下管行程`。将“下管座”换成“检具座”，模型改为引用检具孔径和检具行程。采用建议后可编辑上游尺寸，保存的关系会驱动后续重建。任务允许独立定尺寸时，结果为 `FREE`，工作台列出待赋值的符号。

~~~powershell
python cad_studio.py examples/symbol_relations_m.json --gui
python -m unittest -v test_symbol_relations
python train_symbol_relations.py
~~~

命令解码器提出操作后，符合当前训练范围的空尺寸也走这条关系预测路径。关系模型读取匿名化的建模前缀、已有关系、压缩的内核状态、任务文字以及可引用的带类型符号。因果注意力形成查询，指针注意力为关系运算和每个操作数评分。当前覆盖带名称基准的圆孔直径、圆半径和直槽总长。量纲、基准唯一性、引用来源、原生重放分别校验。图像扩散使用重建后实体的深度与法线。

按母设计分开的合成测试有 16 个留出设计族、288 个请求。以几何规则筛选前的首选关系及全部操作数为准，完整输入命中 288 个，移除内核观察命中 192 个，移除任务文字命中 96 个，两者都移除命中 67 个。公开 Zero-to-CAD 样本中的作者算式单独统计。[关系预测实验记录](quality/symbol_relation_audit.json)

另用 16 个新设计族与十种训练中未见的说法组成 288 个请求。本地模型的原始首选命中 138 个。完全离线时，上述示例中的明确关联指令可以直接产生可采用的关系。对这组新措辞，工作台保留全部 192 个待关联请求供核对，另有 96 个独立尺寸正确留空。

选 `assist` 或 `teacher` 时，DeepSeek V4.1 Flash 从原话中摘取证据，把意图表达为引用某基准、独立定尺寸或待定。关系模型用此意图和原生几何证据选出运算与符号。实测 `assist` 对该组的 18 条不同原话各判断一次，192 个需要关联的请求均生成正确的关系和成品开口，其余 96 个保留独立。两组数据共享同一种安装件构造。跨产品与真实设计师的结果仍待测量。[在线语义判断与原生重放](quality/symbol_relation_semantics.json)

## 通用建模序列

工程精度和坐标域统一使用米。几何精度下限为 **1e-8 m**，拓扑容差下限为 **1e-5 m**。世界坐标 X、Y、Z 各自使用闭区间 **[-500, 500] m**。OCCT 建模适配层使用毫米。历史可标注 `units: m` 或沿用旧文件的 `mm`。米制文件可用 `quantities` 声明 `length`、`angle_deg`、`count`、`scalar` 等参数类型。

解析器按操作签名换算米制参数。参数没有已登记的量纲时，须在 `quantities` 声明。布尔求交使用几何工作表示，显式指定的局部边容差会传入后续操作。构建独立的交付拓扑时落实各拓扑实体的容差下限，原始曲线与面上修剪曲线随 B-rep 保存。实例如 [米制局部边](examples/local_edge_m.json)。

对实体选边后使用 `localTolerance` 指令和长度符号设置该处预算。工作台会保留共边在各面环中的有向使用、周期面接缝的两支参数曲线及端点容差，校验三维曲线偏差和面上曲线之间的最大间隙。自建 `.gcad` 包含原生 B-rep、以米表示的拓扑清单与可编辑历史，可从通用工作台打开。可运行 `python -m unittest -v test_topology` 复现边界、孤立修改和接缝往返。

在桌面工作台点「通用序列」，或在项目虚拟环境运行以下命令。示例圆套依次创建毛坯、修改高度、选择端面、钻孔、选择圆边并倒圆。每次推演在独立目录保存源序列、简化序列、推荐详情和可生成的 STEP、扩散图。

~~~powershell
python cad_studio.py examples/flanged_sleeve.json --gui
python cad_studio.py examples/flanged_sleeve.json --mode assist
python cad_studio.py --catalog
~~~

原始文件按内容摘要存于本地。固定版本 CadQuery 2.8 的 Workplane、Sketch、Shape 方法及拓扑构造器由可执行目录列出。可重放操作包含旋转、扫掠、放样、抽壳、各种圆角和倒角、布尔、阵列、变换及几何构造。特定厂商方言和带回调的 Python 程序需要适配。回放在首个失败或未知操作停下。编辑以稳定的对象 ID 定位。纯选择操作会保留当前实体供预览。[CadQuery API](https://cadquery.readthedocs.io/en/stable/apireference.html)

本地 decoder-only Transformer 学习下一条操作类型和符号上下文。参数模板从训练划分学习，保留引用和代数关系。新尺寸交由用户绑定。低延迟本地模式为默认，`assist` 用 DeepSeek V4.1 Flash 的 low 对候选和关系做修正，`teacher` 用 max 给出本地可追溯的教学标签。模型路由每次检查服务端 `deepseek-flash` 的身份。凭据来自 `DEEPSEEK_API_KEY`、`DEEPSEEK_KEY_FILE` 或本地凭据路径文件。模型只接收匿名符号，不接收用户尺寸绑定。[DeepSeek 模型版本](https://api-docs.deepseek.com/quick_start/pricing/)

数据管线按官方测试、验证、训练划分取样，解析有支持语义的 Python AST，保留命令顺序并跨划分去重。脚本固定数据集 revision，可通过分片数扩大规模。公开训练集是合成 CAD 历史。运行时另做真实 OCC 回放；解析成功和实体有效分别计数。仓库随附通用解码器及程序化零件训练的扩散权重。旧板件与 Fusion 专用权重按下文在本地复现。[Autodesk AI Lab Zero-to-CAD](https://huggingface.co/datasets/ADSKAILab/Zero-To-CAD-1m)

~~~powershell
python sequence_corpus.py --shards 3
python sequence_model.py --steps 350
python quality_gate.py measure --out holdout.json --workers 4
~~~

## 后台维护与功能重构

通用推荐器可以直接读取已执行前缀的内核状态。构建器报告的布尔来源、实际选中的边、尺寸别名、草图约束及求解状态、局部容差和近切观测会压缩为最多 80 个离散 token。训练好的状态嵌入注入 decoder 最后一个输入位置，参与各层因果自注意力，再产生下一条操作的分布。绑定尺寸、坐标及成品 STEP 留在执行器。运行结果的 `kernel_state` 可以核查模型见到的事实，`conditioning` 记录实际启用的模式。

按固定公开划分可运行 `python state_training.py collect` 采集真实前缀，再运行 `python state_training.py train` 拟合监督状态嵌入。评估复用同一冻结的 decoder，单独报告留出前缀上的历史基线、完整状态和逐类消融。当前实现和无成品目标的长序列恢复实验见 [架构和研究对照](ARCHITECTURE.md)。强化学习阶段在监督实验和准入检查之后。

本次在 180 个训练零件、80 个验证零件、120 个测试零件中各抽取最多三个前缀。526 个训练前缀、239 个验证前缀和 359 个测试前缀成功采集。全词表上，验证集首选从 102 增至 107，测试集首选均为 158，前三从 274 降至 270。按工作台的接收对象、参数模板和内核条件过滤后，357 个测试前缀能提出原作者的下一条操作。以全部 359 个前缀为分母，历史基线和状态模型首选分别命中 159 和 158 次，前三分别命中 276 和 270 次。在可提出的 357 个标签上，平均负对数似然从 1.797 降至 1.764。候选权重放在实验开关后，常规路径继续应用内核可执行条件。可运行 `python cad_studio.py examples/local_edge_m.json --kernel-candidate` 复现实验，逐项得分见 [监督对照](models/kernel_training.json)。

多步推演保留已验证预测和可选分支。若排名更高的操作实测失败，后面只剩结束指令，系统可以恢复上一个预测分支并尝试兄弟候选。用户已确认的历史保留，待绑定的尺寸会暂停推演。结果记录实际拒绝的操作和回退深度，已成功试算的 B-rep 直接传给下一步。

完成 `state_training.py collect` 后，运行 `python recommendation_audit.py --out out/recommendation_audit.json` 可对照训练集中的命令频率、历史模型和状态模型，并按零件重采样。另用同一钻孔任务的两种明确意图验收改参后的孔位。当前测试结果与真实用户评测设计见[推荐器评价](ARCHITECTURE.md#推荐器评价与数据偏好)和[离线数据](quality/recommendation_audit.json)。

本地 SQLite 保存失败历史、指令位置、运行版本和候选状态，后台进程为新故障创建独立 Git 分支和工作树。DeepSeek max 提出根因、数学不变量和源码修改。Codex CLI 对不可变父子提交的差异给出结构化审查。录入独立几何参考后，原版本须复现失败、候选须符合参考，再通过单元测试及同机成对的留出集回归。已获准候选以普通快进推送到指定仓库的 main，基线前移会要求重新验证。运行旧版本、子版本和旁支时，推荐权重取相应祖先的最近故障证据。

~~~powershell
git config core.hooksPath .githooks
python maintenance.py status
python maintenance.py drain
python maintenance.py reconcile
python quality_lint.py --staged
python quality_gate.py compare --base PATH_TO_BASE_CHECKOUT --target . --out .cad/paired
~~~

程序切换到新提交后，会使用两份按提交检出的源码重放有独立参照的故障样例。旧版复现同一步故障、新版与参照几何相符时，才恢复该版本的推荐权重。每次提交检查暂存快照。能定位到新增错误语句的审查结论会生成 AST 规则，修复分支携带该规则再审。数值算法重构记录在 [功能重构计划](quality/refactors.json)，设计与证据要求见 [架构决策](ARCHITECTURE.md)。真实零件、维护工单、凭据和受限数据集留在本地。

## 板件工作台

双击 [启动工作台.cmd](启动工作台.cmd) 打开独立桌面程序。程序在本机运行，用 OCCT 建立精确实体，用 SolveSpace 求解草图，用 GPT-2 式因果解码器续写建模指令。图像扩散模型接收实体的投影，生成完工预览。使用工作台无需宿主 CAD、插件或在线推理服务。

![安装板的当前实体、下一步和完工预测](out/mounting_plate/comparison.png)

## 亲手试一次

1. 打开工作台。默认安装板有 7 条历史记录。左边的特征树会收拢成底板和一次四孔切除。每个孔仍有自己的特征 ID。
2. 查看推荐的凸台。它的中心位于基准原点，高度引用板厚 `T`。再向前推演一步，模型提出与凸台同轴的孔，其半径引用 `half(Rhub)`。在“参数与关系”里把板厚改为 12 mm，凸台会随之变高。把 `Rhub` 改为 20 mm，通孔半径会变成 10 mm。
3. 点“采用所选操作”只提交当前选中的一步。可撤销，旋转查看，保存含符号和关系的历史，也可导出当前或预测实体的 STEP。
4. 点“新建底板”可从空白开始。用“添加特征”选择圆形凸台、通孔、同轴孔、矩形盲槽或镜像孔组。新独立尺寸会出现命名输入框，支持毫米值及 `equal(T)`、`half(Rhub)`、`double(A)`、`opposite(X)` 和 `midpoint(A,B)`。

[已简化的参数化文件](out/mounting_plate/simplified.json)、[可重新打开的预测成品](out/mounting_plate/predicted.json)、[预测 STEP](out/mounting_plate/predicted.step) 和 [逐步结果](out/mounting_plate/result.json) 来自同一趟执行。预测参数化文件已重新回放，并与导出的 STEP 做过实体双向差集检查。

## 建模语言

示例的操作前缀包含一个矩形底板和四个安装孔。孔位写成 `±Xfix`、`±Yfix`，四次半径引用指向同一个 `Rfix`。下表是模型续写的两条指令。

| 续写 | 具体语义 |
| --- | --- |
| `BOSS CIRCLE CENTER R_FREE HEIGHT_EQ_PLATE END_OP` | 在底板原点建圆形凸台。半径是独立符号，高度与板厚共用一个尺寸。 |
| `BORE CIRCLE COAXIAL_LAST HALF_PARENT_RADIUS END_OP` | 引用最近的凸台轴线钻通孔。孔半径等于父凸台半径的一半。 |

工作台的输入文档保存 `bindings`（用户给定值）、`relations`（依赖式）、`roles`（特征参数可引用哪个已有符号）和 `history`。示例图纸预先给定了 `Rhub = 14 mm`。清除这个绑定，模型仍给出符号指令，预览会列出待定的 `Rhub`。用户可以直接在工作台补齐它。

编译器按出现顺序把用户符号重命名为 `S0`、`S1` 等，并列出引用、镜像、等值、比例及同轴关系。模型只接收离散 token。未参与当前历史的预置数值和角色表不会进入提示。旧数字历史可以导入，每个数字字面量先获得独立符号。为两个孔声明同一个半径符号才会建立共享尺寸。已验证将所有尺寸放大两倍并重命名符号后，输入 token 和原始候选排名逐项相同，实体体积变为八倍。

草图和特征的计算分三层。符号表先解析代数依赖，SolveSpace 用水平、垂直、长度、直径等约束求解二维几何，OCCT 再拉伸或做布尔运算。已编辑的历史从头重放。简化器会折叠尺寸修改，合并连续且互不相交的通孔，并核验原始与简化实体的两个有向差集。它保留命名引用和各孔的独立编辑能力。当前的简化规则针对这两种常见操作。[SolveSpace 库接口](https://solvespace.com/library.pl) · [OCCT 布尔运算](https://dev.opencascade.org/doc/overview/html/specification__boolean_operations.html)

## 公开建模序列

| 数据来源 | 在本工程中的用途 |
| --- | --- |
| Fusion 360 Gallery Reconstruction r1.0.1 | 下载作者发布的 8,625 条人工设计序列及 STEP。清洗保留 4,485 条、10,702 次拉伸，覆盖 2,131 个来源项目。按项目划分 3,241 条训练、586 条验证、658 条测试，完整符号程序全局去重。 |
| DeepCAD | 下载作者发布的原始 JSON 归档，取其官方测试名单做跨数据集续写检验。在归档顺序遇到的 750 个测试设计中，取首 100 个符合本次单轮廓续建条件且符号序列独立的设计。模型训练未使用 DeepCAD。 |
| 本地板件 | 基础解码器混入 420 次本地符号程序抽样，含 34 种不同的完整符号程序，用于特征菜单的板件语法。图像去噪器另用 350 个经 OCC 清洗的程序化零件训练和验证，按 70 个母设计分组，生成 700 张几何条件图。 |

Fusion 提供草图、实体引用、尺寸和约束以及逐步实体。编译器把曲线、点、封闭区域分别重命名，保留“哪两条曲线相等”“哪个点位于哪条曲线上”“拉伸选中了哪个区域”等关系。第二阶段加入当前轮廓的内外环邻接、共享边界和面积次序。后者是已画草图的几何观察。数据集采用 Autodesk 非商业研究许可，本项目的公共语料和相应实验模型按研究用途使用。[Autodesk 数据与许可](https://github.com/AutodeskAILab/Fusion360GalleryDataset/blob/master/LICENSE.md) · [建模序列格式](https://github.com/AutodeskAILab/Fusion360GalleryDataset/blob/master/docs/reconstruction.md)

DeepCAD 来自公开 Onshape 设计。该格式保留草图轮廓与特征顺序，部分草图缺少原生约束边，转换器只编码文件能支持的关系。SketchGraphs 提供原生草图约束图，可用于扩充关系词表，当前训练使用上表所列的来源。[DeepCAD 作者仓库](https://github.com/rundiwu/DeepCAD) · [SketchGraphs 作者仓库](https://github.com/PrincetonLIPS/SketchGraphs)

[两个原始归档的地址和 SHA-256](data/public/sources.json) 与 [清洗统计及排除原因](data/public/fusion_cleaning.json) 已保存在本地。

## 推断和渲染

基础解码器有 4 层、4 个注意力头、96 维隐藏状态、256 token 上下文以及 497,952 个参数。它从头训练，对下一个 token 做交叉熵学习。模块使用前置 LayerNorm、严格因果自注意力和共享输入输出词嵌入。每条候选指令的分数由各 token 的条件概率相乘得到。针对公共草图的第二阶段训练集中在“可见草图之后写什么”，使用 3,728 个训练前缀。两个解码器在公开模式下的分数组合由验证集成品 IoU 选定。界面分数只用于在当前语法允许的候选间排序。[GPT-2 官方实现](https://github.com/openai/gpt-2/blob/master/src/model.py)

工作台先显示当前实体，再异步生成候选完工外观。新编辑会使旧预览过期。将状态更新与后续预测分开，是本项目从驾驶可视化借鉴的交互思路。OCC 输出掩膜、深度和法线，图像模型以噪声为起点做 8 步 DDIM 去噪。尺寸、孔位和 STEP 始终取自同一个参数化实体。渲染风格是蓝灰色工程示意，图像监督来自程序化着色。[Tesla 对视觉推断和规划的公开说明](https://www.tesla.com/AI) · [DDIM 原论文](https://arxiv.org/abs/2010.02502)

本机 RTX 3080 上，安装板热运行 10 次，从编辑后的历史到 288 × 288 完工预览的中位耗时为 423 ms，P95 为 460 ms。8 步图像去噪的中位耗时为 26 ms。记录排除了启动、编辑停顿计时和文件读写。[分阶段计时](models/runtime.json)

## 用成品评判

公共测试从真实设计的最后一次拉伸前暂停。模型看到此前的操作、已经画好的草图和可见轮廓。预测给独立拉伸长度命名为 `D`。为了比较几何，评分器在符号指令生成后，给两份程序绑定相同的作者长度。当前实体和草图可用于 OCC 可执行性检查，最多检查 8 条候选。最终官方 STEP 只用于评分。

658 个测试设计中有 152 个满足“一块现有实体、最新草图、最后一次单轮廓单侧特征”的评测条件。147 个能在本机用作者指令回放到参考成品，另外 4 个涉及分离实体，1 个草图面回放失败。参考回放先核验解析体积相对误差至多 0.01%，再要求 72³ 公共网格的占据 IoU 至少为 0.995。IoU 是两实体相交体积占并集体积的比例。对公开 STEP 的比较使用独立三角化与射线占据，以覆盖重合曲面给布尔比较带来的数值问题。

| 同一组 147 个成品 | 平均实体 IoU | IoU ≥ 0.999 | 命中作者完整指令 | 命中近似成品且预测结束 |
| --- | ---: | ---: | ---: | ---: |
| 自动选择轮廓和操作 | 0.815 | 62 | 61 | 36 |
| 已选择轮廓，模型预测操作 | 0.896 | 90 | 88 | 51 |
| 直接保留当前实体 | 0.854 | — | — | — |

第二行是交互消融，评分器事先将作者选中的轮廓作为一次显式用户选择提供。两种推断都使用相同的长度绑定。147 个案例在当前语法下全部需要独立长度。自动模式原始首选的平均 IoU 为 0.672，执行候选的几何筛选后为 0.815。对小孔或浅槽，保留原实体往往已经能取得较高的总体 IoU，因此报告也给出相对目标特征体积的误差和逐件结果。在 DeepCAD 官方测试子集上，自动模式有 27/100 条完整指令排第一、76/100 条进入前三。现阶段轮廓选择和预测何时结束，都会实质影响结果。

[Fusion 自动选择逐件评测](models/fusion_evaluation.json) · [已选轮廓逐件评测](models/fusion_test_selected_given_region.json) · [DeepCAD 迁移评测](models/deepcad_evaluation.json) · [验证集选型记录](models/public_ranking.json)

[真实留出零件的三图对照](out/fusion_holdout/comparison.png)取自事先固定顺序的首个可回放样例。模型自动选择的区域把杆端孔填满，作者保留了这个孔。工作台选中 R0 并绑定相同的 D，就可以试验另一条可执行续建。

## 在本机复现

```powershell
cd E:\research\generative-cad
.\.venv\Scripts\python workbench.py
.\.venv\Scripts\python run.py
.\.venv\Scripts\python public_part.py 24248_1cfc202d_0007
.\.venv\Scripts\python public_part.py 24248_1cfc202d_0007 --region R0 --depth 12
.\.venv\Scripts\python -m unittest -v test_workflow
```

第一条公开零件命令列出符号推荐和待绑定的 `D`。第二条模拟用户选中 `R0` 并给出 12 mm，输出可见草图轮廓的高亮图、续建 STEP 和扩散预览。两次运行读取的几何输入都是公开历史中上一操作的 STEP。桌面工作台的“公开草图”提供同样的操作。

`run.py` 接收自己的历史 JSON。可用 `--candidate 2` 查看第二候选，用 `--bind Rhub=20` 提供尺寸，用 `--horizon` 指定最多推演几步。`result.json` 记录停止原因。`needs_binding` 表示新尺寸待定，`step_limit` 表示达到推演上限，`model_finish` 表示模型选择结束。

新机器可用 Python 3.11–3.13 新建虚拟环境，再从 `requirements.txt` 安装依赖。本机的项目环境复用了已有的 CUDA 版 PyTorch，另行装入 OCCT 和 SolveSpace 的 Python 绑定。CPU 可以运行相同的解码和渲染代码。已有三个模型权重，启动时直接加载。

从原始数据重建实验可按下列顺序执行。`python` 表示项目环境的解释器。

```powershell
python fetch_public.py --dataset all
python fusion.py
python prepare.py
python train.py
python refine.py
python evaluate.py --split val --model base
python calibrate.py
python evaluate.py
python evaluate.py --given-region
python deepcad.py
python bench.py
```

新采集的本地毫米制特征历史也可用 `prepare.py --input 文件.jsonl --out 输出目录` 清洗，每行包含 `id`、`source_design` 和数值回放事件 `events`。符号建模文件可直接用在工作台和 `run.py`。图像模型在 120 张留出视图上的前景像素 RGB 平均绝对误差为 1.51/255，同一颜色基线为 12.87/255。该指标衡量固定工程风格的还原，与 CAD 尺寸精度分别计量。[图像训练和评测](models/diffusion_metrics.json) · [本机热运行计时](models/runtime.json)

板件工作台可编辑单实体板件及其圆形凸台、通孔、同轴孔、矩形盲槽与孔组。公共草图模式支持单轮廓单侧拉伸的加料、切除及求交。通用序列的双销平面安装接口已经支持装配推荐。自由曲面及跨任意拓扑修改的持久面引用仍需更多验证。

## 真实曲面工程案例

船舶示例采用 SIMMAN 发布的 KCS 半船体 IGES。世界坐标以米计，向艏为 +X，左舷为 +Y，向上为 +Z。OCCT 交换文件与板件 DXF 使用毫米。尺寸绑定、板厚、管线任务与分段界限保存在 `examples/kcs_shoulder.json`。镜像得到的全船壳用于总体定位，内部板架和舾装属于本项目的研究设计。[KCS 原始数据](https://simman2020.kr/contents/KCS.php)

```powershell
python naval_project.py data/ship-kcs/KCS_hull_SVA.igs --out out/ship-engineering/design-runs
python naval_build.py data/ship-kcs/KCS-Hull.zip <model-run-directory> --out out/ship-engineering/KCS-forward-shoulder
python naval_exchange_audit.py out/ship-engineering/KCS-forward-shoulder
python naval_stock.py out/ship-engineering/KCS-forward-shoulder
python ship_delivery.py out/ship-engineering/KCS-forward-shoulder
python ocx_inventory.py data/ship-kcs/NAPA-OHCM_MID-SHIP-V286.zip --out out/ship-engineering/NAPA-panel-relations.json
```

四阶段模型接收曲面拓扑与可用尺寸符号。交叉剖线由 OCCT 实算，标准管件按目录尺寸、装配约束和模型选择的中心线路由细化。框壳接触、管内通径、横框穿孔净距、支座落脚及两系统净距由独立的装配验收器读取实际几何。原始 API 响应与每次阶段验证保存在生成运行目录。可离线重放已经验证的运行。KCS 没有公开的原船设计工序。NAPA 的结构交换样本提供另一艘船的板件、骨材和开孔从属关系。`ocx_inventory.py` 将其提取为带尺寸符号的最终状态图。[NAPA 中舯结构样本](https://3docx.org/en/napa-designer) · [管件及阀门来源](https://github.com/oddtopus/flamingo/tree/0f20871bdb7f0e32448d7a641c5e064322a92c5b)

其他领域各自从公开 CAD 提取基准。机翼案例保留 NASA 的英寸单位记录，内核转换后在真实翼面求截线并建立翼肋和孔。车身案例从 DrivAerML 的 STEP 候选车身面提取不同站位的原生截线。机器人案例识别原始夹爪的同轴阶梯孔，生成检具并测量销与孔壁的实际间隙。[NASA CRM-HL](https://commonresearchmodel.larc.nasa.gov/high-lift-crm/high-lift-crm-geometry/reference-geometry/) · [DrivAerML](https://huggingface.co/datasets/neashton/drivaerml) · [Movens 机器人 CAD](https://github.com/rookidroid/movens/tree/af7835ca81f0c80e43b7e673adb585e2511bdd5b/cad)

仓库内附四组实跑符号程序。船舶示例可将上面的 `<model-run-directory>` 替换为 `examples/kcs_shoulder_run`。其余三个案例的离线复算命令如下。[实测记录](quality/surface_case_audit.json)

```powershell
python crm_surface_case.py --source data/nasa-crm/wing01.stp --proposal examples/crm_wing_ribs.json --out out/nasa-crm-ribs
python car_surface_case.py data/civil-references/DrivAerML-run1.step --replay examples/drivaer_panel.json --out out/drivaer-body-panel
python gripper_surface_case.py data/civil-references/Movens-Gripper-Left-B.step --replay examples/movens_gauge.json --out out/movens-gripper-gauge/verified
```

</details>
