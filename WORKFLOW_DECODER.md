# 本地工程序列预测实验

工作台的通用推荐器之外，这个实验提供可独立调用的本地 decoder。输入分为任务、当前内核观测和已经发生的建模历史，输出是一条带引用的操作及其结束标记。继续执行需要把实际建模结果反馈给下一步。训练和盲测均保留原始符号，尺寸值由执行端绑定。单独的源符号注意力层只访问当前提案之前的符号。分支的批量接口可给同一个前缀采样，也可以为一批不同的工程任务各出一步。[推理入口](workflow_runtime.py) · [因果注意力与符号指针](workflow_decoder.py)

版本库保留当前实测分数、权重校验和与数据划分。下文的完整权重和逐例报告位于本地工作目录。[本次实验的可核对摘要](quality/workflow_decoder_study.json)

当前两个权重的专用符号指针覆盖九个局部引用 `S0` 至 `S8`。任务、内核和历史共同决定注意力；同一符号在输入中多次出现时，其复制概率相加。关系类型与操作由 decoder 生成，尺寸由执行端绑定。公开 Zero-To-CAD 题只监督作者的下一操作名，Fusion 题可监督特征参数角色但缺少原生内核观测。对于同时需要数十个实体引用的大装配，目前还缺少实测。[符号机制](workflow_decoder.py) · [数据构造](workflow_corpus.py)

## 可以直接使用的权重

| 用途 | 参数 | 上下文上限 | 本地文件 |
|---|---:|---:|---|
| 大模型研究对照 | 256,147,457 | 8,192 | [验证集选中的大模型](out/workflow-decoder/large-pointer/best.pt) |
| 小模型 CPU 或 GPU 推理 | 15,820,801 | 4,096 | [小模型权重](out/workflow-decoder/compact/best.pt) |
| 小模型 CPU INT8 部署 | 同上 | 4,096 | [独立 INT8 文件](out/workflow-decoder/compact-cpu-int8.pt) · [仅推理离线包](out/workflow-decoder/offline-cad-proposals.zip) |

从仓库根目录用装有 PyTorch 的 Python 运行。例如下面的输入含同一艘船上两种任务，以及不同进度下的八个公开前缀。输出 JSONL 中 `tokens` 是模型原始提案，`ended` 说明模型是否自行结束了这一条操作。

```powershell
.\.venv\Scripts\python.exe workflow_runtime.py out/workflow-decoder/compact-cpu-int8.pt examples/workflow_kcs_requests.jsonl --batch-size 8
```

## 数据与训练

主语料有 39,886 条记录，32,688 条属于训练集。Zero-To-CAD 使用原作者下一操作监督，无工艺文字时标为作者续写；带内核观测的记录来自已执行前缀，其余显式标记未观测。Fusion 360 Gallery 保留真实草图、约束及特征历史。拉伸题需要一同预测轮廓、布尔模式、方向与长度角色。另行构造船舶穿舱、固定与滑动装配、CAE 区域准备等有明确干预条件的任务。合成题的工序、符号随机化和优劣对由代码定义，公开船体提供几何，实际采用的管路设计要求由本实验指定。按来源工程、零件签名或合成族隔离数据。[主语料清单](out/workflow-decoder/corpus.json) · [Fusion 360 Gallery](https://www.research.autodesk.com/publications/fusion-360-gallery/) · [Zero-To-CAD](https://huggingface.co/datasets/ADSKAILab/Zero-To-CAD-1m)

长历史补充集直接读取原始 Fusion 事件时间线，有 108 条训练、7 条验证、4 条测试，分别来自 21、6、2 个互斥工程。原始前缀长 2,049–7,557 token，较大的符号编号经可逆编码后最长 14,496 token。超过模型上限时保留任务、内核和最近的历史，并为输出预留空间。[长历史清单](out/workflow-decoder/long-history-manifest-extended.json)

RTX 3080 10 GiB 上先用完整前向、反向及 AdamW 更新探测显存，再训练。2.56 亿参数模型先训练 2,000 步，再加入符号指针、长工程历史与经回放确认的偏好，训练 1,800 步，按验证交叉熵选中第 1,650 步。第二阶段实际最长训练序列 8,188 token。小模型从头训练 2,600 步，实际最长 4,093 token。两种模型的训练预算、学习率和初始化不同，分数差异包含这些因素。两个阶段同时改了数据与结构，无法用前后得分单独识别符号指针的贡献。[容量实测](out/workflow-decoder/capacity.json) · [大模型](out/workflow-decoder/large-pointer/training.json) · [小模型](out/workflow-decoder/compact/training.json)

使用现有本地公开数据复建流程的入口如下。每个训练目录要求是新目录。配置中的迭代、随机种子、分词表、语料哈希和参数全部可查，权重及完整数据存在本机的 `out/workflow-decoder`。

```powershell
python workflow_corpus.py
python workflow_long_history.py --extended
python workflow_train.py --data out/workflow-decoder/workflow_rows.jsonl --extra-data out/workflow-decoder/long-rows-extended.jsonl --out out/workflow-decoder/repro-compact --width 384 --layers 8 --heads 6 --context 4096 --symbol-pointer --steps 2600 --check-every 200 --val-rows 64 --tokens 2048 --batch 40 --lr 0.00048 --long-fraction 0.045 --memory-mib 4400
```

## 工程效果与边界

目前没有充分证据判断哪种参数规模泛化更好。两个权重各自只有一个训练种子，训练预算、初始化和课程不同。已有的六对反馈来自代理设计师，完整的人类偏好训练与独立大工程盲测仍待开展。在 308 个未见公开前缀上，小模型相对大模型的配对命中率差为 +0.32 个百分点，95% 区间为 −4.82 至 +5.48 个百分点。模型的部署成本、生成池覆盖率和独立工程通过率应分别比较。[配对结果](quality/workflow_prefix_overlap.json) · [生成与语义排序实验](WORKFLOW_RANKING.md)

在 359 个相同公开前缀上，旧 51 万参数历史模型、普通大模型、加符号指针的大模型和小模型的下一操作首选分别为 158、159、171、172 次命中。上一步频率基线命中 163 次。配对重采样按零件计，大模型和小模型相对频率基线的 95% 区间均包含零。在独立的长历史测试中，256、1,024、4,096 和 8,192 窗口的完整操作均为 1/4。没有长上下文稳定改善泛化的证据。[配对评测](out/workflow-decoder/paired-public.json) · [长上下文对照](out/workflow-decoder/long-eval-large.json)

工程隔离之后，部分零件仍有完全相同的开工步骤。359 个公开测试输入中，有 51 个在另一个训练零件中出现过，40 个连下一操作也相同。单独取其余 308 个未见过的前缀，频率基线、小模型、大模型分别命中 142、145、144 次。按零件重采样，小模型相对基线的 95% 差值区间为 −4.13 至 +6.10 个百分点。即使对公开作者下一步猜得准，也需要几何回放和用户接受记录来判断任务是否真正推进。[重复前缀与泛化对照](quality/workflow_prefix_overlap.json)

两种最终模型在 KCS 船壳截面的舱壁和独立 NAPA 船体 OCX 腹板上，各自用首选序列完成了两种指定管线的穿舱任务。对已生成的同一序列，分别检验孔径、选中的路线、无关路线和移动后的构件。两模型都通过固定和滑动装配的两个自由度检查。小模型 INT8 在四项 CAE 前处理任务中选对支承、载荷与接触区域；大模型四次都把支承面又选成载荷面。CAE 试验只验几何引用和工况准备，没有网格收敛、有限元求解或实测验证。[大模型船体与装配](out/workflow-decoder/final-kcs-native.json) · [独立 OCX 几何](out/workflow-decoder/final-napa-native.json) · [CPU INT8 对照](out/workflow-decoder/compact-int8-kcs-native.json) · [CPU INT8 独立几何](out/workflow-decoder/compact-int8-napa-native.json)

固定 INT8 权重，使用同一批 96 条留出合成穿舱前缀，仅改变输入。完整动作命中数在全输入时为 94，移去任务后为 42，移去内核观测后为 16。真实几何的改参检验重放了生成的操作；模型能否在操作中途接收到改变后的几何事实并重新规划，仍需独立测试。[输入消融](out/workflow-decoder/eval-compact-portable-int8/report.json)

批量符号求值器把多个候选的孔径依赖一次用于多种改参，同时保留各候选原有引用。单个候选和单个改参用标量更快；512 个候选与 256 种改参时，向量化评估较已缓存重复表达式的标量实现快 4.71 倍。该计时只涵盖符号求值。候选采样速度、不同项目前缀的服务速度和内核可执行性应分别读取。[符号算子对照](out/workflow-decoder/relation-performance.json) · [不同任务的 CPU 吞吐](out/workflow-decoder/distinct-task-throughput.json)

## 离线积累与有网评审

在 96 个来自不同留出合成族的任务上交错发送穿舱、装配和 CAE 请求。小模型在四线程 CPU 上使用 INT8，按到达顺序每批 16 项时为 28.75 项/秒；用 `--batch-size 16 --length-window 96` 在窗口内按长度分组并恢复输出顺序后，为 108.97 项/秒。两者都逐 token 命中 96/96。计时从请求已在队列中开始，只测预热后的解码。对同一穿舱前缀多次采样时，模型通常重复同一解，批量速度不能用于估计不同设计的产量。[交错请求的逐次计时与输出核对](out/workflow-decoder/mixed-scheduler.json)

推理时可用 `--feedback-db` 保留符号前缀、提案、实际结束状态、权重和内核版本，随后记录接受、编辑或撤销。完整路径测试使用普通大模型在九个新抽取的训练场景上实际生成的提案，逐条保存原始输出及其结束标记。Codex 代理设计师在查看标准答案前接受 3 条、修订 6 条。其中一条孔径修订通过 OCCT 标定板三次改参，五条通过合成工序契约。例子中，任务要求装配滑块时，模型选中了座面而非安装件作为第二个对象。纠正对象引用后复核通过。[原始提案](out/workflow-decoder/design-proxy-eos-blind.jsonl) · [逐项评语](out/workflow-decoder/design-proxy-eos-reviews.jsonl) · [导出的六条偏好](out/workflow-decoder/preferences-eos.jsonl)

学习用所选与被拒动作首次分歧的 token 计算成对偏好损失，叠加普通续步监督。`workflow_cycle.py` 从相同权重和扩展词表出发，核对初始张量哈希。使用这六条偏好进行 180 步配对训练，96 个公开验证前缀比对照组多命中 5 次。穿舱验证交叉熵下降 0.001976，CAE 准备上升约 0.0000009。这一上升触发预先设定的逐域回退检查，筛选结果为失败。权重仅归档为研究候选。微小的损失差尚不足以判断实际工程效果。首次试验另有 9 条评审和 7 条修订，并对一条合成样例完成了真实 DeepSeek V4.1 Flash max 调用与 OCCT 回放；当时保存的模型记录缺少结束标记。这些历史样本用于过往大模型续训和已归档实验，新版训练入口会拒绝它们。[带结束证据的配对试验](out/workflow-decoder/feedback-cycle-eos/cycle.json) · [历史配对试验](out/workflow-decoder/feedback-cycle-shared-vocab/cycle.json) · [历史联网回执](out/workflow-decoder/synthetic-teacher-demo.json)

现场反馈默认留在本机。显式授权单条记录并指定项目后，重连可发送脱敏的符号任务、内核状态和候选操作。项目名、原始尺寸、路径和备注留在本地。现场修订进入训练还需要独立准入，且需项目注册的本地验证器在同一夹具上重放两条操作，确认所选通过、被拒失败。公开 KCS 夹具保留作测试。新版真实联网测试从六条修订中选出一条合成的压载管开孔案例。DeepSeek V4.1 Flash max 独立选回管外径 `S0` 与直径余量 `S5`，与代理评审一致，通过 OCCT 三次改参，按同一案例只计一次。现场协议采用本地测试。[真实教师回执](out/workflow-decoder/synthetic-teacher-eos.json) · [授权和回放测试](test_workflow_feedback.py)
