# 工程数据、建模任务与实测结果

本轮从 27 张工单取得 27 个可独立复核的结果。保留原有轴套和 NAPA 洗涤水管案例后，发布库共有 29 个案例。43 次在线会话中有 31 次通过验收，23 张工单在首次会话通过。工单、图纸条件和程序在实验中有过修订，这些数字描述本次开发过程。评审由 Codex 编写的工单和原生几何检查代行，尚无人类设计师盲评。

![真实工程件上补全的几何](renders/public-engineering.png)

## 数据从哪里来

| 来源 | 已固定的输入 | 本轮实际验收 |
| --- | --- | --- |
| NTNU 科考船 R/V Gunnerus | 实船模型、设备分组，双层底与甲板、纵剖面、横剖面、机舱、舱柜、潜水平台的 DXF 和 PDF，以及原生 STEP 压缩包 | 在 0 号横剖面隐藏右舷两条圆形轮廓，从保留的左舷几何和中线补回。用原图实体核对中心、半径、数量、平面 |
| Original Prusa i3 MK3S | 厂家发布的 13 个 STEP 零件 | 在挤出机本体和 Y 轴电机座各移除一处真实圆柱孔壁。模型从补料后的完整零件开始复原，双向布尔差测量整件多料和少料，四项均为 0 mm³ |
| NASA/JPL Open Source Rover | 教学六轮车车体 7 张激光切割 DXF 和 3 个 STEP 电气零件 | 5 张 DXF 上的配对轮廓恢复，经原图遮蔽实体核验。侧板同时含直线、圆弧、槽口及其余安装孔 |
| openBrushograph | 真实绘图机器人 X–Y 龙门系统的 FreeCAD 原始工程，14 个零件体、草图、孔、切槽和圆角历史及逐步 B-rep | Y 轴导轨、X 轴滑座、X 轴限位座、Y 齿条配合件共 4 次历史续写，使用原设计选区和半径符号。每个结果和作者的下一版实体双向布尔差均为 0 mm³ |
| Universal Robots UR5e | 厂家 URDF 宏、标称运动学、关节限位和 7 个连杆碰撞网格 | 已校验文件哈希，六轴关节生成仍待验证 |
| NAPA Open HCM、SIMMAN KCS | 原生 OCX 船体结构与 IGES 船体曲面 | 新增 3 张服务管穿越工单，对选中管位、未选中管位、两处管径和截面变化分别回放 |

上述前五个项目的 49 个输入分别记录仓库、提交、文件路径、字节数和 SHA-256。原始建模历史、从成品抑制几何后产生的题目、二维图纸遮蔽是三种不同的评价方式。另有 10 张机械零件工单和 2 张装配工单由本项目编写。这 12 张工单使用图纸对应的独立实体，同时改变一项驱动尺寸复核。完整输入清单、每次调用与受遮蔽的图纸检查分别可查。[文件清单](../quality/engineering_sources.json) · [案例及建模历史](verified_cases.jsonl) · [验收索引](../quality/live_checks.json)

![绘图机器人真实历史前后对照](renders/brushograph-history.png)

六个完整三维零件均导出为原生 BREP 并读回核验。四个绘图机器人零件的 STEP 交换文件也通过整件双向布尔校验。两件 Prusa 零件重新导出成 STEP 后，OCCT 对读回件的布尔比较返回无法判定，交付采用已验证的 BREP。这个问题与上表中原生计算结果对厂家原件的零差异测量分开记录。[交换验证记录](../quality/engineering_exchange.json)

Gunnerus 于 2006 年投入使用。船体及设备视图取自 C-JOB / NTNU 发布、源于 polarkonsult 原始设计的工程模型，按 SFI 分组着色。整船参考模型和图纸由原作者提供，本轮生成范围是上述剖面局部。原生 STEP 压缩包为 165,768,980 字节，展开的 STEP 为 762,726,813 字节。Gunnerus 资料适用 CC BY-NC 4.0。[NTNU 实船资料及视频](https://www.ntnu.edu/gunnerus/) · [图纸、三维浏览和署名](https://shiplab.github.io/gunnerus/)

![Gunnerus 船体和真实甲板设备](renders/gunnerus-vessel.png)

Prusa 项目许可为 GPL-2.0，JPL 教学车为 Apache-2.0。openBrushograph 硬件默认采用 CERN-OHL-S-2.0，文档及原项目图片采用 CC BY-SA 4.0。UR5e 相关描述见厂商仓库该修订的许可说明。图中各工程件据其原文件重放或渲染。[Prusa 原始 STEP](https://github.com/prusa3d/Original-Prusa-i3/tree/529e5ad6892ce3b25015b7cca7f0481b8335a76c/Printed-Parts/STEP) · [JPL 设计与装配说明](https://github.com/nasa-jpl/open-source-rover) · [openBrushograph 工程与原作者说明](https://github.com/openBrushograph/openBrushograph_hardware/tree/a732d9af96351fa4e408727a21ae8bfeda7d408e) · [UR5e 官方描述](https://github.com/UniversalRobots/Universal_Robots_ROS2_Description)

## 人工设计序列的离线检查

扫描 Autodesk Fusion 360 Gallery Reconstruction r1.0.1 官方 ZIP 中全部 8,625 个设计、172,789 条序列记录。每个设计都有配套的最终 STEP。检查序号、实体所在阶段、草图曲线引用、被拉伸轮廓的归属和先后关系，官方训练及测试分区均通过这些静态检查。按原记录计，新建体 10,304 次、合并 4,711 次、切除 4,299 次、求交 19 次。该语料可检验引用生命周期和工艺分布，本次扫描没有调用模型。复杂曲面、装配与船舶工艺的推荐结果另由实际工单评估。[Autodesk 原论文与数据](https://www.research.autodesk.com/publications/fusion-360-gallery/) · [本地实测汇总](../quality/fusion_timeline_report.json)

## 缓存、等待和费用

- 43 次工单会话共 581 次有计量回执的 API 调用，包含失败、修订和在途作废的工作。缓存命中 3,191,936 个输入 token，未命中 416,775 个，输出 39,196 个，输入加权命中率 88.45%。单次请求用时 P50 为 0.85 s，P95 为 1.89 s。按 2026-12-03 Flash 公布的谷时与峰时单价分别折算约 0.096 至 0.191 美元，此为工单 API 费用估算。缓存对照、较早的两个示例和本地计算另计。[会话明细](../quality/workshop_report.json) · [DeepSeek 价格](https://api-docs.deepseek.com/quick_start/pricing/)
- 缓存对照固定 8 个原生快照及同一轮模型反馈编码，交替两种请求顺序。最终紧凑编码使决策侧未命中量从 5,607 降至 5,477 个 token，命中比例从 74.65% 变为 74.50%，单次决策 P50 从 0.57 s 变为 0.65 s。更早的完整前缀试验有更高的未命中量。两组留有逐次回执，一次早期解析失败的试调用没有完整对照，未计入配对数据。[对照数据](../quality/cache_comparison.json) · [服务端前缀缓存说明](https://api-docs.deepseek.com/guides/kv_cache/)
- 工单评审循环会立即索取下一步。此轮最终入选的 27 个会话有 79 次展示，其中 0 次在索取时已就绪。服务端输入缓存与候选步骤预计算是两个指标。当前记录未测真实设计师停留时间和交互满意度。[逐步等待记录](../quality/live_checks.json)

## 可复现入口

在仓库根目录、已安装依赖的虚拟环境中运行。第一次取源需要网络，验证及索引随后可离线运行。启动新的生成会话需要 DeepSeek 凭据。

```powershell
python cad_next_step.py fetch-hull napa
python cad_next_step.py fetch-hull kcs
python cad_next_step.py fetch-sources
python cad_next_step.py verify --cases examples/verified_cases.jsonl
python cad_next_step.py index-cases
python cad_next_step.py search "gantry tangent blend"
python cad_next_step.py work-orders
python cad_next_step.py run --example brush_x_carriage
```

运行中的会话接受 `{"op":"next","wait_s":60}`、`accept`、`reject` 和 `edit`。交互示例以已保存的设计师几何为起点。编译器提供有类型的尺寸符号、接收特征、点数组结构、目标孔型和界面尺寸；求解器已验证的装配约束可通过当前修订的 `@solved` 引用提交。原几何、程序和真实 API 回执保留在同一案例记录内。

```powershell
python cad_next_step.py compile-drawing --document examples/pump_seal_drawing.json
python cad_next_step.py fetch-sources --all
python -m quality.render_public_cases --export-dir out/engineered-parts
python -m quality.audit_fusion --archive PATH_TO_OFFICIAL_ZIP --out quality/fusion_timeline_report.json
```
