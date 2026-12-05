# 物体语义关系与场景优化

Vid2Scene 在 Stage 5 判断每个实例由什么支撑、附着在哪里，以及是否还有额外接触。这些关系首先用于修正 Stage 4 输出的姿态，再写进组件级场景图。启用导出后的 Agent 优化时，场景图提供物体和部件的上下文，有效支撑链控制重新落座和整组验收，经过审核的必需接触还会参与版本验收。

## 1. 关系证据从哪里来

关系推断发生在实例去重、可选误检审查、sand3d 资产替换和 Stage 4 MASt3R 视觉对齐之后。`category:index` 表示该场景中审查后保留的实例，例如 `sofa:0` 和 `throw pillow:1`。自动推断时，每个目标用一张 SAM3 最优帧，目标框用红色，其他同帧且掩码面积至少 50 像素的实例用白色框，框旁标实例 ID。请求同时提供可见实例已导出的 sand3d 部件名。Codex 还会收到源码和部件目录的路径。模型返回具体部件时，校验其 ID 属于对应实例的清单。标注图保存在 `relations/`。见 [main.py](../main.py)、[relation_inference.py](../src/relation_inference.py)、[agent_backend.py](../src/agent_backend.py)。

`--category_path` 可提供类别到关系的 JSON 映射。直接落地、贴墙等已指定关系按 `source: manual` 和置信度 `1.0` 写入，跳过该实例的视觉关系调用。指定 `supported_by_other_objects` 或 `attached_to_other_objects` 时，仍需从图像里选出支持该关系的具体实例。代码会核对目标 ID 存在且与被放置物体不同；无有效目标时，主关系降为 `unknown`。`on_floor`、`on_wall`、`in_wall` 等旧写法通过别名归一化。见 [relation_utils.py](../src/relation_utils.py)、[relation_inference.py](../src/relation_inference.py)。

提示词要求用可见接触判断。只有目标底部确实落在另一独立物体的上表面，才应判为物体支撑。椅子坐落在地毯上仍判为地板支撑。侧面倚靠可作为次要接触，遮挡严重且对象归属难判时保留 `unknown`。目视选中的承重部件记录在 `proposed_support_component_id` 中，供后续几何选面参考。只能判断物体级关系时，部件 ID 留空。

## 2. 当前有哪些主关系

| 关系标签 | 典型例子 | Stage 5 的几何作用 | 组件级场景图中的表达 |
| --- | --- | --- | --- |
| `supported_by_floor` | 沙发、桌子、站在地毯上的椅子 | 按重力扶正。物体底距地面绝对值小于 `0.30` 时平移到底面 `z=0` | `supported_by` 指向 `floor`，表面为 `floor/top#0` |
| `attached_to_wall` | 画框、墙挂物 | 最近墙面通过吸附条件后，将网格背面贴到墙内侧 | `attached_to` 指向墙段，`attachment_kind=wall_mounted` |
| `embedded_in_wall` | 嵌入墙面的普通实例 | 对齐墙面，将实例变换的原点吸附到墙内平面 | `attached_to` 指向墙段，`attachment_kind=wall_embedded` |
| `supported_by_other_objects` | 桌上的杯子、沙发上的抱枕 | 扶正后，按支撑顺序放到支持物体的实际朝上表面，可做有界 XY 微调 | `supported_by` 优先指向支撑物的命名部件，记录选中的表面 ID |
| `attached_to_other_objects` | 挂在衣架横杆或另一个物体挂钩上的物品 | 进入通用扶正规则，当前位姿实现只处理朝上方向 | `attached_to` 优先指向可解析的挂钩、横杆等部件，`attachment_kind=hanging` |
| `hanging_from_ceiling` | 吊灯 | 进入通用扶正规则，悬挂高度沿用视觉对齐结果 | `attached_to` 指向逻辑节点 `room/ceiling`，`attachment_kind=ceiling_hanging` |
| `none` / `unknown` | 明确独立的实例 / 接触或目标不明确 | 通用扶正，保留位置 | 保留实例与部件，实例主关系记为 `unresolved` |

常规扶正使资产局部 +Y 指向房间 +Z，尽量保留正面在 XY 的朝向，默认跳过 `0.1°` 以内的倾斜。墙约束同时令局部 +Z 指向室内墙法向。矩形房间选四个墙平面，拟合外壳则比较到有限墙段的距离，并检查网格能否放进该段，必要时沿墙切向略移。墙吸附默认容差为 `1.0` 个重建单位，超出条件时记录跳过原因；墙类实例若底面穿过地板，还会向上纠正。`wall_candidates.json` 提供分割拟合平面的诊断，贴墙使用实际房间周界。见 [sp_refinement.py](../src/sp_refinement.py)、[main.py](../main.py)。

闭合门窗经过独立的结构定位，使用自己的 SAM3 轨迹、完整 SAM3D 网格和墙约束。门底落地也是其安装规则，导出图中的主边为绑定实际墙段的 `attached_to`，类型为 `embedded_structure`。普通物体被标为 `embedded_in_wall` 时，得到的是位姿吸附；墙洞由通过安装校验的专用门窗结构生成。见 [房间外壳生成与墙面凸凹识别](room_shell_generation.md)、[structure_sam3d.py](../src/structure_sam3d.py)、[scene_structure_graph.py](../src/scene_structure_graph.py)。

## 3. 场景精化如何按支撑链落座

1. **先处理基础姿态。** Stage 5 先执行落地、贴墙、嵌墙和通用扶正，再处理物体间的向上支撑。`support_graph.json` 的 `edges` 按“支撑物 → 被支撑物”组织。拓扑排序让支撑物先定姿，遇到排序受阻的支撑环时按置信度和实例 ID 确定性地删边，记录 `broken_edges`，后续按 `effective_support_of` 执行。挂钩附着、天花板悬挂和次要接触只提供对应的关系信息，物体落座链只纳入 `supported_by_other_objects`。见 [support_graph.py](../src/support_graph.py)、[main.py](../main.py)。
2. **从实际网格提取支撑面。** 将支撑物的部件转到世界坐标，筛选法向 `n_z > 0.94` 的朝上三角形，按高度聚成候选，并记录部件、面 ID（如 `seat_cushion#0`）、高度、面积和 XY 足迹。优先使用 sand3d 命名部件；缺少部件时从原始网格提取。目标足迹取底部一定高度范围内顶点的 XY 凸包。候选按投影重叠率、面紧实度和高度差排序，可区分同一物体上不同高度的座面、扶手和搁板。见 [support_surfaces.py](../src/support_surfaces.py)。
3. **Agent 选择已有候选，几何规则复核。** `--support_surface_backend dsh` 是默认选项，实际调用选定后端的本地 Agent，使用标注帧以及可用的 sand3d 程序和部件清单，从确定性的候选表选择。返回的支撑实例、面 ID 和部件要匹配候选。放置时按当前位姿重新提取候选并检查所选面的重叠或高度合理性。`--support_surface_backend geometric`、缺少有效指派或指派未通过检查时，直接走几何排序。该排序优先选足迹重叠率达到 `--support_min_overlap`（默认 `0.05`）的面；若候选都低于阈值，仍可返回最高分候选，因此要结合实际落座报告判断。见 [surface_relation.py](../src/surface_relation.py)、[support_surfaces.py](../src/support_surfaces.py)。
4. **移动目标，记录实际接触。** 在 Z 方向移动到选中的支撑面，落座步骤保持已求出的旋转和尺度。默认可在足迹重叠低于 `0.50` 时向支撑面内部做 XY 吸附，最大 `0.30` 个重建单位。命名软部件可带 `0.005` 个单位的下沉；`--support_sink` 的数值直接加到落座高度，默认为 `0`。完全没有可用面时走 `aabb_fallback`，仅在两物体 XY 包围盒重叠时把底部移到支撑包围盒顶部。断环的目标记录 `cycle_fallback` 并沿用第一阶段姿态。见 [support_surfaces.py](../src/support_surfaces.py)、[sp_refinement.py](../src/sp_refinement.py)、[main.py](../main.py)。

例如，`sofa:0` 先按地板关系扶正落地，再从已经定位的沙发提取座垫支撑面。`throw pillow:1` 的底部投影和座垫候选匹配后，抱枕落到座面。最后的支撑部件可能是 `sofa:0/seat_cushion`，对应表面 `seat_cushion#0`。同一物体若还有靠背接触，由几何接触验证单独处理。

## 4. 组件级场景图与次要接触

`scene_structure_graph.json` 的主边从**子节点指向其父支撑或附着节点**，方向与 Stage 5 `support_graph.json` 中的 `edges` 相反。图以 `floor` 为根，墙段和天花板以 `room_anchor` 接入根，各部件以 `assembly` 接入所属物体。每个已解析物体有一条主边，类型为 `supported_by` 或 `attached_to`。部件无法解析时可保留到整个物体的 `object_fallback`，墙段或关系未解析时记录 `unresolved`。图校验端点、主边数量、部件归属与主关系环；图里保存拓扑和标识，位置、包围盒和几何在场景状态和 GLB 中。见 [scene_structure_graph.py](../src/scene_structure_graph.py)、[room_wall_segments.py](../src/room_wall_segments.py)。

Stage 5 淘汰的环边记录在有效支撑表里，原始 `instance_relationships.json` 仍保留推断出的目标 ID。组件图构建还会读取原始关系，若主关系在图中仍成环，图校验会报错。排查此类问题时，应同时核对 `broken_edges` 和实例的 `support_instance_id`。使用 `--disable_replacement` 时也需注意当前状态构建从资产清单枚举家具；该模式写出的替换清单为空，初始关系与位姿处理仍可在 Stage 5 报告里查到。见 [main.py](../main.py)、[state.py](../src/scene_agent/state.py)、[scene_structure_graph.py](../src/scene_structure_graph.py)。

次要接触描述主关系之外的局部接触。视觉推断每实例最多提议三条，目标来自同帧已标注实例。`target_component_id` 可指向资产清单里的具体部件，留空时保留物体级候选。旧报告里的 `target_part_hint` 仍可用于匹配。导出后，系统对实际 GLB 世界坐标三角形做最近面距离、相对法向、有效接触样本和穿入深度检查。闭合部件用符号距离，开放部件用局部表面残差。通过才写成 `resolution=verified` 的次要边。

| 次要关系或状态 | 几何含义及后续用途 |
| --- | --- |
| `touching` | 有额外的贴近或接触，例如物体侧边贴到另一个对象。需要面对面的近距离样本，并检查穿入深度。 |
| `leans_against` | 物体在地板或另一物体上获得主支撑，同时在底部以上有侧向倚靠。额外检查目标接触面的法向近水平。 |
| `observed` | 自动推断后通过几何验证的接触，供 Agent 理解局部空间。新版本若失去该接触，可从当前图中移除。 |
| `required` | 从人工审核的接触文件导入，要求有来源和原因。版本重建时重测，接触失效阻止验收。 |

这两类次要边用于几何验证和语义上下文。支撑链传播只使用 `effective_support_of`，所以一个物体轻触沙发或侧靠柜子时，移动沙发或柜子只会触发接触重验。离线工具还支持经审核的房间或部件端点。见 [physical_contacts.py](../src/physical_contacts.py)、[state.py](../src/scene_agent/state.py)、[scene_structure_graph_tool.py](../outputs/scene_structure_graph_tool.py)。

## 5. 关系怎样影响导出后的版本优化

主流程完成 Stage 5 和场景导出即可得到初始结果。`outputs/run_scene_agents.py` 可对已有场景启动额外优化，典型输入是完成 `--metric_scale` 的场景，因为位置、尺寸和物理检查使用米制阈值。Coordinator 默认最多 3 轮，每轮最多 6 个对象共享建模与位姿预算，使用 3 个 worker。见 [run_scene_agents.py](../outputs/run_scene_agents.py)、[workflow.py](../src/scene_agent/workflow.py)。

1. **给角色提供约束上下文。** Critic、Placement Planner、Modeler 获取对象简报，里面有主关系、支撑物及部件、被它支撑或附着的物体和已验证的次要接触，另有实际相机帧与渲染证据。建模修改沙发时，沙发座面的部件名和实际承托面会影响抱枕的重新放置。Planner 可提出有界位姿、尺寸或门窗几何修改；矩形边界修复只针对缺少 SAM 墙面支撑的回退边，已拟合的非矩形周界另有实际墙段约束。见 [workflow.py](../src/scene_agent/workflow.py)、[placement.py](../src/scene_agent/placement.py)。
2. **重建版本并沿有效支撑链重新落座。** 修改某个支撑物或被支撑物后，`repair_support_chain()` 从该支撑物更新后的几何重提取候选，优先沿用仍可用的表面 ID。修正了中间物体时，继续处理下游。失去全部可用支撑面会让候选版本构建失败；同一支撑面且矩阵在 `1e-5` 内的重算视为无变化。新的 `scene_state.json` 和场景图随版本一起记录更新的支撑面、部件与位姿。见 [revisions.py](../src/scene_agent/revisions.py)。
3. **用几何验证区分接触、悬空和碰撞。** 校验会从实际几何重测有效支撑链的垂直间隙和底面足迹重叠。间隙绝对值超过 `0.035 m` 或重叠低于 `1%` 会报告错误，同时还检查 GLB 节点、资产、门窗洞口和相机布局。物理检查以 AABB 粗筛，使用表面采样、闭合网格 SDF 或明确标注局限的开放网格估计。对支撑物与目标物，只有落在所选支撑面足迹及其附近高度的采样才在两个检查方向获得接触豁免，因此抱枕与坐垫的合法接触可保留，远离座面的靠背穿插仍会进入碰撞检查。新增或变严重的高置信问题、必需接触失效和支撑间隙问题都可能阻止版本接受。见 [evaluate.py](../src/scene_agent/evaluate.py)、[physics.py](../src/scene_agent/physics.py)。
4. **独立复核，再发布或放弃候选版本。** 确定性检查通过后，Verifier 比较真实帧与前后版本渲染。普通位姿变更若发生超过 `0.03` 的 mask IoU 降幅，会被确定性检查拦下；资产调整、支撑重新落座以及满足证据条件的物理修复等允许交由独立视觉复核。真正发生变化的支撑物与目标一起接受检查，有效支撑链中一处失败时，Coordinator 将同一支撑连通组相关修改一并移出候选。通过验收才更新当前 `final_scene.glb` 和状态，版本目录保留每次候选的补丁和报告。见 [workflow.py](../src/scene_agent/workflow.py)、[evaluate.py](../src/scene_agent/evaluate.py)、[revisions.py](../src/scene_agent/revisions.py)。

例如，重建沙发使座垫变高时，抱枕会重新落座。即使沙发外形更接近视频，抱枕若因此悬空、穿进靠背或在独立复核中被判变差，涉及这个支撑组的修改就无法按原方案合入。

## 6. 如何追踪某个对象的关系和优化结果

| 输出 | 查看重点 |
| --- | --- |
| `relations/*.jpg` 和 `instance_relationships.json` | 支撑对象来自哪一帧、主关系和来源、次要接触候选、实际支撑面及墙面吸附结果 |
| `support_graph.json` | `order`、`broken_edges`、`effective_support_of`，用于确认真正执行的支撑顺序 |
| `support_placements.json`、`orientation_metrics.json` | 选面来源、移动前后底部高度与重叠、AABB/断环回退、最终倾角 |
| `stage5_surface_dsh/surface_candidates.json` 和 `validated_assignments.json` | Agent 选面时可用的候选、通过校验的指派和拒绝原因。仅 Agent 选面分支会产生这些文件 |
| `scene_structure_graph.json` | 当前节点、主关系、经过验证的次要接触、未解析与部件回退记录 |
| `scene_revisions/<revision>/patch.json`、`validation.json`、`physics_report.json` | 哪些物体重新落座、支撑或接触失效的原因、物理见证点及相对父版本的回归 |
| `agent_optimization/<run_id>/run_report.json` | 各轮提出的修改、优先级、验证结果和实际接受的版本 |

已有输出可用项目工具查询单个实例。把示例中的路径和对象 ID 换成该场景的值。

```bash
python outputs/scene_structure_graph_tool.py outputs/scene_name \
  --instance 'sofa:0' --check
```

查询返回该对象的主关系、受它支撑或附着的对象、次要接触和未解析状态。要追查“抱枕为何浮空”，可以从抱枕的主关系确认支撑对象，再读 `effective_support_of` 和 `support_placements.json` 看是否执行了落座，最后用版本的 `validation.json` 核对实际重测的高度差和重叠。见 [scene_structure_graph_tool.py](../outputs/scene_structure_graph_tool.py)。
