# 关键实现细节

本文记录当前实现中容易误改的数据契约和几何约束。总体思想见 [system_overview.md](system_overview.md)。

## 1. 坐标、相机与数据约定

- VGGT-Omega 输出逐帧 RGB、深度、置信度、世界点、内参和 OpenCV 风格 world-to-camera 外参。
- 房间内部使用 **Z-up**，地面接近 `z=0`；最终 GLB 使用 **Y-up**。
- SAM3D 返回局部 `original_mesh` 和局部到世界的 `T`，不是已经摆好的世界网格。
- sand3d 资产规范坐标为 Z-up、正面 `-Y`；家具烘焙到 SAM3D 的 Y-up 局部坐标后继承 `T`。
- Stage 4 的世界增量更新遵循 `T_new = delta @ T_previous`。
- 深度以米乘 1000 后保存为 uint16；逐帧内外参分别在 `extrinsics/`、`intrinsics/`。
- 实例轨迹是 `{frame_id, mask}` 列表；mesh、mask、最优帧和关系过滤必须同步。

## 2. 房间边界、层高与墙洞

`src/room_structure.py` 在 SAM3D 前冻结四面 AABB 墙内表面。墙面拟合证据不足的边使用地面/物体占地回退。该边界同时用于贴墙、门窗、地板与墙壁。无观测回退边还必须容纳所有拍摄相机：`camera_clearance`（默认 0.01 个当前场景单位）只把不满足约束的回退边向外移动；有 SAM 墙面证据的边不会被此规则挪动，冲突会明确记录。

已有场景可运行 `python outputs/repair_room_camera_bounds.py outputs/<scene>` 创建暂存修复版本，确认预览后用 `scene_agent_tool.py accept` 接受，或加 `--accept` 在确定性检查通过后直接接受。`repair_fallback_room_bounds` 只重建地板和墙体，保留物体变换、资产、门窗和相机；待移动墙上若有附着结构会拒绝自动修复。验证同时检查实际 GLB 地板/墙内表面、200 帧相机间距、原物体 bounds 和 mask 投影，当前边界与报告记录在 `scene_state.json` 和 `room_bounds_camera_containment.json`，原始估计报告保留作历史证据。

`src/room_height.py` 独立估计天花板高度，不使用最高家具；证据不足时明确回退到 `--default_room_height 2.8`。未尺度校准时，这只是重建单位，不等于实测米。

地板顶面为 `z=0`，墙厚向外。门窗完整网格在墙面上的矩形成为真实洞口，不能用局部可见 mask 直接裁洞。

## 3. 分割、完整尺寸与统一审查

家具经过点云同类/跨类去重和 SAM3D 后完整网格去重。门、窗分别使用一次 `door`、`window` 视频提示，轨迹只在同类、同墙和投影兼容时合并。

可见 mask 主要用于投影和位置证据；完整 SAM3D 网格提供初始宽高深。遮挡与玻璃仍可能使尺寸和形状不可靠，后续报告必须保留不确定性。

`src/instance_review.py` 在 SAM3D 去重后、Seedream/sand3d 前按场景统一审查候选。统一 DSH 失败时，`run_direct_review()` 逐对象调用 DeepSeek JSON，每次只读取该对象 evidence sheet；ID、类别、证据路径、理由和置信度仍由同一校验器检查，覆盖不完整不能标记为 applied。只有完整覆盖、类别匹配、证据路径合法的明确 `reject` 才删除；`uncertain` 和失败审查保守保留。删除同步过滤 mesh、mask、最优帧、关系和结构数据，原始 pickle 不变。

## 4. 初始程序化资产与材质

Seedream 接收 cutout 和原房间 crop，统一要求去遮挡、保守补全和转正。当前默认模型为 `doubao-seedream-5.5`，可通过 `ARK_IMAGE_MODEL` 覆盖。每个对象用同一提示词和输入独立生成三张候选，宽高比不会触发额外审美筛选；同一次 DSH 必须逐张 `read_image` 查看三图及原始 crop/cutout，写出 `front_view_selection.json` 后再建模。程序校验实际读图记录、选择路径和图像哈希，然后把所选图写为兼容下游的 `front_view.png`。

候选清单、输入哈希、模型、提示词、选择记录都进入缓存键和场景证据；旧单图缓存不能绕过新流程。Stage 3.5 与 Agent Modeler 的单次建模超时为 1320 秒，审查和支撑小任务仍为 1200 秒。DSH 编写 sand3d 程序，确定性构建器输出 GLB、OBJ、catalog、summary 和预览。

- 初始 bbox 是硬检查，但外观仍需视觉检查。
- Stage 4 使用顶点色 mesh，避免依赖 UV/PBR。
- 最终导出的 sand3d 部件保留 PBR 材质与透明玻璃。
- 替换失败保留 SAM3D 或结构 fallback。

### 平面画作的参考纹理

`src/scene_agent/texturing.py` 仅对 painting/picture/poster/photograph 等平面图像类对象启用。它裁剪 Seedream 正面图，在 sand3d 画框正面增加有 UV 的纹理面，同时保留画框、背板、厚度和支撑面。

纹理图片、裁剪框、映射方式和哈希进入 revision；该机制不用于普通家具或玻璃窗。

## 5. 位姿、贴墙与支撑

Stage 4 使用 PyTorch3D、MASt3R 和鲁棒 Umeyama 更新，默认只允许世界 Z 轴偏航。Stage 5 先处理重力方向、落地和贴墙，再按支撑图拓扑顺序落面。

支撑面来自 sand3d 命名部件的真实朝上几何，SAM3D fallback 使用网格提取。目标主要调整 Z，可做有限 XY 吸附。支撑物改变后，其所有受影响目标必须重新计算支撑面与接触位置。验证多个相邻支撑面时，先在可接触高度范围内选择 footprint 重叠最高者，再比较高度，避免相邻坐垫的微小高度差造成误报。

门底贴地，窗保留窗台高度；局部正面沿墙内法向。Agent 可分别修正：

- `set_structure_depth`：修正不可靠的完整进深，保持宽高和窗台；
- `set_structure_projection`：控制结构向室内的突出量，同时保证其余进深穿过墙体；
- `set_structure_opening`：有界修正墙面开口的宽高、中心与窗台/顶部门槛，源资产尺寸不变，通过世界变换调整并重建洞口。
- `set_structure_geometry`：Planner 统一提交洞口、进深、室内突出量和匹配的新 sand3d target，Coordinator 重建资产后原子执行上述修改。普通窗高修正限制为 0.60–1.50 倍；遮挡截断的窗户可在明确顶/底高度、引用至少两个不同原始视频帧时放宽到 3 倍，并须通过独立多视角验收。

这些操作都有米制范围、实际世界尺寸复核和洞口一致性检查。门窗物理问题进入 `structure_review`，不能使用普通家具的自由平移；多帧开口估计仍需独立视觉复核。目标尺寸与实际重建资产不一致时拒绝 revision，不能只改状态或拉伸旧网格冒充完成。组合操作中的新资产已经具有目标宽高，`canonical_to_world` 的宽高尺度保持不变；只有沿用旧资产的独立 `set_structure_opening` 才通过世界变换改变宽高，严禁重复缩放。

## 6. 可选 MoGe-3 米制校准

MoGe-3 在隔离环境运行。系统从天花板覆盖、清晰度和视角较好的帧中估计米制几何，再与 VGGT 对应相机射线求一个全局倍率。

若倍率为 `s`：世界几何、点云、深度和相机平移乘 `s`；相机旋转、内参、局部资产和 UV 不变。历史 SAM3D/alignment 缓存仍标记为重建单位。

后处理 Agent 的米制尺寸工具要求已有 `metric_scale/metric_scale_report.json` 且状态为 `applied`。

## 7. 可编辑场景状态与 revision

`src/scene_agent/state.py` 生成 `scene_state.json`：

- 稳定对象 UUID、`category:index`、显式对象根节点和部件列表；
- `canonical_to_world`、世界增量、世界 bounds 和房间契约；
- sand3d program/GLB/catalog/summary、PBR、纹理和哈希；
- 真实帧、mask、front view、支撑关系和结构墙面；
- 当前 revision、父 revision 和历史记录。

`src/scene_agent/revisions.py` 在 `scene_revisions/` 保存每版完整 GLB、状态、patch 和验证结果。所有 patch 必须指定当前 `base_revision`；接受时再次检查父版本，避免旧分支覆盖新分支。

每次重建从 `r000000` 的干净房间模板开始。对象保存永久 `baseline_node_names`，同时排除基线旧部件和当前已替换部件，避免资产改名后新旧几何叠加。`rollback` 可恢复任意保留版本。

`add_object` 用于有证据的漏物恢复，目前支持家具/装饰物。必须提供新的 `category:index`、隔离工作区中的 sand3d 资产及匹配 target、有限位姿、明确的贴墙/落地关系和真实 mask/审查元数据；不能只根据文本想象添加物体。新增对象没有基线节点，资产在 revision 内复制并记录哈希。验收会在父 revision 的同一相机帧渲染空场景，与新 revision 对比，由 Verifier 检查物体是否真实存在、是否重复、位置与附着是否合理，不能因父状态没有该对象而报错。

## 8. Agent 工具与并行边界

主要入口：

```bash
python outputs/run_scene_agents.py outputs/<scene> \
  --workers 3 --max-rounds 3 --max-assets-per-round 6

python outputs/scene_agent_tool.py status outputs/<scene>
python outputs/scene_agent_tool.py show outputs/<scene> 'window:0'
python outputs/scene_agent_tool.py validate outputs/<scene> r000001
python outputs/scene_agent_tool.py rollback outputs/<scene> r000000
```

角色与执行约束：

- 单次运行默认最多 3 轮，每轮最多选择 6 个高严重度对象，默认 3 个并行 worker；资产与位置任务共享该预算，无高优先级问题或没有合格候选会提前停止，失败对象冷却一轮。
- `_merge_assessment()` 不再让视觉 Critic 覆盖物理严重度、动作和 `physics` 数据：阻塞物理问题保留原处理动作，严重度取两者最大值，视觉建议另存为 `visual_recommended_action` 供审计。`_assessment_priority()` 先处理全部阻塞级房间越界/对象穿插，按 `max_depth` 降序，再处理外观任务。每轮 `priority_order` 记录完整顺序，`deferred_by_budget` 记录因预算未处理的对象，避免严重物理问题被低等级视觉意见或外观任务挤掉。专项 `--instances` 会在合并后同时过滤视觉与全场景物理评估，防止未选对象重新进入专项队列。
- Critic/Planner/Verifier 默认超时 1200 秒，Modeler 为 1320 秒；Critic 每组最多 3 个对象、最多 2 次尝试，失败可逐对象走 DeepSeek JSON 视觉回退。
- Modeler 在 `scene_revisions/_workspaces/` 隔离修改 sand3d，提示进行 2–3 次聚焦构建并不超过 60 次工具调用；后者是任务预算而非独立的机器调度保证。超时产物只有在文件、bbox 等检查完整后才进入独立审计。每轮最多 2 次候选构建/验收尝试。
- GPU 证据渲染、revision 合并和接受串行执行。Verifier 不参与建模，必须引用该对象自己的有效图像证据。
- 支撑连通组作为一个验收组；组内目标未通过时，相关支撑修改一起回退。同一支撑面重算且变换差异不超过 1e-5 m 视为无变化，不再把微小数值吸附标记为修改；真实的支撑面或高度变化仍需独立复核。

`update_transform` 是有界工具，而非任意拖拽：每次 revision 的 XY 平移模长不超过 0.5 m，自由 Z 平移不超过 0.15 m，绕世界 Z 轴偏航不超过 ±30°，旋转中心为对象世界包围盒中心；通过 `world_delta` 合成世界增量。显式 `allow_pillow_quarter_turn=true` 时，只有 pillow/cushion 类别可以只做精确 ±90° 偏航，不能夹带平移。地面或物体支撑的目标禁止自由改 Z，需重新计算地面/命名顶部支撑面接触，必要时 XY 吸附上限为 0.30 m。

Coordinator 现在自动执行外观重建及经审查的 `transform_review` / `room_review` / `structure_review`。Placement Planner 必须区分位置、尺寸、规范坐标轴和房间边界；`set_asset_dimensions` 把每轴比例限制在 0.70–1.30，并要求 Modeler 按新 target 重建 sand3d 部件，而非直接拉伸最终网格，同时保持原世界 XY 中心和底面锚点并修复支撑链。由于新 GLB 已按新 target 构建，`canonical_to_world` 的尺度必须保持不变，不能再乘 target 比例，否则会造成双重缩放；`dimension_correction.canonical_transform_policy=unchanged_for_target_sized_rebuilt_asset` 记录该契约。只有原报告中 `floor_fallback` 的墙边可自动向外扩展；SAM 支撑的墙不能只因物体越界而移动。移动带门窗的回退墙必须显式同步平移结构、保持嵌墙突出量并重建洞口。证据不足时 Planner 返回 `none`。`segmentation_review` 仍只记录，不会自动重跑 SAM3。

当抱枕/靠垫的大面被错误建成水平面时，Planner 可选择 `axis_permutation`。`set_asset_axis_permutation` 仅允许 pillow/cushion 类别交换 depth 与 height，宽度及所有尺寸数值的集合不变，不能夹带额外缩放；Modeler 必须让大面处于竖直 X-Z 平面、厚度沿 Y、底面位于 Z=0，再调用原支撑面落座。实际网格碰撞对的双方都会进入诊断，防止只把任务派给碰撞对中的第一个对象；双方修正仍在同一物理报告中复核，避免互相推入新的碰撞。

## 9. 门窗多帧证据选择

`src/scene_agent/evidence.py` 不只使用 SAM3 选出的最佳帧。它将当前完整结构包围盒投影到全部输入帧，记录：

- 模型包围盒是否完整落入图像；
- 相机相对墙内法向的正视程度；
- 投影面积、边界 margin 和可见比例；
- 该帧是否有 SAM 定位观测、mask 面积和原始裁切标记。

选择器组合完整模型框帧、时序上较远的局部正视帧和原 SAM 最优帧。模型框完整不等于真实物体无裁切；没有 SAM 观测也不等于物体不存在。`set_structure_geometry` 把实际引用的原始帧保存为 `structure.evidence_frame_ids`，后续 revision 优先保留这些外部证据，不让新的模型轮廓通过自我投影评分淘汰关键帧。

同一组帧用于 Critic、资产修改、修改前后渲染和 Verifier。投影框、真实帧、联系表和选择原因保留在对应 Agent 工作目录。重建时 `pose_refinement.embedded_depth` 与门底/窗台高度也按实际 GLB 更新，避免保留初始结构的旧数值。

## 10. 验收规则

确定性检查包括：

- GLB 与状态 bounds、必需部件及禁止额外旧节点；
- program/GLB/catalog/纹理哈希；
- bbox、地面接触、支撑高度与 footprint 重叠；
- 门窗墙面范围、窗台/门底、嵌墙深度、突出量、洞口和透明玻璃；
- 原 SAM 最优视角的 object-only mask IoU；
- `physics.py` 对实际世界网格做 AABB 粗筛、面积加权的表面采样与房间边界检查。封闭且定向一致的碰撞代理使用 SDF；开放/退化代理使用最近表面与射线包含估计，并明确记录限制。对象对双向查询，已选支撑面附近的合理接触在两个方向都豁免。报告保存穿透深度、近似穿插表面积、见证点、采样数与查询失败。

候选不得新增或恶化高置信物理问题；基线已有问题保留供 Planner 修复，不能通过扩大容差消除。查询失败不等于通过。该模块是采样工程检查，不是任意破碎网格的精确 SDF 或完整刚体仿真。

普通纯位姿修改出现显著 IoU 回退时直接拒绝。资产重建、尺寸/房间修复或支撑链重定位时，局部/宽松 SAM mask 可能偏向旧形状，因此显著 IoU 下降会标记为 `mask_iou_review_required`，由 Verifier 对照真实 crop、多帧渲染和前后物理报告明确解释，不能忽略，也不机械否决。对有真实证据、明确理由且父版本存在阻塞级物理问题的位移，也进入 `physics_placement_review` 和独立复核，而不是让不完整 mask 阻止穿墙/碰撞修复；没有这些前提的普通位移仍然是硬失败。

Agent 的文字总结、bbox 合格或视频能解码都不是单独的外观验收依据。

## 11. 批处理与正式输出

完整双场景流程由 `outputs/run_stage35_batch.py` 执行。`--agent-optimize` 会在米制校准后、正式渲染前运行 Agent；`--agent-rounds 0` 可只复用当前 revision 渲染而不修改场景。

正式视频可包括：

- `videos/slow_orbit.mp4`
- `videos/capture_trajectory.mp4`
- `videos/comparison_side_by_side.mp4`
- `videos/agent_baseline_orbit.mp4`
- `videos/agent_orbit_comparison.mp4`
- 可选 `videos/scale_orbit_comparison.mp4`

批处理检查编码、尺寸、帧率、帧数和完整解码。`outputs/validate_stage35.py` 保留初始 Stage 3.5/5 报告作为历史证据，同时叠加当前 revision 的有效 bounds、洞口和验证结果。

同轨迹渲染保持原相机位姿。如果估计墙体的误差使相机落入 `wall_*` 的厚度内部，仅受影响帧临时隐藏包含相机的墙组，避免相机从实心墙体内部渲染出全黑画面；墙组按 `wall_N_piece_*` 归属恢复，后续无相交帧不受影响。源帧、时间和隐藏墙片写入 `videos/capture_trajectory_camera_wall_visibility.json`。该处理只影响展示，不修改 GLB、房间几何、相机轨迹或 revision，也不代表墙体定位误差已经解决。


## 12. 组件级场景图

`src/scene_structure_graph.py` 生成 `scene_structure_graph.json`。它以 `floor` 为唯一几何根节点，边方向为子节点指向其主要支撑或附着对象，只允许：

- `supported_by`：物体由地板或某个 sand3d 组件支撑；
- `attached_to`：sand3d 组件归属于所属装配体，或物体附着到墙面、天花板、挂钩等组件。

每个对象至多有一个主关系；组件的 `attachment_kind=assembly` 与独立物体的悬挂/附着通过同一类型表达。`support_component_id` 与 Stage 5 实际选中的 `surface_id`、部件和落面结果一致，不能仅靠物体类别猜测。旧 `support_graph.json` 仍用于物体级拓扑排序，不能替代新图。

无法确定关系的对象记录为 `unresolved` 且不添加出边。只有 AABB 或普通网格回退时保留 `object_fallback` 支撑，并明确警告；这些情况都不伪造成已解析的组件支撑。校验检查唯一出边、组件归属、端点、环、floor 可达性、边类型和 state/revision 一致性。

主流程导出后始终写入该图；`scene_state.json` 和每个 revision 同步保存。Agent 的 Critic、Planner、Modeler 获得相关对象的图关系，资产/支撑面修改、接受和回滚后重建。图中只存拓扑与语义，不存世界坐标，因此 MoGe-3 统一缩放无需改变边。

离线分析和安装：

```bash
python outputs/scene_structure_graph_tool.py outputs/<scene> --check \
  --instance 'throw pillow:0'
python outputs/scene_structure_graph_tool.py outputs/<scene> \
  --output-dir outputs/<scene>/scene_graph_analysis --check
python outputs/scene_structure_graph_tool.py outputs/<scene> --write --check
```

`outputs/validate_stage35.py` 同时校验该图；旧输出缺少图时可从当前 state 重建，但会标记 `rebuilt_legacy`。
