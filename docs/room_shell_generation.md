# 房间外壳生成与墙面凸凹识别

Vid2Scene 先从视频恢复房间的矩形初始边界，再用多帧墙面证据修正局部墙段和墙角。代码中的 `wall_step` 指俯视图里的正交转折。墙面向室内凸出的部分记为 `protrusion`，会占去一块地板。墙面向室外退让的凹位记为 `recess`，会给地板增加一块区域。这里的“凸、凹”以**房间内侧**为参照，因此一个凸出的墙体也可能在地板轮廓上表现为凹口。对整圈边界取二维凸包会跨过这些内凹拐点，实际导出依赖保留拐点的正交多边形。

## 1. 从视频得到可用于建壳的几何

```mermaid
flowchart TD
    A[视频帧] --> B[VGGT-Omega 相机与逐像素三维点]
    A --> C[SAM3 墙面 地板 天花板掩码]
    B --> D[对齐到 Z 轴朝上的房间坐标]
    C --> D
    D --> E[冻结矩形边界并独立估计层高]
    E --> F[拟合墙段和墙角的局部凸凹]
    F --> G[检查地板和相机并生成有限墙段]
    G --> H[可选门窗轨迹复核与完整结构定位]
    H --> I[地板 墙壁 天花板和门窗洞口]
```

1. **恢复逐像素三维点。** VGGT-Omega 为采样帧估计内参、外参和深度，反投影后得到与图像像素对应的世界坐标。SAM3 图像模型在每帧提取 `single wall`、`floor`、`ceiling` 掩码。掩码选出属于各表面的像素，深度和外参提供拟合所需的三维点。见 [vggt_predict.py](../src/vggt_predict.py)、[object_segmentation.py](../src/object_segmentation.py)。
2. **建立房间坐标。** 地面平面对齐到 `z=0`，+Z 朝上，可信墙面确定水平轴方向。地面掩码拟合失败时，使用相机引导的点云 RANSAC 寻找地面。墙面方向证据不足时，用相机前向决定水平朝向。相机、点云和逐像素世界点应用同一对齐变换。见 [geometry_utils.py](../src/geometry_utils.py)。
3. **冻结矩形初始边界。** 默认 `--room_bounds_mode hybrid` 将各帧墙掩码拟合为竖直平面，按法线方向归入 `x_min/x_max/y_min/y_max`，再按边做加权中位数、离散度和点级精化检查。某侧证据不足时单独回退到地板足迹，足迹结合地板点和通过置信度过滤的家具掩码点。混合估计中的回退边可按需向外扩张以覆盖拍摄相机，默认留 `0.01` 个场景单位的余量。有 SAM 墙面支持的边若与相机冲突，报告记录该冲突。边界在 SAM3D 资产生成前冻结。显式选择 `floor_footprint` 可直接采用足迹矩形。见 [main.py](../main.py)、[room_structure.py](../src/room_structure.py)。
4. **独立估计层高 `H`。** 从天花板掩码拟合近水平平面，检查有效点、平面残差、水平跨度、与房间尺寸的比例，以及是否位于拍摄相机上方。至少两条通过检查且高度一致的观测才能得到 `ceiling_multi_view`，最终采用加权中位数。证据不足或多视角高度不一致时，取 `--default_room_height`（默认 `2.8`）。层高来自天花板证据或这个显式回退值。见 [room_height.py](../src/room_height.py)。

这里使用的是对齐后的重建单位。`--metric_scale` 在导出后可用 MoGe-3 估计统一的米制倍率，联动缩放场景、相机平移、深度和相关空间字段。估计报告中的 `_m` 字段名应结合尺度状态阅读。见 [scene_scale.py](../src/scene_scale.py)。

## 2. 如何找到局部凸出和凹入

### 从单帧墙面到多帧墙带

`fit_layout_from_masks()` 在同一批对齐后的三维点上重新拟合局部墙面，保留各面实际可见的有限跨度。它先用 `7×7` 核腐蚀墙掩码以减少边缘混入，再对掩码内的点做平面和 XY 直线拟合，按垂直度、轴对齐程度、残差、水平跨度和竖直跨度筛选。每条观测记录墙面的法向轴、朝向、位置、沿墙跨度和帧号。朝向以该帧相机所在侧为室内侧。

布局拟合使用 `s = H / 2.5` 调整距离阈值。同轴且同向的观测按法向坐标聚类，邻近阈值为 `0.07s`。有限墙带会进一步拆开沿墙方向相隔超过 `0.12s` 的观测；每组至少覆盖 8 个不同帧，且首尾帧号相差至少 9。墙带位置取中位数，跨度两端用分位数汇总。普通墙带提供较长的主墙证据，有限墙带提供短墙、侧面和墙角的证据。见 [room_layout.py](../src/room_layout.py)。

### 由墙带提出四种候选

对墙中段，算法把两条同向平行墙带作为主墙 `base` 和局部偏移面 `front`，再在局部面的两端寻找跨接二者的垂直短墙，代码称为 `return`。偏移的符号由 `d = (front.position - base.position) × inward` 决定。以左墙 `x_min` 为例，室内方向为 +X，局部墙面 `x` 增大时向室内凸出，`x` 减小时向室外退让。

| 候选 | 需要的几何证据 | 对地板区域的影响 |
| --- | --- | --- |
| 墙中段凸出 `wall / protrusion` | 局部面偏向室内，主墙和局部面之间有垂直短墙证据，至少一端同时观察到主墙延续 | 局部墙线向室内绕入，地板少一块，例如墙柱或烟道占据的区域 |
| 墙中段凹入 `wall / recess` | 局部面偏离室内，短墙把凹位背面接回主墙。若矩形初始边恰好落在凹位背面，两端都要有短墙和主墙延续证据 | 局部墙线向室外绕出，保留凹位，或在初始矩形已覆盖整个凹位时收回两侧 |
| 墙角切角 `corner / protrusion` | 两条朝内偏移的新墙面可接成直角，两条原墙也在交接处向预期方向延续 | 从矩形角上切掉一个小矩形 |
| 墙角外扩 `corner / recess` | 一条相邻原墙跨过原角继续延伸，观测到一条外退的背墙和一条短回墙，另一条原墙在回接位置继续 | 在某一侧邻接原角的位置加上一个小矩形 |

墙中段候选还有宽度、深度、离角距离的限制。局部墙带至少长 `0.40s`，两条平行墙带的间距在 `0.23s` 到 `min(1.5s, 该轴房间跨度的 75%)` 之间，两端各需离矩形角超过 `0.30s`。常规情况下，若只有一端具备足够短墙证据，另一端可按局部面观测跨度外推，并标记为 `inferred_return`。这个标记可用来定位由遮挡补出的边。见 [room_layout.py](../src/room_layout.py)。

### 用地板和拍摄轨迹验收候选

- **保护已有空间。** 对比候选与矩形初始边界。原先在房间内的相机一旦被排出，就拒绝该候选。原先在初始边界内或近边界的地板证据中，若被排到新边界外超过 `0.12s` 的采样格多于 `1.8%`，也会拒绝。相机外侧距离容差为 `0.005s`。
- **确认新增空间。** 凹位使用推断短墙时，新增区域至少要覆盖 3 个此前在矩形外的地板采样格，或有至少 1 帧此前在矩形外的相机落入该区域。这样可以过滤一部分透过门洞看到的远墙。
- **组合多个修正。** 算法以同一个矩形为基准，将各候选改变的区域映射到由边界坐标划分的 XY 网格。选择改变范围互不重叠的组合，提取逆时针外轮廓，去掉共线拐点。组合须形成一条闭合简单轮廓，且每段长度超过 `max(0.04s, 两倍墙厚)`，因此断开的区域、内孔和仅以角点相接的区域都会被筛掉。
- **选择整体边界。** 搜索按轮廓外的相机数从少到多、按观测面与帧覆盖得到的分数从高到低排列，每步保留少量竞争组合。最终布局仍有相机在容差之外，或没有受支持的修正时，使用初始矩形。

最终 `footprint_xy` 为有序顶点。每个顶点到下一个顶点形成一条有限墙段，拥有 `id`、`start`、`end`、`inward`、`source`。闭环左侧即室内。`source` 可区分原有边 `original_extent`、观测墙面 `observed_plane`、观测短墙 `observed_return` 与推断短墙 `inferred_return`。见 [room_layout.py](../src/room_layout.py)、[room_perimeter.py](../src/room_perimeter.py)。

## 3. 门窗怎样接入同一个边界

1. SAM3 视频模型分别用 `door` 和 `window` 获得闭合门窗轨迹。系统用逐帧内外参将掩码轮廓像素变成相机射线，在有限墙段上取离相机最近的有效交点，避免局部短墙后面的远墙被误选。多帧投影在墙局部坐标 `(u, z)` 中融合；同类别、同墙且矩形相容的轨迹才合并。与已知家具或墙饰高度重叠的误检会被筛查。
2. 主流程先用矩形定位，再用 `wall_step` 墙段定位一次。若后者投影失败，或丢失了矩形定位已保留的任一来源轨迹，报告将布局退回矩形。几何布局拟合本身在主流程中早于门窗定位。
3. 门窗候选和家具共享 SAM3D 生成与后续视觉对齐。门窗按结构路径单独去重和放置，使用初始 SAM3D 尺度和完整网格确定尺寸。墙约束把正面指向室内、门底落到 `z=0`，并将窗台高度保留在墙高允许的范围内。只有能放进选定墙段的完成尺寸才会生成洞口，可见掩码矩形用于定位和对齐参考。
4. 门窗资产可走 Seedream 和 sand3d 替换，单实例替换失败有结构资产回退。最终洞口随通过墙约束的结构导出，并沿墙厚贯通。建筑结构的这些位姿规则也提供后续场景图的墙段绑定。

见 [room_structure_generation.py](../src/room_structure_generation.py)、[structure_sam3d.py](../src/structure_sam3d.py)、[structure_replacer.py](../src/replacement/structure_replacer.py)。

## 4. 从二维轮廓生成外壳并导出

| 路径 | 实际输出 |
| --- | --- |
| `wall_step` 拟合成功 | 用 `mapbox_earcut` 对地板轮廓三角剖分，由同一轮廓挤出地板和天花板。地板底在 `-floor_thickness`、顶在 `0`，天花板底在 `H`。每条内边对应一组墙，墙厚沿外法向展开，墙角共用相交的外边界。 |
| 矩形模式或拟合回退 | 主 CLI 用冻结矩形生成地板和四组墙。该导出分支只生成地板和墙体，层高仍显式提供给墙体生成。 |

墙内面和地板周界重合，墙高覆盖 `[0, H]`。有洞口的墙按洞口的水平、竖直边界切出网格，跳过位于洞口内的单元，再沿墙厚生成墙块。从墙段到 GLB 节点是一对多，`wall_count` 统计墙段组，`wall_mesh_count` 统计网格块。墙面 UV 沿全局墙切向和 Z 轴铺设，墙块之间共享纹理尺度。内部布局与相机使用 Z-up，`final_scene.glb` 导出为 Y-up。见 [room_layout.py](../src/room_layout.py)、[floor_generation.py](../src/floor_generation.py)、[wall_generation.py](../src/wall_generation.py)、[main.py](../main.py)。

同一组有限墙段还用于 Stage 5 的贴墙家具定位、场景图的墙段节点以及后续版本重建。短回墙和主墙使用各自的段 ID，物体的归属可追溯到实际的有限几何。见 [物体语义关系与场景优化](object_semantic_relations.md)、[room_wall_segments.py](../src/room_wall_segments.py)、[revisions.py](../src/scene_agent/revisions.py)。

## 5. 如何读一次运行的结果

主 CLI 默认 `--room_layout_mode wall_step`。生成非矩形外壳需要同时设置 `--floor_material`、`--wall_material`，并安装 `mapbox_earcut`。`--room_layout_mode rectangular` 显式走矩形分支。`--disable_room_structures` 可关闭门窗轨迹、资产和洞口，外壳布局仍可拟合。见 [main.py](../main.py)。

| 文件 | 可以确认什么 |
| --- | --- |
| `room_bounds_estimate.json` | 初始矩形、各侧墙面的来源、逐侧回退和相机冲突 |
| `room_height_estimate.json` | 层高来源、接受或拒绝的天花板观测、默认值的启用原因 |
| `room_layout.json` | `wall_step_fitted` 或 `rectangular_fallback`、回退原因、`candidate_checks` 中的选中结果与地板/相机冲突、`wall_steps` 中的墙面证据、最终顶点及墙段。主流程尝试 `wall_step` 时写出此文件 |
| `room_structures.json`、`structure_dedup_report.json` | 门窗轨迹归并、墙段归属、完整网格约束和被拒绝的结构 |
| `floor_material.json`、`wall_material.json` | 导出用的地板足迹、墙段、实际墙块、材质和开洞范围 |
| `final_scene.glb` | 最终可检查的外壳、门窗和物体网格 |

已有场景若保留了 `metric_scale/room_shell_masks.npz`、深度、相机和原有外壳报告，可以用离线脚本重拟合。命令中的两个目录分别指定已有场景和分析输出。

```bash
python outputs/rebuild_room_layout.py outputs/scene_name outputs/layout_analysis
```

脚本用缓存重建掩码内的三维点，将 `frame_id % 5 == 2` 的墙面观测留作平面比较，并用原开洞校验新墙段。结果包括 `layout_comparison.png`、含 `held_out_wall_changes` 的 `room_layout.json`、纯外壳 `room_shell.glb` 及携带已有物体的 `room_shell_with_objects.glb`。见 [rebuild_room_layout.py](../outputs/rebuild_room_layout.py)。

当前模型适合一间有共同层高、水平地板和正交墙面的房间。局部变化以有多视角证据且可闭合的正交墙段表达，曲墙、斜墙、复杂多房间拓扑和只在某个高度出现的凹槽超出了这个表示范围。短墙被家具遮挡或相机从未覆盖凹位时，通常会得到推断边、未选中的候选，或带原因的矩形回退。
