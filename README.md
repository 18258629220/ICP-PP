# ICP-PP · 工件点云配准、型面分割与随形路径

输入同一工件的 STEP 设计模型和原始扫描 PLY，即可将 CAD 叠加到机器人基坐标系下的实测点云上，查看偏差、给扫描点标注 CAD 型面，或在有扫描支持的表面导出接触点和刀轴。所有长度均为毫米。

| 你想得到什么 | 从哪里开始 | 先看哪个结果 |
|---|---|---|
| CAD 定位和扫描偏差 | 安装、配置后运行 `01 → 02 → 03` | `registration_3d.html`、`REPORT_zh.md` |
| 去除远离工件的点，保留型面标签 | 完成配准后运行 `11` | `scan_segmented_BASE.ply` 和 `scan_removed_BASE.ply` |
| 随形接触点、分段路径和刀轴姿态 | 完成配准后运行 `09` | `REAL_WORKPIECE.html`、`contact_poses_BASE.csv` |
| 重绘某条已有路径 | 对已有的 `09` 结果运行 `10` | `PATH_DETAILS.html` |

`09` 和 `11` 都读取**原始 PLY 和同一批配准结果**。两种交付都需要时，可分别运行并写入不同目录。

## 1. 安装和准备输入

以下命令适用于 Linux、Python 3.10。克隆后在仓库根目录执行后续命令。

```bash
git clone https://github.com/18258629220/ICP-PP.git
cd ICP-PP
python3.10 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock.txt
.venv/bin/python -m pip check
cp -n config.example.json config.json
cp -n surface_workflow.example.json surface_workflow.local.json
```

仓库只附配置示例。请另行取得这批工件的 STEP、扫描 PLY，以及采集时使用的坐标系说明。已有本机配置会由上面的复制命令保留。手头还没有工件数据时，可以先用仓库自带测试检查环境。

```bash
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 .venv/bin/python -m pytest -q tests
```

在根目录 `config.json` 中修改以下字段，其余字段可从示例值开始。相对路径以**仓库根目录**为起点，也可使用绝对路径。

| 字段 | 填写方式 |
|---|---|
| `step_path` | 指向原始 STEP，如 `data/model.step`。文件须显式声明毫米单位，转换脚本检查 `SI_UNIT(.MILLI.,.METRE.)`。 |
| `scan_path` | 指向原始扫描，如 `data/scan.ply`。使用仅含顶点的二进制 PLY（小端或大端），浮点 `x`、`y`、`z` 均为有限值。可带 `intensity`、`event_id` 等标量属性。 |
| `units` 与 `scan_frame` | 分别为 `"mm"` 和 `"ROBOT_BASE"`。先确认扫描仪导出的 XYZ 已处于机器人基坐标；若仍是相机坐标，需用现场标定先转换，修改字段本身不会转换点坐标。 |
| `output_dir` | 配准文件和偏差报告的目录，示例为 `output`。换工件或重新配准时选新的批次目录；`01`、`02` 会重写同名结果。使用嵌套目录时先建好父目录。 |

若要导出带标签的 PLY，准备扫描副本时请避开输出使用的字段名 `cad_face_id`、`red`、`green`、`blue`；`09` 还会写入 `planned_surface`。真实输入、本机配置和结果保存在本地。以下示例沿用 `output_dir="output"`。

## 2. 首次运行：定位 CAD，检查扫描偏差

```bash
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
.venv/bin/python 01_convert_step.py
.venv/bin/python 02_register_and_analyze.py --stage all
.venv/bin/python 03_validate_and_report.py
```

1. 在 `output/cad_metadata.json` 核对模型尺寸和面数，在 `scan_metadata.json` 核对扫描点数和范围。
2. 用浏览器打开 `output/registration_3d.html`，切换图层，检查孔、边缘和侧面是否重合。再读 `registration_quality.json` 的 `passed`。示例配置要求最终 ICP 的 fitness ≥ 0.5，且抽样点到 CAD 三角面的最近距离中位数 ≤ 2 mm。筛查失败时，查看 `registration_candidates.json` 的候选内点数和距离，并核对单位、工件版本与扫描覆盖范围。
3. 打开 `output/REPORT_zh.md` 读中文结果。`deviation_summary.csv` 分别统计全体分析体素和通过质量筛选的体素；`deviation_full_resolution.npy` 与原始扫描逐行对应。判断点离 CAD 多远时读欧氏最近距离，判断沿面法向的偏移时读有符号法向偏差。解释正负号前核实外法向和材料侧；缺测区域的覆盖情况见 `cad_coverage_3d.html`。

**只需要分割或路径时**，运行 `01` 后，可依次执行下列两行代替 `02 --stage all` 和 `03`，配准成功后直接进入第 3 或第 4 节。已经拿到同批配准目录时，将 `output_dir` 指向该目录，并提供对应的原始 STEP 和 PLY。请保留整个配准目录，包括模型网格、输入元数据、质量记录和变换矩阵。后续入口会核对文件哈希和保存的矩阵。

```bash
.venv/bin/python 02_register_and_analyze.py --stage prepare
.venv/bin/python 02_register_and_analyze.py --stage register
```

需要补做偏差报告时，接着依次运行 `02_register_and_analyze.py --stage analyze`、`--stage plots` 和 `03_validate_and_report.py`。若还需要扰动敏感性和测试日志，可在新批次用 `bash run.sh` 一次完成 `01 → 02 → 04 → 测试 → 03`；脚本将控制台日志写在 `output/`。额外的残差分布和分区留出评估可在偏差分析完成后运行 `.venv/bin/python 05_assess_registration.py`，结果位于配准目录的 `assessment/`。

## 3. 只交付筛选后的点云和型面标签

```bash
.venv/bin/python 11_filter_and_segment.py \
  --config config.json --surface-config surface_workflow.local.json \
  --distance-mm 3 --run-dir output/filtered_01
```

`--distance-mm` 控制点到 CAD 三角面的保留距离。**3 mm 是命令示例**，应结合该批数据的欧氏距离分布以及剔除点的位置选择。它必须大于零，且至少等于型面配置的 `segmentation.max_distance_mm`（示例为 1 mm）。后者只控制保留点能否归属到某个面，因此保留点中可以有未知标签。贴近工件的夹具也可能落在保留距离内。

运行后，在 `output/filtered_01/` 中核对点云和行号。

| 文件 | 操作 |
|---|---|
| `scan_segmented_BASE.ply`、`scan_removed_BASE.ply` | 用点云查看器一起打开，观察保留的型面和剔除的位置。分割云中的 `cad_face_id=-1` 表示归属未知。需要保留点的原始属性而无需着色时，取 `scan_workpiece_BASE.ply`。 |
| `face_labels.npy`、`source_indices.npy` | 分割云第 `j` 行的面号是 `face_labels[j]`，对应原始扫描第 `source_indices[j]` 行，从 0 计数。`removed_source_indices.npy` 给出剔除点的原始行号。 |
| `summary.json`、`verification.json` | 核对原始、保留、剔除和未知点数。确认 `run_state.json` 的 `status` 为 `completed`，且 `verification.json` 的 `passed` 为 `true`。 |

调整阈值后请换一个新的 `--run-dir`。逐点距离、未网格化面附近的保留规则及可选缓存见[工件筛选说明](docs/WORKPIECE_FILTER.md)。

## 4. 交付随形路径和接触位姿

先在 `surface_workflow.local.json` 确认规划范围。首次可将 `coverage.face_ids` 保持为 `null`，由程序自动选面；若已知目标面，填入本次 STEP 的面号数组，面号可查 `face_topology.json`。偏差文件的 `triangle_id` 属于三角网格，选面需使用 STEP 的面号。

| 参数 | 何时调整 |
|---|---|
| `coverage.line_spacing_mm`、`coverage.path_sampling_mm` | 分别控制相邻覆盖线的间距和沿单条线的采样间距，示例为 2 mm 和 0.75 mm。 |
| `mapping.approach_outward_C` | 按 CAD 局部坐标填写朝外参考方向。换工件或加工面后，结合路径视图核对刀轴朝向。 |
| `mapping.search_radius_mm`、`mapping.min_support_points`、`mapping.max_fit_rms_mm` | 分别控制实测邻域范围、最低支持点数和允许的拟合残差。路径断开时先查看拒绝原因及该处扫描覆盖，再决定是否调整。 |

```bash
.venv/bin/python 09_plan_surface_workflow.py \
  --config config.json --surface-config surface_workflow.local.json \
  --run-dir output/surface_01
```

在 `output/surface_01/` 中先读 `run_state.json`。若为 `no_supported_faces`，查 `face_selection.csv` 的选面原因、支持点数和覆盖情况。若为 `completed`，再查 `summary.json` 的 `contact_poses` 和 `contact_segments`，确认本轮实际得到的位姿数和路径段数。

| 使用场景 | 打开或读取 |
|---|---|
| 现场核对 | `REAL_WORKPIECE.html` 叠加扫描、CAD 和路径。有有效位姿时，打开 `path_details/PATH_DETAILS.html` 放大单条路径、对照设计与实测曲面。`FINAL_RESULT_zh.md` 汇总本轮结果。 |
| 取点云或模型 | `scan_segmented_BASE.ply` 在**原始全点云**上附标签，点序与 XYZ 保持不变。`CAD_in_BASE.ply` 是已经定位的设计网格，两者可直接叠加。 |
| 读取接触点与刀轴 | `contact_poses_BASE.csv` 提供 XYZ、三轴和 XYZW 四元数。`contact_transforms_BASE.npz` 中的 `T_BASE_contact` 与 CSV 逐行对应，4×4 矩阵前三列给出局部轴方向，末列给出接触点。 |
| 查某段为什么缺失 | 在 `surface_field_BASE.csv` 按 `path_id` 和 `sample_index` 找到采样点，查看 `valid`、`status` 和拟合诊断。`cad_reference_BASE.csv` 可追溯到设计面号和 UV。 |

只需要数值结果时，可在 `09` 命令中加 `--skip-visuals`。这也会跳过分色 PLY 和图文总览的导出。

读取位姿时，按 `path_id` 和 `segment_id` 分段，在段内按 `sample_index` 排序，保留孔洞或缺测造成的断开。+X 沿路径切向，+Z 朝向表面，原点在表面接触点。原始扫描已在基坐标系；只有 CAD 局部几何需要乘 `T_CAD_to_BASE` 进入该坐标系。逆向矩阵 `T_BASE_to_CAD` 与兼容文件 `T_scan_to_CAD` 相同。

这些位姿用于几何检查，均标记为 `execution_allowed=False`。上机需要另行完成工具/TCP 标定、可达性和碰撞检查、进退刀及速度规划。若要验收 ≤0.2 mm 的实物精度，还需要独立基准和重复测量。

## 5. 从已有结果重绘路径

```bash
.venv/bin/python 10_visualize_surface_paths.py \
  --run-dir output/surface_01 --output-dir output/path_views_01
```

用浏览器打开新目录的 `PATH_DETAILS.html`。默认自动选取至多三条代表路径，也可从 `contact_poses_BASE.csv` 取实际的 `path_id`，每条追加一次 `--path-id`（最多三条）。`--axis-length-mm` 调整箭头显示长度。重绘会读取原运行目录，以及其 `summary.json` 中 `segmentation_directory` 指向的分割支持文件；迁移到新机器时请一并保留，并确认该路径可访问。

`09`、`11` 的运行目录和 `10` 的绘图输出目录均须新建或为空。复用配准时若提示输入已变更，请核对原始文件和 `output_dir` 是否来自同一批次；换了 STEP 或扫描后应重新配准。更多字段见[型面工作流说明](docs/SURFACE_WORKFLOW.md)。需要用本地模板制作成果汇报时，见[结果演示文稿说明](docs/RESULT_PRESENTATIONS.md)。

原创代码和通用说明使用 [MIT 许可证](LICENSE)。
