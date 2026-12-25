# 从外部导入复核名单

[返回中文说明](../README_CN.md) · [English overview](../README.md#external-review-requests) · [CSV 模板](external_review_example.csv)

外部分析找出可能分错组的单元后，可以在 **External review** 中逐条核对。即使日常审核已完成，也能打开这份名单。导入名单不会改变分组。

## 准备名单

复制 [CSV 模板](external_review_example.csv)，保留表头，每行填写一个单元或一对单元。每份数据使用一份名单。

```csv
UnitName1,UnitName2,Reason
unit_a,unit_b,比较波形
unit_c,,检查分组
```

- 用 `PETH_Figs/` 中的图片文件名替换示例名称，去掉 `.png`，保留大小写。拆分或合并后簇编号可能变化，请始终填写单元名称。
- `UnitName1` 必填。检查单个单元时留空 `UnitName2`，保留两侧的逗号。
- `Reason` 可填写复核原因。原因中有英文逗号时，用英文双引号括起来。

将名单保存为 UTF-8 编码的 `DANT_Curation/external.csv`。已有同名文件时，先备份旧名单。

## 逐条复核

点击 **Load data** 加载数据，在 **Next** 旁的菜单中选择 **External review**。括号内显示已确认条数和有效条数。程序会打开第一条未确认记录。

| 当前条目 | 打开的页面 | 检查内容 |
| --- | --- | --- |
| 单个单元 | Splitting | 该单元显示为 Unit 1，检查它与同簇其他成员是否匹配 |
| 两个单元在同一簇 | Splitting | 比较指定的两个单元，判断是否需要拆分 |
| 两个单元分属不同簇 | Merging | 比较两簇的全部成员，即使对方不在前 20 个候选中也能查看 |

需要改分组时，先执行 **Split** 或 **Merge**。页面会随分组变化自动切换。比如，拆开一对单元后会转到 **Merging**，这时只需核对它们是否应该分开。

- **→、D、Enter 或 Confirm entry** 确认当前结果，转到下一条未确认记录。确认本身不会拆分或合并。
- **Previous / Next** 只翻页。拿不准时点 **Next**，条目会保留为未确认。**Remove** 会移除整簇。
- **Ctrl+S** 保存实际分组和复核进度。选择其他浏览模式即可回到日常审核。

## 续审与排错

**怎么续审？** 保留名单，重新加载后再选 **External review**。确认记录保存在 `DANT_Curation/review_progress.json` 中，程序不会改写 CSV。外部确认与日常审核分开计数，两者共用同一份分组结果。

**何时需要再审？** 单个单元所在簇的成员有变化时，需要重新审核。成对条目仅在两者从同簇变为分开，或从分开变为同簇时重审。调换两个名称的顺序或修改原因不会重置进度。重复的配对共享确认状态，但每行都计入总数。

**找不到菜单或某一行？** 检查文件位置、文件名、表头和单元名称。程序会跳过名称不存在、两个名称相同或涉及已移除单元的行。至少有一条可用记录时才显示菜单项。运行中替换名单后，请先保存进度，再重新加载数据。

## 通过 Python 导入

以下示例在项目根目录运行。将 `data` 换成包含 `DANT_Curation/` 的数据目录。已有完整分组结果时，请参阅[从外部修改分组](../README_CN.md#从外部修改分组)。

<details>
<summary>用原始行号生成名单</summary>

行号从 0 开始，必须对应同一份导出数据的原始行序。用 `None` 表示单个单元。示例只会新建文件，已有名单时会停止。

```python
import csv
from curation_data import Dataset

data = Dataset("data")
requests = [(0, 1, "比较波形"), (2, None, "检查分组")]

with (data.path / "external.csv").open("x", encoding="utf-8-sig", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(["UnitName1", "UnitName2", "Reason"])
    for first, second, reason in requests:
        other = "" if second is None else data.names[second]
        writer.writerow([data.names[first], other, reason])
```

如果已通过 Python 创建 `MyApp` 窗口并加载数据，可调用 `window.load_external(Path("requests.csv"))` 打开其他位置的名单。`Path` 从 `pathlib` 导入。调用 `window.exit_external()` 可返回日常审核。

</details>

<details>
<summary>将整簇批量加入日常待定队列</summary>

只想在 **Deferred only** 中查看整簇时，可以用此方法。它会撤回目标簇在指定页面的整簇确认，保留已有配对确认。需要保留指定配对和原因时，请使用上面的外部复核名单。

先保存并关闭审核窗口，备份审核文件。准备一份 `single_units.csv`，每行只填 `UnitName1`。示例默认只预览目标簇。核对页面和簇编号后，将 `apply_changes` 设为 `True` 再运行。

```python
from pathlib import Path
from curation_data import Dataset
from review import Review

split = True  # True 表示 Splitting，False 表示 Merging
apply_changes = False

review = Review(Dataset("data"))
entries, skipped = review.import_entries(Path("single_units.csv"))
if skipped or not entries or any(len(entry.units) != 1 for entry in entries):
    raise ValueError(skipped or "每行只填写一个有效的 UnitName1。")

ids = sorted({int(review.groups.labels[entry.units[0]]) for entry in entries})
print("Splitting" if split else "Merging", ids)
if apply_changes:
    for cid in ids:
        review.progress.defer(split, review.groups.members[cid])
    review.save()
```

重新加载数据后，在指定页面选择 **Deferred only**。如需查看单个单元组成的簇，在 **Splitting** 中取消勾选 **Skip single units**。

</details>
