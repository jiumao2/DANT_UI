# DANT UI

[English](README.md)

DANT UI是一款桌面工具，用来核对DANT的神经元追踪结果。你可以对照波形、记录位置和放电规律，判断哪些信号可能来自同一个神经元，并修正分组。

在一次记录中，初步判断来自同一个神经元的一组放电信号称为 **Unit（单元）**。DANT把多次记录中可能属于同一个神经元的单元归为一组，称为 **Cluster（簇）**。

## 快速开始

准备好[Conda](https://docs.conda.io/)和DANT导出的审核数据。下载或克隆本仓库，在包含 `myapp.py` 的文件夹中打开终端，首次运行以下命令。

```sh
conda create -n dant-ui python=3.11
conda activate dant-ui
python -m pip install -r requirements.txt
python myapp.py
```

以后启动时，在同一文件夹中依次运行 `conda activate dant-ui` 和 `python myapp.py` 即可。

点击 **Select folder**，选择同时包含 `DANT_Curation/` 和 `PETH_Figs/` 的上级文件夹，再点击 **Load data**。

## 审核流程

1. **检查是否需要拆分（Splitting）**。如果一个簇里混入了其他神经元的信号，点击任一相似度矩阵的对角线，选中要移出的单元，再点 **Split**。
2. **检查是否需要合并（Merging）**。从候选表中选一行，点击分数可查看获得该分数的两个单元。点击 **Merge** 会合并两个完整的簇。浅灰色表示两簇中有单元来自同一次记录，不能直接合并。
3. **回看不确定的分组**。按 **空格键** 将当前簇标为待定。稍后在 **Next** 旁的菜单中选择 **Deferred only**，集中复核。

用鼠标滚轮缩放图像，按住左键拖动可平移。点击位置散点或放电频率曲线时，左键选择 **Unit 1**，右键选择 **Unit 2**。

点击 **Next** 只翻页。按确认键会记录审核进度，不会自动拆分或合并。

| 操作 | 作用 |
| --- | --- |
| → 或 D | 确认当前簇已审完并前进 |
| ← 或 A | 返回上一个簇，不确认 |
| Enter | 在Splitting中确认当前簇，在Merging中仅标记当前两个簇已比较 |
| Ctrl+Z | 在对应页面撤销最近一次拆分或合并 |
| Ctrl+S | 保存分组和审核进度 |

## 导入外部复核名单

如果只想核对指定的单元或配对，复制 [CSV 模板](doc/external_review_example.csv)，用 UTF-8 编码保存为 `DANT_Curation/external.csv`。保留第一行列名，之后每行填写一条复核请求。

```csv
UnitName1,UnitName2,Reason
unit_a,unit_b,比较波形
unit_c,,检查分组
```

把示例中的单元名称替换为 `PETH_Figs/` 中的图片文件名，去掉 `.png`。只检查一个单元时，留空 `UnitName2`。`Reason` 可填写复核原因。

加载数据后，在 **Next** 旁的菜单中选择 **External review**。名单中有可用条目时才会出现此选项。按 **→、D 或 Enter** 确认当前条目并前往下一条未确认记录。详见[外部复核指南](doc/external_review.md)。

## 保存与续审

关闭前点击 **Save**。下次打开同一文件夹即可继续。审核后的分组保存在 `DANT_Curation/` 下的 `IdxClusters.npy`，进度保存在 `review_progress.json`。原始分组 `IdxClustersRaw.npy` 保持不变。

### 从外部修改分组

先保存并关闭程序，备份审核文件。更新 `IdxClusters.npy` 时保持单元的原始行序，再重新加载文件夹。成员发生变化的簇需要重新审核。

## 许可证

[GNU通用公共许可证第3版](LICENSE)
