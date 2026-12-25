# -*- coding: utf-8 -*-

################################################################################
## Form generated from reading UI file 'form.ui'
##
## Created by: Qt User Interface Compiler version 6.10.0
##
## WARNING! All changes made in this file will be lost when recompiling UI file!
################################################################################

from PySide6.QtCore import (QCoreApplication, QDate, QDateTime, QLocale,
    QMetaObject, QObject, QPoint, QRect,
    QSize, QTime, QUrl, Qt)
from PySide6.QtGui import (QBrush, QColor, QConicalGradient, QCursor,
    QFont, QFontDatabase, QGradient, QIcon,
    QImage, QKeySequence, QLinearGradient, QPainter,
    QPalette, QPixmap, QRadialGradient, QTransform)
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QFrame,
    QGraphicsView, QHBoxLayout, QHeaderView, QLabel,
    QLineEdit, QPushButton, QScrollArea, QSizePolicy,
    QSpacerItem, QStackedWidget, QTabWidget, QTableView,
    QVBoxLayout, QWidget)

from panels import (MatrixPanel, ReviewProgress)

class Ui_MyApp(object):
    def setupUi(self, MyApp):
        if not MyApp.objectName():
            MyApp.setObjectName(u"MyApp")
        MyApp.resize(1920, 1000)
        MyApp.setAutoFillBackground(False)
        self.windowLayout = QVBoxLayout(MyApp)
        self.windowLayout.setObjectName(u"windowLayout")
        self.windowLayout.setContentsMargins(0, 0, 0, 0)
        self.scrollArea = QScrollArea(MyApp)
        self.scrollArea.setObjectName(u"scrollArea")
        self.scrollArea.setFrameShape(QFrame.Shape.NoFrame)
        self.scrollArea.setWidgetResizable(True)
        self.content = QWidget()
        self.content.setObjectName(u"content")
        self.mainLayout = QHBoxLayout(self.content)
        self.mainLayout.setSpacing(14)
        self.mainLayout.setObjectName(u"mainLayout")
        self.mainLayout.setContentsMargins(12, 12, 12, 12)
        self.workspace = QWidget(self.content)
        self.workspace.setObjectName(u"workspace")
        self.workspaceLayout = QVBoxLayout(self.workspace)
        self.workspaceLayout.setSpacing(8)
        self.workspaceLayout.setObjectName(u"workspaceLayout")
        self.workspaceLayout.setContentsMargins(0, 0, 0, 0)
        self.metadata = QWidget(self.workspace)
        self.metadata.setObjectName(u"metadata")
        self.metadataLayout = QHBoxLayout(self.metadata)
        self.metadataLayout.setSpacing(12)
        self.metadataLayout.setObjectName(u"metadataLayout")
        self.metadataLayout.setContentsMargins(0, 0, 0, 0)
        self.animalEditGroup = QVBoxLayout()
        self.animalEditGroup.setSpacing(0)
        self.animalEditGroup.setObjectName(u"animalEditGroup")
        self.animalEditGroup.setContentsMargins(0, 0, 0, 0)
        self.label_9 = QLabel(self.metadata)
        self.label_9.setObjectName(u"label_9")
        self.label_9.setAlignment(Qt.AlignmentFlag.AlignLeft|Qt.AlignmentFlag.AlignVCenter)
        self.label_9.setMinimumSize(QSize(94, 15))
        self.label_9.setMaximumSize(QSize(94, 15))

        self.animalEditGroup.addWidget(self.label_9)

        self.animalEdit = QLineEdit(self.metadata)
        self.animalEdit.setObjectName(u"animalEdit")
        self.animalEdit.setReadOnly(True)
        self.animalEdit.setAlignment(Qt.AlignmentFlag.AlignLeft|Qt.AlignmentFlag.AlignVCenter)
        self.animalEdit.setMinimumSize(QSize(94, 22))
        self.animalEdit.setMaximumSize(QSize(94, 22))

        self.animalEditGroup.addWidget(self.animalEdit)


        self.metadataLayout.addLayout(self.animalEditGroup)

        self.unitNumEditGroup = QVBoxLayout()
        self.unitNumEditGroup.setSpacing(0)
        self.unitNumEditGroup.setObjectName(u"unitNumEditGroup")
        self.unitNumEditGroup.setContentsMargins(0, 0, 0, 0)
        self.label_8 = QLabel(self.metadata)
        self.label_8.setObjectName(u"label_8")
        self.label_8.setAlignment(Qt.AlignmentFlag.AlignLeft|Qt.AlignmentFlag.AlignVCenter)
        self.label_8.setMinimumSize(QSize(76, 15))
        self.label_8.setMaximumSize(QSize(76, 15))

        self.unitNumEditGroup.addWidget(self.label_8)

        self.unitNumEdit = QLineEdit(self.metadata)
        self.unitNumEdit.setObjectName(u"unitNumEdit")
        self.unitNumEdit.setReadOnly(True)
        self.unitNumEdit.setAlignment(Qt.AlignmentFlag.AlignLeft|Qt.AlignmentFlag.AlignVCenter)
        self.unitNumEdit.setMinimumSize(QSize(76, 22))
        self.unitNumEdit.setMaximumSize(QSize(76, 22))

        self.unitNumEditGroup.addWidget(self.unitNumEdit)


        self.metadataLayout.addLayout(self.unitNumEditGroup)

        self.sessionNumEditGroup = QVBoxLayout()
        self.sessionNumEditGroup.setSpacing(0)
        self.sessionNumEditGroup.setObjectName(u"sessionNumEditGroup")
        self.sessionNumEditGroup.setContentsMargins(0, 0, 0, 0)
        self.label_10 = QLabel(self.metadata)
        self.label_10.setObjectName(u"label_10")
        self.label_10.setAlignment(Qt.AlignmentFlag.AlignLeft|Qt.AlignmentFlag.AlignVCenter)
        self.label_10.setMinimumSize(QSize(76, 15))
        self.label_10.setMaximumSize(QSize(76, 15))

        self.sessionNumEditGroup.addWidget(self.label_10)

        self.sessionNumEdit = QLineEdit(self.metadata)
        self.sessionNumEdit.setObjectName(u"sessionNumEdit")
        self.sessionNumEdit.setReadOnly(True)
        self.sessionNumEdit.setAlignment(Qt.AlignmentFlag.AlignLeft|Qt.AlignmentFlag.AlignVCenter)
        self.sessionNumEdit.setMinimumSize(QSize(76, 22))
        self.sessionNumEdit.setMaximumSize(QSize(76, 22))

        self.sessionNumEditGroup.addWidget(self.sessionNumEdit)


        self.metadataLayout.addLayout(self.sessionNumEditGroup)

        self.clusterNumEditGroup = QVBoxLayout()
        self.clusterNumEditGroup.setSpacing(0)
        self.clusterNumEditGroup.setObjectName(u"clusterNumEditGroup")
        self.clusterNumEditGroup.setContentsMargins(0, 0, 0, 0)
        self.label_14 = QLabel(self.metadata)
        self.label_14.setObjectName(u"label_14")
        self.label_14.setAlignment(Qt.AlignmentFlag.AlignLeft|Qt.AlignmentFlag.AlignVCenter)
        self.label_14.setMinimumSize(QSize(76, 15))
        self.label_14.setMaximumSize(QSize(76, 15))

        self.clusterNumEditGroup.addWidget(self.label_14)

        self.clusterNumEdit = QLineEdit(self.metadata)
        self.clusterNumEdit.setObjectName(u"clusterNumEdit")
        self.clusterNumEdit.setReadOnly(True)
        self.clusterNumEdit.setAlignment(Qt.AlignmentFlag.AlignLeft|Qt.AlignmentFlag.AlignVCenter)
        self.clusterNumEdit.setMinimumSize(QSize(76, 22))
        self.clusterNumEdit.setMaximumSize(QSize(76, 22))

        self.clusterNumEditGroup.addWidget(self.clusterNumEdit)


        self.metadataLayout.addLayout(self.clusterNumEditGroup)

        self.metaSpace = QLabel(self.metadata)
        self.metaSpace.setObjectName(u"metaSpace")

        self.metadataLayout.addWidget(self.metaSpace)

        self.displayMode = QWidget(self.metadata)
        self.displayMode.setObjectName(u"displayMode")
        self.colors = QHBoxLayout(self.displayMode)
        self.colors.setSpacing(0)
        self.colors.setObjectName(u"colors")
        self.colors.setContentsMargins(0, 0, 0, 0)
        self.allUnitsButton = QPushButton(self.displayMode)
        self.allUnitsButton.setObjectName(u"allUnitsButton")
        self.allUnitsButton.setCheckable(True)
        self.allUnitsButton.setAutoExclusive(True)
        self.allUnitsButton.setChecked(True)

        self.colors.addWidget(self.allUnitsButton)

        self.selectUnitsButton = QPushButton(self.displayMode)
        self.selectUnitsButton.setObjectName(u"selectUnitsButton")
        self.selectUnitsButton.setCheckable(True)
        self.selectUnitsButton.setAutoExclusive(True)

        self.colors.addWidget(self.selectUnitsButton)


        self.metadataLayout.addWidget(self.displayMode)

        self.undoButton = QPushButton(self.metadata)
        self.undoButton.setObjectName(u"undoButton")

        self.metadataLayout.addWidget(self.undoButton)

        self.saveButton = QPushButton(self.metadata)
        self.saveButton.setObjectName(u"saveButton")

        self.metadataLayout.addWidget(self.saveButton)

        self.metadataLayout.setStretch(4, 1)

        self.workspaceLayout.addWidget(self.metadata)

        self.tabWidget = QTabWidget(self.workspace)
        self.tabWidget.setObjectName(u"tabWidget")
        self.tabWidget.setEnabled(True)
        self.tab_1 = QWidget()
        self.tab_1.setObjectName(u"tab_1")
        self.tab_1.setEnabled(True)
        self.loadLayout = QHBoxLayout(self.tab_1)
        self.loadLayout.setSpacing(6)
        self.loadLayout.setObjectName(u"loadLayout")
        self.loadLayout.setContentsMargins(12, 12, 12, 12)
        self.selectFolderButton = QPushButton(self.tab_1)
        self.selectFolderButton.setObjectName(u"selectFolderButton")

        self.loadLayout.addWidget(self.selectFolderButton)

        self.folderEdit = QLineEdit(self.tab_1)
        self.folderEdit.setObjectName(u"folderEdit")

        self.loadLayout.addWidget(self.folderEdit)

        self.LoadDataButton = QPushButton(self.tab_1)
        self.LoadDataButton.setObjectName(u"LoadDataButton")
        self.LoadDataButton.setEnabled(False)

        self.loadLayout.addWidget(self.LoadDataButton)

        self.loadLayout.setStretch(1, 1)
        self.tabWidget.addTab(self.tab_1, "")
        self.tab_2 = QWidget()
        self.tab_2.setObjectName(u"tab_2")
        self.tab_2.setEnabled(False)
        self.splitLayout = QHBoxLayout(self.tab_2)
        self.splitLayout.setSpacing(8)
        self.splitLayout.setObjectName(u"splitLayout")
        self.splitLayout.setContentsMargins(8, 8, 8, 8)
        self.label_4 = QLabel(self.tab_2)
        self.label_4.setObjectName(u"label_4")
        self.label_4.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.splitLayout.addWidget(self.label_4)

        self.clusterEdit = QLineEdit(self.tab_2)
        self.clusterEdit.setObjectName(u"clusterEdit")
        self.clusterEdit.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.clusterEdit.setMinimumSize(QSize(60, 30))
        self.clusterEdit.setMaximumSize(QSize(60, 30))

        self.splitLayout.addWidget(self.clusterEdit)

        self.removeButton = QPushButton(self.tab_2)
        self.removeButton.setObjectName(u"removeButton")

        self.splitLayout.addWidget(self.removeButton)

        self.restoreButton = QPushButton(self.tab_2)
        self.restoreButton.setObjectName(u"restoreButton")

        self.splitLayout.addWidget(self.restoreButton)

        self.label_removed = QLabel(self.tab_2)
        self.label_removed.setObjectName(u"label_removed")

        self.splitLayout.addWidget(self.label_removed)

        self.splitSpace = QSpacerItem(0, 0, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

        self.splitLayout.addItem(self.splitSpace)

        self.label_7 = QLabel(self.tab_2)
        self.label_7.setObjectName(u"label_7")
        self.label_7.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.splitLayout.addWidget(self.label_7)

        self.unitsToSplitEdit = QLineEdit(self.tab_2)
        self.unitsToSplitEdit.setObjectName(u"unitsToSplitEdit")
        self.unitsToSplitEdit.setReadOnly(False)
        self.unitsToSplitEdit.setClearButtonEnabled(True)

        self.splitLayout.addWidget(self.unitsToSplitEdit)

        self.splitButton = QPushButton(self.tab_2)
        self.splitButton.setObjectName(u"splitButton")

        self.splitLayout.addWidget(self.splitButton)

        self.checkBox = QCheckBox(self.tab_2)
        self.checkBox.setObjectName(u"checkBox")
        self.checkBox.setChecked(True)

        self.splitLayout.addWidget(self.checkBox)

        self.splitLayout.setStretch(5, 1)
        self.splitLayout.setStretch(7, 3)
        self.tabWidget.addTab(self.tab_2, "")
        self.tab_3 = QWidget()
        self.tab_3.setObjectName(u"tab_3")
        self.tab_3.setEnabled(False)
        self.mergeLayout = QHBoxLayout(self.tab_3)
        self.mergeLayout.setSpacing(8)
        self.mergeLayout.setObjectName(u"mergeLayout")
        self.mergeLayout.setContentsMargins(8, 8, 8, 8)
        self.label_11 = QLabel(self.tab_3)
        self.label_11.setObjectName(u"label_11")
        self.label_11.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.mergeLayout.addWidget(self.label_11)

        self.clusterMergeEdit_1 = QLineEdit(self.tab_3)
        self.clusterMergeEdit_1.setObjectName(u"clusterMergeEdit_1")
        self.clusterMergeEdit_1.setReadOnly(False)
        self.clusterMergeEdit_1.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.clusterMergeEdit_1.setMinimumSize(QSize(60, 30))
        self.clusterMergeEdit_1.setMaximumSize(QSize(60, 30))

        self.mergeLayout.addWidget(self.clusterMergeEdit_1)

        self.cluster1_size_label = QLabel(self.tab_3)
        self.cluster1_size_label.setObjectName(u"cluster1_size_label")
        self.cluster1_size_label.setAlignment(Qt.AlignmentFlag.AlignLeading|Qt.AlignmentFlag.AlignLeft|Qt.AlignmentFlag.AlignVCenter)

        self.mergeLayout.addWidget(self.cluster1_size_label)

        self.removeClusterMergeButton = QPushButton(self.tab_3)
        self.removeClusterMergeButton.setObjectName(u"removeClusterMergeButton")
        self.removeClusterMergeButton.setEnabled(True)

        self.mergeLayout.addWidget(self.removeClusterMergeButton)

        self.mergeSpace = QSpacerItem(0, 0, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

        self.mergeLayout.addItem(self.mergeSpace)

        self.label_12 = QLabel(self.tab_3)
        self.label_12.setObjectName(u"label_12")
        self.label_12.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.mergeLayout.addWidget(self.label_12)

        self.clusterMergeEdit_2 = QLineEdit(self.tab_3)
        self.clusterMergeEdit_2.setObjectName(u"clusterMergeEdit_2")
        self.clusterMergeEdit_2.setReadOnly(False)
        self.clusterMergeEdit_2.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.clusterMergeEdit_2.setMinimumSize(QSize(60, 30))
        self.clusterMergeEdit_2.setMaximumSize(QSize(60, 30))

        self.mergeLayout.addWidget(self.clusterMergeEdit_2)

        self.cluster2_size_label = QLabel(self.tab_3)
        self.cluster2_size_label.setObjectName(u"cluster2_size_label")
        self.cluster2_size_label.setAlignment(Qt.AlignmentFlag.AlignLeading|Qt.AlignmentFlag.AlignLeft|Qt.AlignmentFlag.AlignVCenter)

        self.mergeLayout.addWidget(self.cluster2_size_label)

        self.mergeButton = QPushButton(self.tab_3)
        self.mergeButton.setObjectName(u"mergeButton")

        self.mergeLayout.addWidget(self.mergeButton)

        self.checkBox_2 = QCheckBox(self.tab_3)
        self.checkBox_2.setObjectName(u"checkBox_2")
        self.checkBox_2.setChecked(True)

        self.mergeLayout.addWidget(self.checkBox_2)

        self.mergeLayout.setStretch(4, 1)
        self.tabWidget.addTab(self.tab_3, "")

        self.workspaceLayout.addWidget(self.tabWidget)

        self.reviewBar = QWidget(self.workspace)
        self.reviewBar.setObjectName(u"reviewBar")
        self.reviewBarLayout = QHBoxLayout(self.reviewBar)
        self.reviewBarLayout.setSpacing(6)
        self.reviewBarLayout.setObjectName(u"reviewBarLayout")
        self.reviewBarLayout.setContentsMargins(0, 0, 0, 0)
        self.previousButton = QPushButton(self.reviewBar)
        self.previousButton.setObjectName(u"previousButton")

        self.reviewBarLayout.addWidget(self.previousButton)

        self.nextButton = QPushButton(self.reviewBar)
        self.nextButton.setObjectName(u"nextButton")

        self.reviewBarLayout.addWidget(self.nextButton)

        self.reviewMode = QComboBox(self.reviewBar)
        self.reviewMode.addItem("")
        self.reviewMode.addItem("")
        self.reviewMode.addItem("")
        self.reviewMode.setObjectName(u"reviewMode")

        self.reviewBarLayout.addWidget(self.reviewMode)

        self.progressLayout = QVBoxLayout()
        self.progressLayout.setSpacing(3)
        self.progressLayout.setObjectName(u"progressLayout")
        self.progressLayout.setContentsMargins(0, 0, 0, 0)
        self.progressText = QHBoxLayout()
        self.progressText.setSpacing(5)
        self.progressText.setObjectName(u"progressText")
        self.progressText.setContentsMargins(0, 0, 0, 0)
        self.reviewStatus = QLabel(self.reviewBar)
        self.reviewStatus.setObjectName(u"reviewStatus")

        self.progressText.addWidget(self.reviewStatus)

        self.reviewCount = QLabel(self.reviewBar)
        self.reviewCount.setObjectName(u"reviewCount")
        self.reviewCount.setAlignment(Qt.AlignmentFlag.AlignRight|Qt.AlignmentFlag.AlignVCenter)

        self.progressText.addWidget(self.reviewCount)

        self.progressText.setStretch(0, 1)

        self.progressLayout.addLayout(self.progressText)

        self.reviewProgress = ReviewProgress(self.reviewBar)
        self.reviewProgress.setObjectName(u"reviewProgress")
        self.reviewProgress.setTextVisible(False)
        self.reviewProgress.setValue(0)
        self.reviewProgress.setMaximumSize(QSize(16777215, 6))
        self.reviewProgress.setMinimumSize(QSize(70, 6))

        self.progressLayout.addWidget(self.reviewProgress)


        self.reviewBarLayout.addLayout(self.progressLayout)

        self.confirmButton = QPushButton(self.reviewBar)
        self.confirmButton.setObjectName(u"confirmButton")

        self.reviewBarLayout.addWidget(self.confirmButton)

        self.reviewBarLayout.setStretch(3, 1)

        self.workspaceLayout.addWidget(self.reviewBar)

        self.plots = QWidget(self.workspace)
        self.plots.setObjectName(u"plots")
        self.plotsLayout = QHBoxLayout(self.plots)
        self.plotsLayout.setSpacing(14)
        self.plotsLayout.setObjectName(u"plotsLayout")
        self.plotsLayout.setContentsMargins(0, 0, 0, 0)
        self.leftColumn = QVBoxLayout()
        self.leftColumn.setSpacing(10)
        self.leftColumn.setObjectName(u"leftColumn")
        self.leftColumn.setContentsMargins(0, 0, 0, 0)
        self.dantPanel = MatrixPanel(self.plots)
        self.dantPanel.setObjectName(u"dantPanel")
        self.label_20 = QLabel(self.dantPanel)
        self.label_20.setObjectName(u"label_20")
        self.label_20.setGeometry(QRect(0, 0, 256, 20))
        self.label_20.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.similarityMatrixView = QGraphicsView(self.dantPanel)
        self.similarityMatrixView.setObjectName(u"similarityMatrixView")
        self.similarityMatrixView.setMinimumSize(QSize(16, 16))
        self.similarityMatrixView.setGeometry(QRect(0, 40, 256, 256))
        self.label_13 = QLabel(self.dantPanel)
        self.label_13.setObjectName(u"label_13")
        self.label_13.setWordWrap(False)
        self.label_13.setMinimumSize(QSize(66, 18))
        self.label_13.setGeometry(QRect(262, 166, 70, 20))
        self.label_13.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.colorbarView = QGraphicsView(self.dantPanel)
        self.colorbarView.setObjectName(u"colorbarView")
        self.colorbarView.setMaximumSize(QSize(22, 118))
        self.colorbarView.setMinimumSize(QSize(22, 24))
        self.colorbarView.setGeometry(QRect(264, 196, 20, 100))
        self.label_colorbar_max = QLabel(self.dantPanel)
        self.label_colorbar_max.setObjectName(u"label_colorbar_max")
        self.label_colorbar_max.setGeometry(QRect(284, 188, 46, 20))
        self.label_colorbar_max.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.label_colorbar_min = QLabel(self.dantPanel)
        self.label_colorbar_min.setObjectName(u"label_colorbar_min")
        self.label_colorbar_min.setGeometry(QRect(284, 276, 46, 20))
        self.label_colorbar_min.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.selectedUnitsView = QGraphicsView(self.dantPanel)
        self.selectedUnitsView.setObjectName(u"selectedUnitsView")
        self.selectedUnitsView.setMaximumSize(QSize(16777215, 16))
        self.selectedUnitsView.setMinimumSize(QSize(16, 16))
        self.selectedUnitsView.setGeometry(QRect(0, 22, 256, 16))

        self.leftColumn.addWidget(self.dantPanel)

        self.lowerLeft = QStackedWidget(self.plots)
        self.lowerLeft.setObjectName(u"lowerLeft")
        self.splitTools = QWidget()
        self.splitTools.setObjectName(u"splitTools")
        self.splitToolsLayout = QHBoxLayout(self.splitTools)
        self.splitToolsLayout.setSpacing(8)
        self.splitToolsLayout.setObjectName(u"splitToolsLayout")
        self.splitToolsLayout.setContentsMargins(0, 0, 0, 0)
        self.pethPanel = MatrixPanel(self.splitTools)
        self.pethPanel.setObjectName(u"pethPanel")
        self.pethMatrixTitle = QLabel(self.pethPanel)
        self.pethMatrixTitle.setObjectName(u"pethMatrixTitle")
        self.pethMatrixTitle.setGeometry(QRect(0, 0, 256, 20))
        self.pethMatrixTitle.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.pethMatrixView = QGraphicsView(self.pethPanel)
        self.pethMatrixView.setObjectName(u"pethMatrixView")
        self.pethMatrixView.setGeometry(QRect(0, 40, 256, 256))
        self.pethScaleTitle = QLabel(self.pethPanel)
        self.pethScaleTitle.setObjectName(u"pethScaleTitle")
        self.pethScaleTitle.setMinimumSize(QSize(66, 18))
        self.pethScaleTitle.setGeometry(QRect(262, 166, 70, 20))
        self.pethScaleTitle.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.pethColorbarView = QGraphicsView(self.pethPanel)
        self.pethColorbarView.setObjectName(u"pethColorbarView")
        self.pethColorbarView.setMaximumSize(QSize(22, 118))
        self.pethColorbarView.setMinimumSize(QSize(22, 24))
        self.pethColorbarView.setGeometry(QRect(264, 196, 20, 100))
        self.pethMax = QLabel(self.pethPanel)
        self.pethMax.setObjectName(u"pethMax")
        self.pethMax.setGeometry(QRect(284, 188, 46, 20))
        self.pethMax.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.pethMin = QLabel(self.pethPanel)
        self.pethMin.setObjectName(u"pethMin")
        self.pethMin.setGeometry(QRect(284, 276, 46, 20))
        self.pethMin.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.splitToolsLayout.addWidget(self.pethPanel)

        self.lowerLeft.addWidget(self.splitTools)
        self.mergeTools = QWidget()
        self.mergeTools.setObjectName(u"mergeTools")
        self.mergeToolsLayout = QVBoxLayout(self.mergeTools)
        self.mergeToolsLayout.setSpacing(6)
        self.mergeToolsLayout.setObjectName(u"mergeToolsLayout")
        self.mergeToolsLayout.setContentsMargins(0, 0, 0, 0)
        self.orderLayout = QHBoxLayout()
        self.orderLayout.setSpacing(8)
        self.orderLayout.setObjectName(u"orderLayout")
        self.orderLayout.setContentsMargins(0, 0, 0, 0)
        self.checkBox_PETH_sort = QCheckBox(self.mergeTools)
        self.checkBox_PETH_sort.setObjectName(u"checkBox_PETH_sort")
        self.checkBox_PETH_sort.setChecked(False)
        self.checkBox_PETH_sort.setEnabled(True)

        self.orderLayout.addWidget(self.checkBox_PETH_sort)


        self.mergeToolsLayout.addLayout(self.orderLayout)

        self.tableView = QTableView(self.mergeTools)
        self.tableView.setObjectName(u"tableView")

        self.mergeToolsLayout.addWidget(self.tableView)

        self.mergeToolsLayout.setStretch(1, 1)
        self.lowerLeft.addWidget(self.mergeTools)

        self.leftColumn.addWidget(self.lowerLeft)

        self.leftColumn.setStretch(0, 1)
        self.leftColumn.setStretch(1, 1)

        self.plotsLayout.addLayout(self.leftColumn)

        self.middleColumn = QVBoxLayout()
        self.middleColumn.setSpacing(12)
        self.middleColumn.setObjectName(u"middleColumn")
        self.middleColumn.setContentsMargins(0, 0, 0, 0)
        self.depth = QVBoxLayout()
        self.depth.setSpacing(6)
        self.depth.setObjectName(u"depth")
        self.depth.setContentsMargins(0, 0, 0, 0)
        self.label_16 = QLabel(self.plots)
        self.label_16.setObjectName(u"label_16")
        self.label_16.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.depth.addWidget(self.label_16)

        self.depthView = QGraphicsView(self.plots)
        self.depthView.setObjectName(u"depthView")
        self.depthView.setMinimumSize(QSize(16, 16))

        self.depth.addWidget(self.depthView)

        self.depth.setStretch(1, 1)

        self.middleColumn.addLayout(self.depth)

        self.waveforms = QVBoxLayout()
        self.waveforms.setSpacing(6)
        self.waveforms.setObjectName(u"waveforms")
        self.waveforms.setContentsMargins(0, 0, 0, 0)
        self.waveTitle = QHBoxLayout()
        self.waveTitle.setSpacing(8)
        self.waveTitle.setObjectName(u"waveTitle")
        self.waveTitle.setContentsMargins(0, 0, 0, 0)
        self.label_19 = QLabel(self.plots)
        self.label_19.setObjectName(u"label_19")
        self.label_19.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.waveTitle.addWidget(self.label_19)


        self.waveforms.addLayout(self.waveTitle)

        self.waveformView = QGraphicsView(self.plots)
        self.waveformView.setObjectName(u"waveformView")
        self.waveformView.setMinimumSize(QSize(16, 16))

        self.waveforms.addWidget(self.waveformView)

        self.waveforms.setStretch(1, 1)

        self.middleColumn.addLayout(self.waveforms)

        self.middleColumn.setStretch(0, 39)
        self.middleColumn.setStretch(1, 61)

        self.plotsLayout.addLayout(self.middleColumn)

        self.eventColumn = QVBoxLayout()
        self.eventColumn.setSpacing(12)
        self.eventColumn.setObjectName(u"eventColumn")
        self.eventColumn.setContentsMargins(0, 0, 0, 0)
        self.acg = QVBoxLayout()
        self.acg.setSpacing(6)
        self.acg.setObjectName(u"acg")
        self.acg.setContentsMargins(0, 0, 0, 0)
        self.label_15 = QLabel(self.plots)
        self.label_15.setObjectName(u"label_15")
        self.label_15.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.acg.addWidget(self.label_15)

        self.acgView = QGraphicsView(self.plots)
        self.acgView.setObjectName(u"acgView")
        self.acgView.setMinimumSize(QSize(16, 16))

        self.acg.addWidget(self.acgView)

        self.acg.setStretch(1, 1)

        self.eventColumn.addLayout(self.acg)

        self.eventPlots = QVBoxLayout()
        self.eventPlots.setSpacing(3)
        self.eventPlots.setObjectName(u"eventPlots")
        self.eventPlots.setContentsMargins(0, 0, 0, 0)
        self.label = QLabel(self.plots)
        self.label.setObjectName(u"label")
        self.label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.eventPlots.addWidget(self.label)

        self.PETHView_1 = QGraphicsView(self.plots)
        self.PETHView_1.setObjectName(u"PETHView_1")
        self.PETHView_1.setMinimumSize(QSize(16, 16))

        self.eventPlots.addWidget(self.PETHView_1)

        self.label_2 = QLabel(self.plots)
        self.label_2.setObjectName(u"label_2")
        self.label_2.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.eventPlots.addWidget(self.label_2)

        self.PETHView_2 = QGraphicsView(self.plots)
        self.PETHView_2.setObjectName(u"PETHView_2")
        self.PETHView_2.setMinimumSize(QSize(16, 16))

        self.eventPlots.addWidget(self.PETHView_2)

        self.label_3 = QLabel(self.plots)
        self.label_3.setObjectName(u"label_3")
        self.label_3.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.eventPlots.addWidget(self.label_3)

        self.PETHView_3 = QGraphicsView(self.plots)
        self.PETHView_3.setObjectName(u"PETHView_3")
        self.PETHView_3.setMinimumSize(QSize(16, 16))

        self.eventPlots.addWidget(self.PETHView_3)

        self.eventPlots.setStretch(1, 1)
        self.eventPlots.setStretch(3, 1)
        self.eventPlots.setStretch(5, 1)

        self.eventColumn.addLayout(self.eventPlots)

        self.eventColumn.setStretch(0, 39)
        self.eventColumn.setStretch(1, 61)

        self.plotsLayout.addLayout(self.eventColumn)

        self.plotsLayout.setStretch(0, 35)
        self.plotsLayout.setStretch(1, 34)
        self.plotsLayout.setStretch(2, 31)

        self.workspaceLayout.addWidget(self.plots)


        self.mainLayout.addWidget(self.workspace)

        self.detailPanel = QWidget(self.content)
        self.detailPanel.setObjectName(u"detailPanel")
        self.detailPanelLayout = QVBoxLayout(self.detailPanel)
        self.detailPanelLayout.setSpacing(6)
        self.detailPanelLayout.setObjectName(u"detailPanelLayout")
        self.detailPanelLayout.setContentsMargins(0, 0, 0, 0)
        self.unitOne = QHBoxLayout()
        self.unitOne.setSpacing(5)
        self.unitOne.setObjectName(u"unitOne")
        self.unitOne.setContentsMargins(0, 0, 0, 0)
        self.unitOneStart = QSpacerItem(0, 0, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

        self.unitOne.addItem(self.unitOneStart)

        self.label_17 = QLabel(self.detailPanel)
        self.label_17.setObjectName(u"label_17")
        self.label_17.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.unitOne.addWidget(self.label_17)

        self.label_5 = QLabel(self.detailPanel)
        self.label_5.setObjectName(u"label_5")
        self.label_5.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.unitOne.addWidget(self.label_5)

        self.unit1Edit = QLineEdit(self.detailPanel)
        self.unit1Edit.setObjectName(u"unit1Edit")
        self.unit1Edit.setReadOnly(True)
        self.unit1Edit.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.unit1Edit.setMinimumSize(QSize(55, 30))
        self.unit1Edit.setMaximumSize(QSize(55, 30))

        self.unitOne.addWidget(self.unit1Edit)

        self.Unit1_label = QLabel(self.detailPanel)
        self.Unit1_label.setObjectName(u"Unit1_label")
        self.Unit1_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.unitOne.addWidget(self.Unit1_label)

        self.unitOneEnd = QSpacerItem(0, 0, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

        self.unitOne.addItem(self.unitOneEnd)

        self.unitOne.setStretch(0, 1)
        self.unitOne.setStretch(5, 1)

        self.detailPanelLayout.addLayout(self.unitOne)

        self.PETH_Fig1 = QGraphicsView(self.detailPanel)
        self.PETH_Fig1.setObjectName(u"PETH_Fig1")
        self.PETH_Fig1.setMinimumSize(QSize(16, 16))

        self.detailPanelLayout.addWidget(self.PETH_Fig1)

        self.unitTwo = QHBoxLayout()
        self.unitTwo.setSpacing(5)
        self.unitTwo.setObjectName(u"unitTwo")
        self.unitTwo.setContentsMargins(0, 0, 0, 0)
        self.unitTwoStart = QSpacerItem(0, 0, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

        self.unitTwo.addItem(self.unitTwoStart)

        self.label_18 = QLabel(self.detailPanel)
        self.label_18.setObjectName(u"label_18")
        self.label_18.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.unitTwo.addWidget(self.label_18)

        self.label_6 = QLabel(self.detailPanel)
        self.label_6.setObjectName(u"label_6")
        self.label_6.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.unitTwo.addWidget(self.label_6)

        self.unit2Edit = QLineEdit(self.detailPanel)
        self.unit2Edit.setObjectName(u"unit2Edit")
        self.unit2Edit.setReadOnly(True)
        self.unit2Edit.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.unit2Edit.setMinimumSize(QSize(55, 30))
        self.unit2Edit.setMaximumSize(QSize(55, 30))

        self.unitTwo.addWidget(self.unit2Edit)

        self.Unit2_label = QLabel(self.detailPanel)
        self.Unit2_label.setObjectName(u"Unit2_label")
        self.Unit2_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.unitTwo.addWidget(self.Unit2_label)

        self.unitTwoEnd = QSpacerItem(0, 0, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

        self.unitTwo.addItem(self.unitTwoEnd)

        self.unitTwo.setStretch(0, 1)
        self.unitTwo.setStretch(5, 1)

        self.detailPanelLayout.addLayout(self.unitTwo)

        self.PETH_Fig2 = QGraphicsView(self.detailPanel)
        self.PETH_Fig2.setObjectName(u"PETH_Fig2")
        self.PETH_Fig2.setMinimumSize(QSize(16, 16))

        self.detailPanelLayout.addWidget(self.PETH_Fig2)

        self.detailPanelLayout.setStretch(1, 1)
        self.detailPanelLayout.setStretch(3, 1)

        self.mainLayout.addWidget(self.detailPanel)

        self.mainLayout.setStretch(0, 60)
        self.mainLayout.setStretch(1, 40)
        self.scrollArea.setWidget(self.content)

        self.windowLayout.addWidget(self.scrollArea)


        self.retranslateUi(MyApp)

        self.tabWidget.setCurrentIndex(0)
        self.reviewMode.setCurrentIndex(1)


        QMetaObject.connectSlotsByName(MyApp)
    # setupUi

    def retranslateUi(self, MyApp):
        MyApp.setWindowTitle(QCoreApplication.translate("MyApp", u"DANT curation", None))
        MyApp.setStyleSheet(QCoreApplication.translate("MyApp", u"\n"
"QWidget#MyApp, QWidget#content {background:#f3f6f9;}\n"
"QWidget {color:#21354a; font:9pt \"Segoe UI\";}\n"
"QTabWidget::pane {background:white; border:1px solid #ced9e1; border-radius:5px;}\n"
"QTabBar::tab {padding:6px 18px; color:#486075; border-bottom:2px solid transparent;}\n"
"QTabBar::tab:selected {font-weight:600; color:#0e6076; border-bottom-color:#136e82;}\n"
"QTabBar::tab:disabled {color:#8494a1;}\n"
"QWidget#metadata QLabel, QLabel#label_5, QLabel#label_6 {color:#526879; font-size:8pt;}\n"
"QLabel#label_17, QLabel#label_18, QLabel#label_15, QLabel#label_16, QLabel#label_19,\n"
"QLabel#label_20, QLabel#pethMatrixTitle, QLabel#label, QLabel#label_2, QLabel#label_3,\n"
"QLabel#label_4, QLabel#label_11, QLabel#label_12, QLabel#reviewCount {font-weight:600;}\n"
"QLineEdit, QComboBox, QPushButton {background:white; border:1px solid #b9c9d5; border-radius:5px; min-height:22px; padding:3px 9px;}\n"
"QComboBox {padding-right:14px;}\n"
"QLineEdit[readOnly=\"true\"] {background:transparent; border:none; "
                        "font-weight:600; padding:0;}\n"
"QWidget#metadata QLineEdit {color:#132e45; font-size:12pt; font-weight:700; min-height:19px;}\n"
"QPushButton {font-weight:600;}\n"
"QWidget#reviewBar QPushButton {padding:3px 6px;}\n"
"QPushButton#saveButton, QPushButton#undoButton, QPushButton#splitButton, QPushButton#mergeButton,\n"
"QPushButton#removeButton, QPushButton#restoreButton {min-width:52px;}\n"
"QPushButton#allUnitsButton {border-top-right-radius:0; border-bottom-right-radius:0;}\n"
"QPushButton#selectUnitsButton {border-top-left-radius:0; border-bottom-left-radius:0;}\n"
"QPushButton#splitButton, QPushButton#mergeButton, QPushButton#saveButton {color:#095f74; border-color:#77a8b6;}\n"
"QPushButton#removeButton, QPushButton#removeClusterMergeButton {background:#fff6f4; color:#9b382e; border-color:#dda99f;}\n"
"QPushButton#restoreButton {color:#0d6074; background:#eaf5f7; border-color:#86b1bb;}\n"
"QPushButton:hover:enabled, QComboBox:hover, QLineEdit:focus {border-color:#176b81; background:#eff8fa;}\n"
"QPushButto"
                        "n#removeButton:hover:enabled, QPushButton#removeClusterMergeButton:hover:enabled {background:#fee5df; border-color:#be6558;}\n"
"QPushButton:pressed, QPushButton:checked {color:#0d586b; background:#d7edf2; border-color:#619baa;}\n"
"QPushButton#LoadDataButton:enabled, QPushButton#confirmButton:enabled {color:white; background:#11657c; border-color:#11657c;}\n"
"QPushButton#LoadDataButton:hover:enabled, QPushButton#confirmButton:hover:enabled {background:#0e5065;}\n"
"QPushButton:disabled, QPushButton#removeButton:disabled, QPushButton#restoreButton:disabled,\n"
"QPushButton#removeClusterMergeButton:disabled, QPushButton#mergeButton:disabled, QPushButton#splitButton:disabled {background:#edf1f4; border-color:#d3dce4; color:#7c8997;}\n"
"QLabel#label_removed {color:#9b382e; font-weight:600;}\n"
"QLabel#reviewStatus {color:#375369;}\n"
"QTableView, QGraphicsView {background:white; border:1px solid #dce2ea;}\n"
"QTableView {selection-color:#103d53; selection-background-color:#cce7f3; gridline-color:#edf1f5;}\n"
"Q"
                        "HeaderView::section {border:none; background:#e3eaf0; font-weight:600; padding:4px 1px;}\n"
"", None))
        self.label_9.setText(QCoreApplication.translate("MyApp", u"Animal", None))
        self.label_8.setText(QCoreApplication.translate("MyApp", u"Units", None))
        self.label_10.setText(QCoreApplication.translate("MyApp", u"Sessions", None))
        self.label_14.setText(QCoreApplication.translate("MyApp", u"Clusters", None))
        self.allUnitsButton.setText(QCoreApplication.translate("MyApp", u"Combined", None))
        self.selectUnitsButton.setText(QCoreApplication.translate("MyApp", u"Separated", None))
        self.undoButton.setText(QCoreApplication.translate("MyApp", u"Undo", None))
        self.saveButton.setText(QCoreApplication.translate("MyApp", u"Save", None))
#if QT_CONFIG(tooltip)
        self.tab_1.setToolTip(QCoreApplication.translate("MyApp", u"<html><head/><body><p><br/></p></body></html>", None))
#endif // QT_CONFIG(tooltip)
#if QT_CONFIG(accessibility)
        self.tab_1.setAccessibleName("")
#endif // QT_CONFIG(accessibility)
        self.selectFolderButton.setText(QCoreApplication.translate("MyApp", u"Select folder", None))
        self.folderEdit.setText("")
        self.folderEdit.setPlaceholderText(QCoreApplication.translate("MyApp", u"Choose the folder containing DANT_Curation and PETH_Figs", None))
        self.LoadDataButton.setText(QCoreApplication.translate("MyApp", u"Load data", None))
        self.tabWidget.setTabText(self.tabWidget.indexOf(self.tab_1), QCoreApplication.translate("MyApp", u"Load data", None))
        self.label_4.setText(QCoreApplication.translate("MyApp", u"Cluster", None))
        self.removeButton.setText(QCoreApplication.translate("MyApp", u"Remove", None))
        self.restoreButton.setText(QCoreApplication.translate("MyApp", u"Restore", None))
        self.label_removed.setText("")
        self.label_7.setText(QCoreApplication.translate("MyApp", u"Units to split", None))
        self.unitsToSplitEdit.setText("")
        self.splitButton.setText(QCoreApplication.translate("MyApp", u"Split", None))
        self.checkBox.setText(QCoreApplication.translate("MyApp", u"Skip single units", None))
        self.tabWidget.setTabText(self.tabWidget.indexOf(self.tab_2), QCoreApplication.translate("MyApp", u"Splitting", None))
        self.label_11.setText(QCoreApplication.translate("MyApp", u"Cluster 1", None))
        self.cluster1_size_label.setText(QCoreApplication.translate("MyApp", u"(00)", None))
        self.removeClusterMergeButton.setText(QCoreApplication.translate("MyApp", u"Remove cluster 1", None))
        self.label_12.setText(QCoreApplication.translate("MyApp", u"Cluster 2", None))
        self.cluster2_size_label.setText(QCoreApplication.translate("MyApp", u"(00)", None))
        self.mergeButton.setText(QCoreApplication.translate("MyApp", u"Merge", None))
        self.checkBox_2.setText(QCoreApplication.translate("MyApp", u"Skip removed clusters", None))
        self.tabWidget.setTabText(self.tabWidget.indexOf(self.tab_3), QCoreApplication.translate("MyApp", u"Merging", None))
        self.previousButton.setText(QCoreApplication.translate("MyApp", u"Previous", None))
        self.nextButton.setText(QCoreApplication.translate("MyApp", u"Next", None))
        self.reviewMode.setItemText(0, QCoreApplication.translate("MyApp", u"All by ID", None))
        self.reviewMode.setItemText(1, QCoreApplication.translate("MyApp", u"Pending first", None))
        self.reviewMode.setItemText(2, QCoreApplication.translate("MyApp", u"Deferred only", None))

        self.confirmButton.setText(QCoreApplication.translate("MyApp", u"Confirm cluster", None))
        self.label_20.setText(QCoreApplication.translate("MyApp", u"DANT Similarity Matrix", None))
        self.label_13.setText(QCoreApplication.translate("MyApp", u"Similarity", None))
        self.label_colorbar_max.setText(QCoreApplication.translate("MyApp", u"3.5", None))
        self.label_colorbar_min.setText(QCoreApplication.translate("MyApp", u"0.5", None))
        self.pethMatrixTitle.setText(QCoreApplication.translate("MyApp", u"PETH Similarity Matrix", None))
        self.pethScaleTitle.setText(QCoreApplication.translate("MyApp", u"PETH", None))
        self.checkBox_PETH_sort.setText(QCoreApplication.translate("MyApp", u"Sort by PETH", None))
        self.label_16.setText(QCoreApplication.translate("MyApp", u"Unit locations", None))
        self.label_19.setText(QCoreApplication.translate("MyApp", u"Waveforms", None))
        self.label_15.setText(QCoreApplication.translate("MyApp", u"Autocorrelogram", None))
        self.label.setText(QCoreApplication.translate("MyApp", u"Press", None))
        self.label_2.setText(QCoreApplication.translate("MyApp", u"Release", None))
        self.label_3.setText(QCoreApplication.translate("MyApp", u"Reward", None))
        self.label_17.setText(QCoreApplication.translate("MyApp", u"Unit 1", None))
        self.label_5.setText(QCoreApplication.translate("MyApp", u"Row", None))
        self.Unit1_label.setText("")
        self.label_18.setText(QCoreApplication.translate("MyApp", u"Unit 2", None))
        self.label_6.setText(QCoreApplication.translate("MyApp", u"Row", None))
        self.Unit2_label.setText("")
    # retranslateUi

