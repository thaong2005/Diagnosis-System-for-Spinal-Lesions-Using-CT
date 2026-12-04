"""Manual body-region review, experimental LoG and area measurements."""
from datetime import datetime
import copy
import json
import time
from pathlib import Path
from uuid import uuid4

import numpy as np
import SimpleITK as sitk
from PySide6.QtCore import Qt, QRegularExpression, QTimer
from PySide6.QtGui import QFont, QRegularExpressionValidator
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDoubleSpinBox, QFileDialog,
    QFormLayout, QFrame, QHeaderView, QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPushButton, QScrollArea,
    QSizePolicy, QSpinBox, QSplitter, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from matplotlib.widgets import PolygonSelector

from spinal_ct.localization import (
    LEVELS,
    AOSPINE_TARGET_LEVELS,
    AOSPINE_CLASSIFIABLE_LEVELS,
    ANATOMICAL_REFERENCE_LEVELS,
    get_region_biomech_config,
)
from spinal_ct.body_region import propose_plane, sample_plane, polygon_mask, plane_parameters
from spinal_ct.blob_detection import detect_blobs
from spinal_ct.morphometry import BodySession, load_session, save_session, LANDMARK_NAMES
from spinal_ct.morphometry_render import (
    draw_body,
    draw_clean_reference,
    draw_normalized,
    draw_convergence,
    get_aospine_severity_color_and_label,
)
from spinal_ct.area_monte_carlo import validate_sampling
from apps.ui_fonts import ui_font
from apps.tasks import Task

LANDMARK_LABELS = ('Trước – trên', 'Trước – dưới', 'Giữa – trên', 'Giữa – dưới', 'Sau – trên', 'Sau – dưới')
WARNINGS = dict(small_region='Vùng đo quá nhỏ', touches_plane_boundary='Vùng đo chạm biên mặt phẳng',
                multiple_components='Có nhiều vùng rời: cần kiểm tra',
                ellipse_orientation_unstable='Hai trục gần bằng nhau: hướng ellipse chưa ổn định',
                touches_ct_field_boundary='Vùng đo chạm giới hạn CT',
                height_landmarks_missing='Chưa đặt 6 mốc chiều cao', age_group_unspecified='Chưa xác định nhóm tuổi',
                abnormal_ap_height_ratio='Tỷ lệ chiều cao trước/sau ngoài khoảng 0.80–1.30: cần kiểm tra',
                low_middle_posterior_ratio='Tỷ lệ chiều cao giữa/sau thấp (< 0.80): cần kiểm tra lún mâm đốt')


class BodyReviewDialog(QDialog):
    def __init__(self, source, labels, fingerprint, level, source_kind, output_root, parent=None):
        super().__init__(parent)
        self.setFont(QFont(ui_font(), 10))
        self.source, self.labels, self.fingerprint = source, labels, fingerprint
        self.level, self.source_kind, self.output_root = level, source_kind, Path(output_root) if output_root else None
        self.session = None
        self.selector = None
        self.history = []
        self.worker = None
        self.pending_plane = False
        self.saved_state = None
        self.last_saved_path = None
        self.last_saved_reviewed = False
        self.timings = []
        self._closing = False
        self._busy_started = None
        self._busy_message = ''
        self.mode = 'view'
        self.brushing = False
        self.blob_extras = dict(scales=8, max_candidates=30, window_hu=[-200., 1500.])
        self.hide_overlays_temp = False

        if hasattr(self.labels, 'GetSize'):
            arr = sitk.GetArrayViewFromImage(self.labels)
        elif isinstance(self.labels, np.ndarray):
            arr = self.labels
        else:
            arr = None

        if arr is not None:
            unique_vals = np.unique(arr)
            present = [LEVELS[v - 1] for v in sorted(unique_vals) if 1 <= v <= len(LEVELS)]
        else:
            present = []

        if self.level not in present:
            present.append(self.level)
        self.available_levels = sorted(set(present), key=lambda x: LEVELS.index(x) if x in LEVELS else 999)
        self.level_buttons = {}
        self.level_cache = {}
        self._sessions_by_level: dict[str, BodySession] = {}
        self._controls_by_level: dict[str, dict] = {}

        self.setWindowTitle(f'Đo thân đốt · {level} · {source_kind}')
        self.resize(1380, 900)
        self.setMinimumSize(1050, 650)
        outer = QVBoxLayout(self)
        split = QSplitter(Qt.Horizontal)
        outer.addWidget(split)
        panel = QWidget()
        panel.setMinimumWidth(360)
        self.controls_panel = panel
        controls = QVBoxLayout(panel)
        intro = QLabel('Vẽ đường bao thân đốt, gồm phần bên trong; loại cấu trúc phía sau. '
                       'Đường nét đứt xanh chỉ là mask toàn đốt để tham khảo.')
        intro.setWordWrap(True)
        controls.addWidget(intro)
        self.state_label = QLabel('Chưa kiểm tra')
        self.state_label.setWordWrap(True)
        controls.addWidget(self.state_label)
        self.tool_label = QLabel('Công cụ: Xem')
        controls.addWidget(self.tool_label)
        self.plane_note = QLabel('1. Chọn mặt phẳng đi qua thân đốt')
        self.plane_note.setWordWrap(True)
        controls.addWidget(self.plane_note)
        self.plane_toggle = QPushButton('+ Điều chỉnh mặt phẳng')
        self.plane_toggle.setCheckable(True)
        controls.addWidget(self.plane_toggle)
        self.plane_panel = QWidget()
        plane_layout = QVBoxLayout(self.plane_panel)
        plane_layout.setContentsMargins(0, 0, 0, 0)
        form = QFormLayout()
        self.offset = self._double(-80, 80, 0, ' mm')
        self.yaw = self._double(-45, 45, 0, '°')
        self.tilt = self._double(-45, 45, 0, '°')
        form.addRow('Dịch mặt phẳng', self.offset)
        form.addRow('Xoay quanh trục đứng', self.yaw)
        form.addRow('Nghiêng mặt phẳng', self.tilt)
        plane_layout.addLayout(form)
        self.apply_plane = QPushButton('Tạo / áp dụng mặt phẳng')
        self.apply_plane.clicked.connect(self.rebuild_plane)
        plane_layout.addWidget(self.apply_plane)
        self.reset_plane = QPushButton('Giữ mặt phẳng hiện tại')
        self.reset_plane.clicked.connect(self.restore_plane_controls)
        plane_layout.addWidget(self.reset_plane)
        controls.addWidget(self.plane_panel)
        self.plane_panel.hide()
        self.plane_toggle.toggled.connect(self.plane_panel.setVisible)
        controls.addWidget(QLabel('2. Vẽ / chỉnh vùng thân đốt'))
        self.auto_button = QPushButton('Tự động tách vùng và đặt 6 mốc')
        self.auto_button.clicked.connect(self.auto_populate_region)
        controls.addWidget(self.auto_button)
        for widget in (self.offset, self.yaw, self.tilt):
            widget.valueChanged.connect(self.plane_dirty)
        self.add_button = QPushButton('Vẽ / thêm vùng')
        self.add_button.clicked.connect(lambda: self.start_polygon(False))
        controls.addWidget(self.add_button)
        self.remove_button = QPushButton('Xóa một phần vùng')
        self.remove_button.clicked.connect(lambda: self.start_polygon(True))
        controls.addWidget(self.remove_button)
        self.brush_button = QPushButton('Cọ thêm (chuột trái) / xóa (chuột phải)')
        self.brush_button.clicked.connect(self.start_brush)
        controls.addWidget(self.brush_button)
        self.radius = self._double(.5, 10, 2, ' mm')
        controls.addWidget(self.radius)
        self.undo_button = QPushButton('Hoàn tác · Ctrl+Z')
        self.undo_button.clicked.connect(self.undo)
        self.undo_button.setShortcut('Ctrl+Z')
        controls.addWidget(self.undo_button)
        self.clear_button = QPushButton('Xóa vùng và mốc để vẽ lại')
        self.clear_button.clicked.connect(self.clear_region)
        controls.addWidget(self.clear_button)
        self.landmark_toggle = QPushButton('+ Đo chiều cao · 6 mốc tùy chọn')
        self.landmark_toggle.setCheckable(True)
        controls.addWidget(self.landmark_toggle)
        self.landmark_panel = QWidget()
        landmark_layout = QVBoxLayout(self.landmark_panel)
        landmark_layout.setContentsMargins(0, 0, 0, 0)
        self.landmark_button = QPushButton('Đặt lại 6 mốc chiều cao')
        self.landmark_button.clicked.connect(self.start_landmarks)
        landmark_layout.addWidget(self.landmark_button)
        self.clear_landmarks = QPushButton('Bỏ các mốc chiều cao')
        self.clear_landmarks.clicked.connect(self.remove_landmarks)
        landmark_layout.addWidget(self.clear_landmarks)
        self.landmark_choice = QComboBox()
        self.landmark_choice.addItems(LANDMARK_LABELS)
        landmark_layout.addWidget(self.landmark_choice)
        self.edit_landmark = QPushButton('Sửa mốc đã chọn')
        self.edit_landmark.clicked.connect(self.start_edit_landmark)
        landmark_layout.addWidget(self.edit_landmark)
        controls.addWidget(self.landmark_panel)
        self.landmark_panel.hide()
        self.landmark_toggle.toggled.connect(self.landmark_panel.setVisible)

        # 2.5 AO Spine Recommendation Card
        self.aospine_group = QWidget()
        self.aospine_group.setObjectName('aospine_group')
        aospine_layout = QVBoxLayout(self.aospine_group)
        aospine_layout.setContentsMargins(8, 8, 8, 8)
        self.aospine_group.setStyleSheet('''
            #aospine_group {
                background: white;
                border: 1px solid #c5d5df;
                border-radius: 6px;
            }
            #aospine_group QLabel {
                border: none;
                background: transparent;
            }
        ''')

        lbl_ao_title = QLabel('Phân loại tổn thương AO Spine (AI 3 Trụ cột)')
        lbl_ao_title.setStyleSheet('font-weight:bold; color:#136979; font-size:12px;')
        aospine_layout.addWidget(lbl_ao_title)

        self.aospine_triage_banner = QLabel('Triage toàn cột sống: Chưa có cảnh báo')
        self.aospine_triage_banner.setWordWrap(True)
        self.aospine_triage_banner.setStyleSheet('background:#f1f5f9; color:#334155; border:1px solid #cbd5e1; border-radius:4px; padding:6px; font-size:11px;')
        aospine_layout.addWidget(self.aospine_triage_banner)

        self.aospine_badge = QLabel('Normal · 100%')
        self.aospine_badge.setAlignment(Qt.AlignCenter)
        self.aospine_badge.setStyleSheet('background:#27ae60; color:white; font-weight:bold; font-size:13px; border-radius:4px; padding:4px;')
        aospine_layout.addWidget(self.aospine_badge)

        self.aospine_rank = QLabel('Hạng tổn thương: #1 / 1')
        self.aospine_rank.setStyleSheet('color:#555; font-size:11px;')
        aospine_layout.addWidget(self.aospine_rank)

        doc_layout = QHBoxLayout()
        lbl_doc = QLabel('Bác sĩ xác nhận:')
        lbl_doc.setStyleSheet('font-weight:bold; font-size:11px;')
        self.doctor_override_combo = QComboBox()
        self.doctor_override_combo.addItems([
            'Theo gợi ý AI', 'Normal', 'A1', 'A2', 'A3', 'A4', 'B2', 'B3', 'C'
        ])
        self.doctor_override_combo.currentIndexChanged.connect(self.on_doctor_override_changed)
        doc_layout.addWidget(lbl_doc)
        doc_layout.addWidget(self.doctor_override_combo)
        aospine_layout.addLayout(doc_layout)

        self.ao_form = QFormLayout()
        self.ao_form.setContentsMargins(0, 4, 0, 4)
        self.ao_form.setVerticalSpacing(8)
        self.ao_form.setLabelAlignment(Qt.AlignLeft | Qt.AlignTop)
        self.ao_form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)

        self.lbl_delta_pw = QLabel('0.0 mm')
        self.lbl_delta_pw.setWordWrap(True)
        self.lbl_delta_pw.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        self.lbl_delta_pw.setStyleSheet('font-weight:bold; font-size:11px;')

        self.lbl_isp = QLabel('1.00')
        self.lbl_isp.setWordWrap(True)
        self.lbl_isp.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        self.lbl_isp.setStyleSheet('font-weight:bold; font-size:11px;')

        self.lbl_trans = QLabel('0.0 mm')
        self.lbl_trans.setWordWrap(True)
        self.lbl_trans.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        self.lbl_trans.setStyleSheet('font-weight:bold; font-size:11px;')

        self.lbl_collapse = QLabel('1.00')
        self.lbl_collapse.setWordWrap(True)
        self.lbl_collapse.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        self.lbl_collapse.setStyleSheet('font-weight:bold; font-size:11px;')

        self.lbl_proto = QLabel('—')
        self.lbl_proto.setWordWrap(True)
        self.lbl_proto.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        self.lbl_proto.setStyleSheet('font-weight:bold; font-size:11px;')

        self.lbl_dl = QLabel('—')
        self.lbl_dl.setWordWrap(True)
        self.lbl_dl.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        self.lbl_dl.setStyleSheet('font-weight:bold; font-size:11px;')

        self.lbl_guards = QLabel('—')
        self.lbl_guards.setWordWrap(True)
        self.lbl_guards.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        self.lbl_guards.setStyleSheet('font-weight:bold; font-size:11px;')

        lbl_delta_title = QLabel('Độ lồi tường sau (Δ_post):')
        lbl_delta_title.setStyleSheet('color:#233c4b; font-size:11px;')
        lbl_isp_title = QLabel('Tỷ lệ liên gai sau (ISP):')
        lbl_isp_title.setStyleSheet('color:#233c4b; font-size:11px;')
        lbl_trans_title = QLabel('Độ di lệch trượt:')
        lbl_trans_title.setStyleSheet('color:#233c4b; font-size:11px;')
        lbl_collapse_title = QLabel('Mức độ xẹp lún:')
        lbl_collapse_title.setStyleSheet('color:#233c4b; font-size:11px;')
        lbl_proto_title = QLabel('Ngân hàng mẫu (T2):')
        lbl_proto_title.setStyleSheet('color:#233c4b; font-size:11px;')
        lbl_dl_title = QLabel('Khái niệm CNN (T3):')
        lbl_dl_title.setStyleSheet('color:#233c4b; font-size:11px;')
        lbl_guards_title = QLabel('Chốt bảo vệ (Guards):')
        lbl_guards_title.setStyleSheet('color:#233c4b; font-size:11px;')

        self.ao_form.addRow(lbl_delta_title, self.lbl_delta_pw)
        self.ao_form.addRow(lbl_isp_title, self.lbl_isp)
        self.ao_form.addRow(lbl_trans_title, self.lbl_trans)
        self.ao_form.addRow(lbl_collapse_title, self.lbl_collapse)
        self.ao_form.addRow(lbl_proto_title, self.lbl_proto)
        self.ao_form.addRow(lbl_dl_title, self.lbl_dl)
        self.ao_form.addRow(lbl_guards_title, self.lbl_guards)
        aospine_layout.addLayout(self.ao_form)

        self.aospine_warning = QLabel()
        self.aospine_warning.setWordWrap(True)
        self.aospine_warning.setStyleSheet('background:#fff3cd; color:#856404; border:1px solid #ffeeba; border-radius:4px; padding:6px; font-size:11px;')
        self.aospine_warning.hide()
        aospine_layout.addWidget(self.aospine_warning)

        self.aospine_rationale = QLabel('Đốt sống bình thường.')
        self.aospine_rationale.setWordWrap(True)
        self.aospine_rationale.setStyleSheet('color:#333; font-style:italic; font-size:11px; border:none; padding-top:4px;')
        aospine_layout.addWidget(self.aospine_rationale)

        controls.addWidget(self.aospine_group)

        # 3. Confirm, Measure and Save
        controls.addWidget(QLabel('3. Xác nhận, đo và lưu'))
        self.age = QComboBox()
        for title, value in (('Chưa xác định nhóm tuổi', 'unspecified'), ('Người lớn', 'adult'), ('Trẻ em', 'pediatric')):
            self.age.addItem(title, value)
        self.age.currentIndexChanged.connect(self.age_changed)
        controls.addWidget(self.age)
        self.confirm = QCheckBox('Xác nhận vùng đo và các mốc')
        self.confirm.setToolTip('Kiểm tra bằng mắt trước khi xác nhận. Thay đổi vùng/mốc sẽ hủy xác nhận và phép đo cũ.')
        self.confirm.toggled.connect(self.approve)
        controls.addWidget(self.confirm)

        self.measure_button = QPushButton('Đo thân đốt')
        self.measure_button.setObjectName('primary')
        self.measure_button.clicked.connect(self.measure)
        controls.addWidget(self.measure_button)

        self.save_button = QPushButton('Lưu vùng nháp / kết quả')
        self.save_button.clicked.connect(self.save)
        controls.addWidget(self.save_button)
        self.save_as_button = QPushButton('Lưu vào thư mục khác…')
        self.save_as_button.clicked.connect(self.save_as)
        controls.addWidget(self.save_as_button)
        self.open_button = QPushButton('Mở vùng thân đốt đã lưu')
        self.open_button.clicked.connect(self.open_saved)
        controls.addWidget(self.open_button)

        # Collapsible Advanced Tools (MC & LoG)
        self.adv_toggle = QPushButton('⚙️ Công cụ nâng cao (MC & LoG) ▶')
        self.adv_toggle.setCheckable(True)
        controls.addWidget(self.adv_toggle)

        self.adv_panel = QWidget()
        adv_layout = QVBoxLayout(self.adv_panel)
        adv_layout.setContentsMargins(4, 4, 4, 4)

        self.sampling_toggle = QPushButton('+ Cấu hình MC diện tích')
        self.sampling_toggle.setCheckable(True)
        adv_layout.addWidget(self.sampling_toggle)

        self.sampling_panel = QWidget()
        mc_form = QFormLayout(self.sampling_panel)
        self.samples = QSpinBox()
        self.samples.setRange(100, 10_000_000)
        self.samples.setValue(100_000)
        self.samples.setSingleStep(10_000)
        self.seed = QLineEdit('42')
        self.seed.setValidator(QRegularExpressionValidator(QRegularExpression('[0-9]{1,19}'), self.seed))
        mc_form.addRow('MC diện tích · số điểm', self.samples)
        mc_form.addRow('Seed', self.seed)
        adv_layout.addWidget(self.sampling_panel)
        self.sampling_panel.hide()
        self.sampling_toggle.toggled.connect(self.sampling_panel.setVisible)
        self.samples.valueChanged.connect(self.mc_changed)
        self.seed.textChanged.connect(self.mc_changed)

        self.show_points = QCheckBox('Hiện tối đa 1.000 điểm MC')
        self.show_points.toggled.connect(self.redraw)
        adv_layout.addWidget(self.show_points)

        self.experiment_panel = QWidget()
        experiment_controls = QVBoxLayout(self.experiment_panel)
        experiment_controls.setContentsMargins(0, 0, 0, 0)
        experiment_controls.addWidget(QLabel('LoG thử nghiệm · sigma theo mm'))
        log_form = QFormLayout()
        self.log_min = self._double(.2, 40, 2, ' mm')
        self.log_max = self._double(.2, 60, 12, ' mm')
        self.log_threshold = self._double(.001, 1, .03)
        self.log_threshold.setDecimals(3)
        self.log_threshold.setSingleStep(.01)
        log_form.addRow('Sigma nhỏ nhất', self.log_min)
        log_form.addRow('Sigma lớn nhất', self.log_max)
        log_form.addRow('Ngưỡng đáp ứng', self.log_threshold)
        experiment_controls.addLayout(log_form)
        self.log_button = QPushButton('Tìm ứng viên blob trong ROI')
        self.log_button.clicked.connect(self.find_blobs)
        experiment_controls.addWidget(self.log_button)
        self.blob_choices = QComboBox()
        self.blob_choices.currentIndexChanged.connect(self.candidate_changed)
        experiment_controls.addWidget(self.blob_choices)
        self.show_blobs = QCheckBox('Hiện ứng viên LoG')
        self.show_blobs.setChecked(False)
        self.show_blobs.toggled.connect(self.redraw)
        experiment_controls.addWidget(self.show_blobs)
        self.log_status = QLabel('Chưa chạy LoG trên mặt phẳng này.')
        self.log_status.setWordWrap(True)
        experiment_controls.addWidget(self.log_status)
        for widget in (self.log_min, self.log_max, self.log_threshold):
            widget.valueChanged.connect(self.log_parameters_changed)

        self.experiment_toggle = QPushButton('+ Thử nghiệm LoG')
        self.experiment_toggle.setCheckable(True)
        self.experiment_toggle.toggled.connect(self.experiment_panel.setVisible)
        self.experiment_toggle.toggled.connect(lambda checked: self.experiment_toggle.setText(
            '- Thử nghiệm LoG' if checked else '+ Thử nghiệm LoG'))
        adv_layout.addWidget(self.experiment_toggle)
        adv_layout.addWidget(self.experiment_panel)
        self.experiment_panel.setVisible(False)

        self.adv_panel.hide()
        self.adv_toggle.toggled.connect(self.adv_panel.setVisible)
        self.adv_toggle.toggled.connect(lambda checked: self.adv_toggle.setText(
            '⚙️ Công cụ nâng cao (MC & LoG) ▼' if checked else '⚙️ Công cụ nâng cao (MC & LoG) ▶'
        ))
        controls.addWidget(self.adv_panel)
        controls.addStretch()
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(panel)
        scroll.setMinimumWidth(380)
        scroll.setMaximumWidth(650)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        split.addWidget(scroll)
        right = QWidget()
        layout = QVBoxLayout(right)

        # Spine Level Navigator
        self.nav_widget = QWidget()
        nav_layout = QHBoxLayout(self.nav_widget)
        nav_layout.setContentsMargins(0, 0, 0, 2)
        nav_layout.setSpacing(4)
        lbl_nav = QLabel('Đốt sống:')
        lbl_nav.setStyleSheet('font-weight:bold; color:#136979; font-size:12px;')
        nav_layout.addWidget(lbl_nav)

        self.btn_prev_level = QPushButton('◀')
        self.btn_prev_level.setToolTip('Chuyển sang đốt sống trước đó')
        self.btn_prev_level.setFixedSize(26, 26)
        self.btn_prev_level.setStyleSheet('font-size:10px; padding:0px;')
        self.btn_prev_level.setCursor(Qt.PointingHandCursor)
        self.btn_prev_level.clicked.connect(self.prev_level)
        nav_layout.addWidget(self.btn_prev_level)

        self.btn_next_level = QPushButton('▶')
        self.btn_next_level.setToolTip('Chuyển sang đốt sống tiếp theo')
        self.btn_next_level.setFixedSize(26, 26)
        self.btn_next_level.setStyleSheet('font-size:10px; padding:0px;')
        self.btn_next_level.setCursor(Qt.PointingHandCursor)
        self.btn_next_level.clicked.connect(self.next_level)
        nav_layout.addWidget(self.btn_next_level)

        self.nav_scroll = QScrollArea()
        self.nav_scroll.setWidgetResizable(True)
        self.nav_scroll.setFixedHeight(34)
        self.nav_scroll.setFrameShape(QFrame.NoFrame)
        self.nav_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.nav_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.nav_scroll.setStyleSheet('''
            QScrollArea { background: transparent; border: none; }
            QScrollBar:horizontal {
                height: 4px;
                background: transparent;
                margin: 0px;
            }
            QScrollBar::handle:horizontal {
                background: #b0c4de;
                border-radius: 2px;
                min-width: 20px;
            }
            QScrollBar::handle:horizontal:hover {
                background: #136979;
            }
            QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {
                width: 0px;
                background: none;
            }
        ''')

        def scroll_wheel_event(event):
            delta = event.angleDelta().y() or event.angleDelta().x()
            self.nav_scroll.horizontalScrollBar().setValue(
                self.nav_scroll.horizontalScrollBar().value() - delta
            )
            event.accept()

        self.nav_scroll.wheelEvent = scroll_wheel_event

        self.nav_buttons_container = QWidget()
        self.nav_buttons_container.setStyleSheet('background: transparent;')
        nav_buttons_layout = QHBoxLayout(self.nav_buttons_container)
        nav_buttons_layout.setContentsMargins(0, 0, 0, 0)
        nav_buttons_layout.setSpacing(3)

        self.level_buttons = {}
        for lvl in self.available_levels:
            btn = QPushButton(lvl)
            btn.setCursor(Qt.PointingHandCursor)
            btn.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Fixed)
            btn.setMinimumWidth(44)
            btn.clicked.connect(lambda checked=False, l=lvl: self.switch_to_level(l))
            nav_buttons_layout.addWidget(btn)
            self.level_buttons[lvl] = btn
        nav_buttons_layout.addStretch()
        self.nav_scroll.setWidget(self.nav_buttons_container)
        nav_layout.addWidget(self.nav_scroll, 1)
        layout.addWidget(self.nav_widget)

        # Overlay Toolbar
        toolbar_widget = QWidget()
        toolbar_layout = QHBoxLayout(toolbar_widget)
        toolbar_layout.setContentsMargins(0, 0, 0, 4)

        self.toggle_mask = QCheckBox('Viền đốt sống')
        self.toggle_mask.setChecked(True)
        self.toggle_mask.toggled.connect(self.redraw)
        toolbar_layout.addWidget(self.toggle_mask)

        self.toggle_landmarks = QCheckBox('6 Mốc chiều cao')
        self.toggle_landmarks.setChecked(True)
        self.toggle_landmarks.toggled.connect(self.redraw)
        toolbar_layout.addWidget(self.toggle_landmarks)

        self.toggle_aospine = QCheckBox('Ống sống & Mảnh lồi AO')
        self.toggle_aospine.setChecked(True)
        self.toggle_aospine.toggled.connect(self.redraw)
        toolbar_layout.addWidget(self.toggle_aospine)

        self.toggle_clean_quick = QPushButton('👁️ So sánh CT gốc (H / Space)')
        self.toggle_clean_quick.setCheckable(True)
        self.toggle_clean_quick.setToolTip('Nhấn giữ hoặc bấm để ẩn nhanh toàn bộ lớp phủ, xem CT gốc')
        self.toggle_clean_quick.toggled.connect(self.toggle_quick_clean)
        toolbar_layout.addWidget(self.toggle_clean_quick)

        self.toggle_norm_view = QPushButton('📐 Xem chuẩn hóa 256×256')
        self.toggle_norm_view.setCheckable(True)
        self.toggle_norm_view.setToolTip('Chuyển đổi khung giữa giữa CT gốc tham chiếu và vùng thân đốt chuẩn hóa 256×256')
        self.toggle_norm_view.toggled.connect(self.redraw)
        toolbar_layout.addWidget(self.toggle_norm_view)
        toolbar_layout.addStretch()
        layout.addWidget(toolbar_widget)

        self.figure = Figure(facecolor='#1e1e2e', layout='constrained')
        self.canvas = FigureCanvasQTAgg(self.figure)
        layout.addWidget(self.canvas, 3)
        self.table = QTableWidget(0, 2)
        self.table.setHorizontalHeaderLabels(['Phép đo trên vùng gốc', 'Giá trị'])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        layout.addWidget(self.table, 1)
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.status.setMinimumHeight(45)
        layout.addWidget(self.status)
        split.addWidget(right)
        split.setChildrenCollapsible(False)
        split.setCollapsible(0, False)
        split.setCollapsible(1, False)
        split.setStretchFactor(0, 0)
        split.setStretchFactor(1, 1)
        split.setSizes([400, 980])
        split.splitterMoved.connect(lambda *_: self._refresh_metric_label_heights())
        self.canvas.mpl_connect('button_press_event', self.click)
        self.canvas.mpl_connect('motion_notify_event', self.motion)
        self.canvas.mpl_connect('button_release_event', self.release)
        self.rebuild_plane()
        self.saved_state = self.state_token()
        self._sessions_by_level[self.level] = self.session
        self.session.adjacent_sessions = self._sessions_by_level
        self._cache_current_level()
        for lvl in self.available_levels:
            if lvl != self.level:
                self._ensure_session_for_level(lvl)
        self.recompute_all_levels()
        self.update_level_navigator_styles()
        self.sync()
        self.setStyleSheet('''
            QDialog,QWidget {background:#eef3f6;color:#233c4b;}
            QPushButton {background:white;border:1px solid #c5d5df;border-radius:5px;padding:6px;}
            QPushButton:hover {background:#e0f2f2;}
            QPushButton:disabled {color:#93a4ac;background:#e7edef;}
            QPushButton#primary {background:#136979;color:white;font-weight:600;}
            QPushButton#primary:disabled {background:#92adb2;}
            QComboBox,QSpinBox,QDoubleSpinBox,QLineEdit {background:white;padding:4px;}
            QTableWidget {background:white;}
        ''')
        self.busy_timer = QTimer(self)
        self.busy_timer.timeout.connect(self.busy_tick)
        self.busy_timer.start(250)

    @staticmethod
    def _double(low, high, value, suffix=''):
        widget = QDoubleSpinBox()
        widget.setRange(low, high)
        widget.setValue(value)
        widget.setSuffix(suffix)
        return widget

    def error(self, error):
        self.status.setText(str(error))
        QMessageBox.warning(self, 'Cần kiểm tra vùng đo', str(error))

    def stop_editing(self):
        if self.selector:
            self.selector.set_visible(False)
            self.selector.disconnect_events()
            self.selector = None
        self.mode = 'view'
        self.brushing = False
        self.tool_label.setText('Công cụ: Xem')

    def sync(self):
        active = self.session is not None and not self.pending_plane and self.worker is None
        nonempty = active and bool(self.session.mask.any())
        self.confirm.blockSignals(True)
        self.confirm.setChecked(self.session is not None and self.session.reviewed)
        self.confirm.blockSignals(False)
        self.confirm.setEnabled(nonempty)
        for widget in (self.add_button, self.remove_button, self.brush_button, self.log_button):
            widget.setEnabled(active)
        self.auto_button.setEnabled(active and bool(self.session.hint.any()))
        for widget in (self.clear_button, self.landmark_button, self.clear_landmarks, self.save_button):
            widget.setEnabled(nonempty)
        self.undo_button.setEnabled(active and bool(self.history))
        try:
            self.current_sampling()
            valid_sampling = True
        except ValueError:
            valid_sampling = False
        self.measure_button.setEnabled(active and self.session.reviewed and valid_sampling)
        can_save = self.worker is None and self.session is not None and bool(self.session.mask.any()) and valid_sampling
        self.save_button.setEnabled(can_save)
        self.save_as_button.setEnabled(can_save)
        has_blobs = active and self.session.candidates is not None
        self.blob_choices.setEnabled(has_blobs and self.blob_choices.count() > 0)
        self.show_blobs.setEnabled(has_blobs)
        self.edit_landmark.setEnabled(active and len(self.session.landmarks) == 6)
        self.reset_plane.setEnabled(self.pending_plane and self.worker is None)
        self.doctor_override_combo.setEnabled(active)
        state = self.workflow_state()
        self.state_label.setText(state + (' · Chưa lưu thay đổi' if self.is_dirty() else ''))
        color = '#956000' if self.is_dirty() or 'cảnh báo' in state else '#136979'
        self.state_label.setStyleSheet(f'font-weight:600;color:{color};padding:6px')

    def current_sampling(self):
        return validate_sampling(self.samples.value(), int(self.seed.text()))

    def log_config(self):
        return dict(self.blob_extras, min_sigma_mm=self.log_min.value(), max_sigma_mm=self.log_max.value(),
                    threshold=self.log_threshold.value())

    def refresh_blob_choices(self):
        self.blob_choices.blockSignals(True)
        self.blob_choices.clear()
        for i, candidate in enumerate((self.session.candidates or {}).get('candidates', []), 1):
            x, y = candidate['centre_xy_mm']
            self.blob_choices.addItem(f'B{i}: ({x:.1f}, {y:.1f}) mm · sigma {candidate["sigma_mm"]:.1f}')
        self.blob_choices.blockSignals(False)

    def log_parameters_changed(self, *_):
        if self.session:
            self.session.set_candidates(None)
            self.refresh_blob_choices()
            self.log_status.setText('Thông số đã đổi. Bấm Tìm ứng viên để chạy lại LoG.')
            self.redraw()

    def plane_dirty(self, *_):
        self.stop_editing()
        self.pending_plane = True
        self.sync()
        self.status.setText('Chưa áp dụng mặt phẳng mới. Vùng hiện tại được giữ; áp dụng hoặc chọn Giữ mặt phẳng hiện tại.')

    def restore_plane_controls(self):
        for widget, value in zip((self.offset, self.yaw, self.tilt), self.applied_controls):
            widget.blockSignals(True)
            widget.setValue(value)
            widget.blockSignals(False)
        self.pending_plane = False
        self.sync()
        self.status.setText('Đã giữ mặt phẳng và vùng đang chỉnh.')

    def rebuild_plane(self, *_):
        if self.worker is not None:
            return
        if self.session and self.session.mask.any():
            if not self.confirm_replace(self._rebuild_plane, force=True):
                return
        self._rebuild_plane()

    def _rebuild_plane(self):
        try:
            from spinal_ct.localization import (
    LEVELS,
    AOSPINE_TARGET_LEVELS,
    AOSPINE_CLASSIFIABLE_LEVELS,
    ANATOMICAL_REFERENCE_LEVELS,
    get_region_biomech_config,
)
            label_id = LEVELS.index(self.level)+1
            plane = propose_plane(self.source, self.labels, label_id, offset_mm=self.offset.value(),
                                  yaw_deg=self.yaw.value(), tilt_deg=self.tilt.value())
            ct, valid, hint = sample_plane(self.source, plane, self.labels, label_id)
            parasagittal_slices = None
            if hasattr(self.source, 'GetSpacing'):
                try:
                    from spinal_ct.body_region import sample_parasagittal_slices
                    parasagittal_slices = sample_parasagittal_slices(self.source, plane)
                except Exception:
                    parasagittal_slices = None
            session = BodySession(self.fingerprint, self.level, self.source_kind, plane, ct, valid, hint,
                                  age_group=self.age.currentData(), parasagittal_slices=parasagittal_slices,
                                  source_ct=self.source if hasattr(self.source, 'GetSpacing') else None)
            self.stop_editing()
            self.session = session
            self.pending_plane = False
            self.applied_controls = (self.offset.value(), self.yaw.value(), self.tilt.value())
            self.history.clear()
            self.blob_choices.clear()
            minimum_sigma = float(np.ceil(max(plane.spacing_xy_mm)*100)/100)
            for widget in (self.log_min, self.log_max):
                widget.blockSignals(True)
                widget.setMinimum(minimum_sigma)
                widget.blockSignals(False)
            self.log_status.setText('Chưa chạy LoG trên mặt phẳng này.')
            self.plane_note.setText('1. Mặt phẳng sagittal từ ROI · có thể điều chỉnh')
            self.status.setText('Kiểm tra mặt phẳng, rồi vẽ đường bao thân đốt. Nhấp đúp hoặc chọn lại điểm đầu để khép vùng.')
        except (ValueError, RuntimeError) as error:
            self.error(error)
        self.redraw()

    def remember(self):
        self.history.append((self.session.mask.copy(), list(self.session.landmarks)))
        self.history = self.history[-20:]

    def undo(self):
        self.stop_editing()
        if self.session and self.history:
            mask, points = self.history.pop()
            self.session.set_mask(mask)
            self.session.set_landmarks(points)
            self.redraw()
            self.status.setText('Đã hoàn tác. Kiểm tra và xác nhận lại vùng đo.')

    def clear_region(self):
        if self.session:
            self.stop_editing()
            self.remember()
            self.session.set_mask(np.zeros(self.session.mask.shape, bool))
            self._sessions_by_level[self.level] = self.session
            self.recompute_all_levels()
            self.redraw()
            self.update_level_navigator_styles()
            self.status.setText('Đã xóa vùng đo và các mốc. Có thể vẽ lại.')

    def start_polygon(self, subtract=False):
        if not self.session:
            return
        self.stop_editing()
        self.mode = 'polygon'
        self.tool_label.setText('Công cụ: '+('Xóa vùng' if subtract else 'Vẽ / thêm vùng'))
        self.status.setText('Chọn các điểm đường bao; nhấp đúp / chọn lại điểm đầu để khép vùng. Esc để vẽ lại.')
        self.selector = PolygonSelector(self.body_ax, lambda vertices: self.apply_polygon(vertices, subtract),
                                        useblit=True, props=dict(color='#ff7bcc', linewidth=1.5))

    def apply_polygon(self, vertices, subtract=False):
        try:
            region = polygon_mask(vertices, self.session.mask.shape, self.session.plane.spacing_xy_mm)
            updated = self.session.mask & ~region if subtract else self.session.mask | region
            self.remember()
            self.session.set_mask(updated)
            self.stop_editing()
            self.redraw()
            self.status.setText('Đã sửa vùng đo; hãy kiểm tra và xác nhận lại trước khi đo.')
        except ValueError as error:
            self.stop_editing()
            self.error(error)
            self.redraw()

    def start_brush(self):
        if self.session:
            self.stop_editing()
            self.mode = 'brush'
            self.tool_label.setText('Công cụ: Cọ thêm / xóa')
            self.status.setText('Cọ: giữ chuột trái để thêm, chuột phải để xóa. Bán kính theo mm.')

    def start_landmarks(self):
        if self.session:
            self.stop_editing()
            self.remember()
            self.session.set_landmarks([])
            self.mode = 'landmark'
            self.tool_label.setText('Công cụ: Đặt mốc')
            self.redraw()
            self.status.setText('Mốc 1/6: '+LANDMARK_LABELS[0])

    def remove_landmarks(self):
        if self.session:
            self.stop_editing()
            self.remember()
            self.session.set_landmarks([])
            self.redraw()

    def _on_image(self, event):
        if self.worker is not None or self.pending_plane or not self.session or event.inaxes != self.body_ax or event.xdata is None or event.ydata is None:
            return False
        sx, sy = self.session.plane.spacing_xy_mm
        h, w = self.session.mask.shape
        return -sx/2 <= event.xdata <= (w-.5)*sx and -sy/2 <= event.ydata <= (h-.5)*sy

    def click(self, event):
        if not self._on_image(event):
            return
        if self.mode == 'edit_landmark' and event.button == 1:
            self.remember()
            points = list(self.session.landmarks)
            points[self.landmark_choice.currentIndex()] = [event.xdata, event.ydata]
            self.session.set_landmarks(points)
            self.stop_editing()
            self.redraw()
            self.status.setText('Đã sửa mốc. Kiểm tra và xác nhận lại vùng đo.')
        elif self.mode == 'landmark' and event.button == 1:
            try:
                self.session.set_landmarks(self.session.landmarks + [[event.xdata, event.ydata]])
                count = len(self.session.landmarks)
                self.redraw()
                if count < len(LANDMARK_NAMES):
                    self.status.setText(f'Mốc {count+1}/6: '+LANDMARK_LABELS[count])
                else:
                    self.stop_editing()
                    self.status.setText('Đủ 6 mốc. Kiểm tra thứ tự và xác nhận vùng đo.')
            except ValueError as error:
                self.error(error)
        elif self.mode == 'brush' and event.button in (1, 3):
            self.remember()
            self.brushing = event.button
            self.paint(event)

    def paint(self, event):
        if not self._on_image(event):
            return
        sx, sy = self.session.plane.spacing_xy_mm
        rows, cols = np.indices(self.session.mask.shape)
        region = (cols*sx-event.xdata)**2 + (rows*sy-event.ydata)**2 <= self.radius.value()**2
        mask = self.session.mask | (region & self.session.valid) if self.brushing == 1 else self.session.mask & ~region
        self.session.set_mask(mask)
        self.redraw()

    def motion(self, event):
        if self.mode == 'brush' and self.brushing:
            self.paint(event)

    def release(self, event):
        self.brushing = False

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key_H, Qt.Key_Space) and not event.isAutoRepeat():
            focus = self.focusWidget()
            if isinstance(focus, (QLineEdit, QSpinBox, QDoubleSpinBox)):
                super().keyPressEvent(event)
                return
            self.toggle_clean_quick.setChecked(not self.toggle_clean_quick.isChecked())
            return
        super().keyPressEvent(event)

    def toggle_quick_clean(self, checked: bool):
        self.hide_overlays_temp = checked
        self.redraw()

    def on_doctor_override_changed(self, idx: int):
        if not self.session:
            return
        chosen = self.doctor_override_combo.currentText()
        if chosen in ('Theo gợi ý AI', 'Model gợi ý'):
            self.session.doctor_confirmed_class = None
        else:
            self.session.doctor_confirmed_class = chosen
        self._sessions_by_level[self.level] = self.session
        self.recompute_all_levels()
        self.update_aospine_ui()
        self.update_level_navigator_styles()
        self.sync()

    def _cache_current_level(self):
        if self.session and self.level:
            self._sessions_by_level[self.level] = self.session
            self._controls_by_level[self.level] = {
                'offset': self.offset.value(),
                'yaw': self.yaw.value(),
                'tilt': self.tilt.value(),
                'history': copy.deepcopy(self.history),
                'saved_state': self.saved_state,
                'last_saved_path': self.last_saved_path,
                'last_saved_reviewed': self.last_saved_reviewed,
            }
            self.level_cache[self.level] = {
                'session': self.session,
                'history': copy.deepcopy(self.history),
                'applied_controls': getattr(self, 'applied_controls', (self.offset.value(), self.yaw.value(), self.tilt.value())),
                'offset': self.offset.value(),
                'yaw': self.yaw.value(),
                'tilt': self.tilt.value(),
                'saved_state': self.saved_state,
                'last_saved_path': self.last_saved_path,
                'last_saved_reviewed': self.last_saved_reviewed,
            }

    def _find_saved_region_for_level(self, level: str) -> Path | None:
        if not self.output_root or not self.output_root.is_dir():
            return None
        candidates = []
        try:
            for p in self.output_root.iterdir():
                if p.is_dir() and p.name.startswith(f"{level}_") and (p / 'region.json').is_file():
                    candidates.append(p)
        except OSError:
            return None
        if candidates:
            candidates.sort(key=lambda x: x.stat().st_mtime, reverse=True)
            return candidates[0]
        return None

    def _ensure_session_for_level(self, lvl: str) -> BodySession | None:
        if lvl in self._sessions_by_level:
            return self._sessions_by_level[lvl]

        saved_dir = self._find_saved_region_for_level(lvl)
        if saved_dir is not None:
            try:
                sess = load_session(saved_dir, self.source, fingerprint=self.fingerprint)
                label_id = LEVELS.index(lvl) + 1
                _, _, sess.hint = sample_plane(self.source, sess.plane, self.labels, label_id)
                sess.adjacent_sessions = self._sessions_by_level
                self._sessions_by_level[lvl] = sess
                return sess
            except Exception:
                pass

        try:
            if lvl not in LEVELS:
                return None
            label_id = LEVELS.index(lvl) + 1
            plane = propose_plane(self.source, self.labels, label_id, offset_mm=0.0, yaw_deg=0.0, tilt_deg=0.0)
            ct, valid, hint = sample_plane(self.source, plane, self.labels, label_id)
            parasagittal_slices = None
            if hasattr(self.source, 'GetSpacing'):
                try:
                    from spinal_ct.body_region import sample_parasagittal_slices
                    parasagittal_slices = sample_parasagittal_slices(self.source, plane)
                except Exception:
                    parasagittal_slices = None
            sess = BodySession(self.fingerprint, lvl, self.source_kind, plane, ct, valid, hint,
                               age_group=self.age.currentData(), parasagittal_slices=parasagittal_slices,
                               source_ct=self.source if hasattr(self.source, 'GetSpacing') else None)
            try:
                sess.auto_populate(approve=False)
            except Exception:
                pass
            sess.adjacent_sessions = self._sessions_by_level
            self._sessions_by_level[lvl] = sess
            return sess
        except Exception:
            return None

    def recompute_all_levels(self):
        if not self._sessions_by_level:
            return
        for sess in self._sessions_by_level.values():
            sess.adjacent_sessions = self._sessions_by_level

        if self.session:
            self.session.recompute_aospine_classification(self._sessions_by_level)
        else:
            any_sess = next(iter(self._sessions_by_level.values()), None)
            if any_sess:
                any_sess.recompute_aospine_classification(self._sessions_by_level)

    def update_level_navigator_styles(self):
        for lvl, btn in self.level_buttons.items():
            is_current = (lvl == self.level)
            severity_icon = ''
            badge_color = '#4cd964'

            sess = self._sessions_by_level.get(lvl)
            if sess is None and lvl in self.level_cache:
                sess = self.level_cache[lvl].get('session')

            cls_desc = 'Bình thường'
            is_ref_level = (str(lvl).upper() in ANATOMICAL_REFERENCE_LEVELS)
            has_ov = bool(sess and getattr(sess, 'doctor_confirmed_class', None))
            if is_ref_level and not has_ov:
                severity_icon = '⚪ '
                badge_color = '#7f8c8d'
                cls_desc = 'Mốc tham chiếu giải phẫu (C1/C2/S1)'
                btn.setToolTip(f"Đốt sống {lvl} · {cls_desc}")
            elif sess and sess.aospine:
                has_lm = (sess.landmarks is not None and len(sess.landmarks) == 6)
                is_trunc = bool(sess.aospine.get('is_indeterminate') or sess.aospine.get('is_fov_truncated')
                                or sess.aospine.get('predicted_class') == 'Ngoài vùng khảo sát (Chạm biên CT)')
                if (has_lm or has_ov) and not is_trunc:
                    eff_cls = getattr(sess, 'doctor_confirmed_class', None) or sess.aospine.get('predicted_class', 'Normal')
                    cls_desc = f"Phân loại: {eff_cls}"
                    if eff_cls in ('C', 'A4', 'B1', 'B2', 'B3'):
                        severity_icon = '🔴 '
                        badge_color = '#ff4d4d'
                    elif eff_cls in ('A3', 'A2'):
                        severity_icon = '🟠 '
                        badge_color = '#ff9933'
                    elif eff_cls == 'A1':
                        severity_icon = '🟡 '
                        badge_color = '#ffd11a'
                    elif eff_cls in ('Normal', 'A0'):
                        severity_icon = '🟢 '
                        badge_color = '#4cd964'
                    else:
                        severity_icon = '⚪ '
                        badge_color = '#7f8c8d'
                else:
                    severity_icon = '⚪ '
                    badge_color = '#7f8c8d'
                    cls_desc = 'Chạm biên CT' if is_trunc else 'Chưa đo 6 mốc'
                btn.setToolTip(f"Đốt sống {lvl} · {cls_desc}")
            else:
                severity_icon = ''
                badge_color = '#7f8c8d'
                cls_desc = 'Chưa phân tích'
                btn.setToolTip(f"Đốt sống {lvl} · {cls_desc}")

            if is_current:
                btn.setText(f"{severity_icon}{lvl}")
                btn.setStyleSheet(f'background:#2a2b3d; color:{badge_color}; font-weight:bold; '
                                  f'border:2px solid {badge_color}; border-radius:5px; padding:3px 6px; min-width:44px;')
            else:
                btn.setText(f"{severity_icon}{lvl}" if severity_icon else lvl)
                btn.setStyleSheet('background:white; color:#233c4b; font-weight:normal; '
                                  'border:1px solid #c5d5df; border-radius:5px; padding:3px 6px; min-width:44px;')

        if hasattr(self, 'btn_prev_level') and hasattr(self, 'btn_next_level'):
            try:
                curr_idx = self.available_levels.index(self.level)
                self.btn_prev_level.setEnabled(curr_idx > 0)
                self.btn_next_level.setEnabled(curr_idx < len(self.available_levels) - 1)
            except (ValueError, IndexError, AttributeError):
                pass

        if hasattr(self, 'nav_scroll') and self.level in self.level_buttons:
            self.nav_scroll.ensureWidgetVisible(self.level_buttons[self.level], 40, 0)

    def prev_level(self):
        if not self.available_levels or self.worker is not None:
            return
        try:
            curr_idx = self.available_levels.index(self.level)
            if curr_idx > 0:
                self.switch_to_level(self.available_levels[curr_idx - 1])
        except (ValueError, IndexError):
            pass

    def next_level(self):
        if not self.available_levels or self.worker is not None:
            return
        try:
            curr_idx = self.available_levels.index(self.level)
            if curr_idx < len(self.available_levels) - 1:
                self.switch_to_level(self.available_levels[curr_idx + 1])
        except (ValueError, IndexError):
            pass

    def switch_to_level(self, new_level: str):
        if new_level == self.level or self.worker is not None:
            return
        self._do_switch_level(new_level)

    def _do_switch_level(self, new_level: str):
        self._cache_current_level()
        self.stop_editing()
        self.level = new_level
        self.setWindowTitle(f'Đo thân đốt · {self.level} · {self.source_kind}')

        # 1. Check in-memory session first
        if new_level in self._sessions_by_level:
            self.session = self._sessions_by_level[new_level]
        else:
            sess = self._ensure_session_for_level(new_level)
            if sess is not None:
                self.session = sess
            else:
                self._rebuild_plane()
                self._sessions_by_level[new_level] = self.session

        # 2. Restore UI controls
        cached_ctrl = self._controls_by_level.get(new_level)
        if cached_ctrl:
            for widget, key in ((self.offset, 'offset'), (self.yaw, 'yaw'), (self.tilt, 'tilt')):
                widget.blockSignals(True)
                widget.setValue(cached_ctrl[key])
                widget.blockSignals(False)
            self.history = copy.deepcopy(cached_ctrl['history'])
            self.saved_state = cached_ctrl['saved_state']
            self.last_saved_path = cached_ctrl['last_saved_path']
            self.last_saved_reviewed = cached_ctrl['last_saved_reviewed']
        else:
            for widget in (self.offset, self.yaw, self.tilt):
                widget.blockSignals(True)
                widget.setValue(0.0)
                widget.blockSignals(False)
            self.history.clear()
            self.last_saved_path = None
            self.last_saved_reviewed = False
            self.saved_state = self.state_token()

        self.pending_plane = False
        self.applied_controls = (self.offset.value(), self.yaw.value(), self.tilt.value())

        # 3. Restore doctor override combo
        self.doctor_override_combo.blockSignals(True)
        if self.session.doctor_confirmed_class:
            idx = self.doctor_override_combo.findText(self.session.doctor_confirmed_class)
            if idx >= 0:
                self.doctor_override_combo.setCurrentIndex(idx)
        else:
            self.doctor_override_combo.setCurrentIndex(0)
        self.doctor_override_combo.blockSignals(False)

        # 4. Synchronize multi-level classification and redraw
        self.recompute_all_levels()
        self.redraw()
        self.update_level_navigator_styles()
        self.sync()
        self.status.setText(f'Đã chuyển sang {new_level}.')

    def age_changed(self, *_):
        if self.session:
            self.session.age_group = self.age.currentData()
            self.session.invalidate()
            self.redraw()
            self.status.setText('Đã đổi nhóm tuổi. Kiểm tra và xác nhận lại vùng đo.')

    def approve(self, checked):
        if not self.session:
            return
        self.stop_editing()
        try:
            if checked:
                self.session.approve()
                self.status.setText('Đã xác nhận vùng hiện tại. Có thể tính đặc trưng và MC diện tích.')
            else:
                self.session.invalidate()
        except ValueError as error:
            self.error(error)
        self.redraw()

    def mc_changed(self, *_):
        if self.session:
            self.session.result = None
            self.redraw()
            self.status.setText('Đã đổi số điểm / seed. Bấm Đo để tính lại Monte Carlo diện tích.')

    def start_edit_landmark(self):
        if self.worker is None and self.session and len(self.session.landmarks) == 6:
            self.stop_editing()
            self.mode = 'edit_landmark'
            self.tool_label.setText('Công cụ: Sửa mốc')
            self.status.setText('Nhấp vị trí mới cho mốc: '+self.landmark_choice.currentText())

    def busy_tick(self):
        if self.worker is not None:
            self.status.setText(f'{self._busy_message} · {time.perf_counter()-self._busy_started:.1f} giây')

    def run_task(self, function, callback, message):
        if self.worker is not None:
            return
        self.stop_editing()
        self._busy_message = message
        self._busy_started = time.perf_counter()
        self.worker = Task(function, self)
        self._task_callback = callback
        self.controls_panel.setEnabled(False)
        self.sync()
        self.worker.finished.connect(self.task_done)
        self.busy_tick()
        self.worker.start()

    def task_done(self):
        task, callback = self.worker, self._task_callback
        self.worker = None
        self.controls_panel.setEnabled(True)
        self.timings.append(dict(stage=self._busy_message, seconds=round(task.elapsed, 4)))
        if task.error:
            self.error(task.error)
        else:
            try:
                callback(task.value)
                self.status.setText(self.status.text()+f' · {task.elapsed:.2f} giây')
            except Exception as error:
                self.error(error)
        task.deleteLater()
        self.sync()

    def measure(self):
        if self.worker is not None or self.pending_plane or not self.session:
            return
        try:
            config = self.current_sampling()
            snapshot = copy.deepcopy(self.session)
            def compute():
                snapshot.measure(**config)
                return snapshot
            def accepted(session):
                self.session = session
                self._sessions_by_level[self.level] = self.session
                self.recompute_all_levels()
                warnings = [WARNINGS.get(w, w) for w in session.result['warnings']]
                self.status.setText('Đã đo. '+ ('; '.join(warnings) if warnings else 'Có thể lưu kết quả.'))
                self.redraw()
                self.update_level_navigator_styles()
            self.run_task(compute, accepted, 'Đang đo hình dạng và diện tích')
        except (ValueError, RuntimeError) as error:
            self.error(error)

    def auto_populate_region(self):
        if self.worker is not None or self.pending_plane or not self.session:
            return
        snapshot = copy.deepcopy(self.session)
        def compute():
            snapshot.auto_populate(approve=False)
            return snapshot
        def accepted(session):
            self.remember()
            self.session = session
            self._sessions_by_level[self.level] = self.session
            self.session.adjacent_sessions = self._sessions_by_level
            self.recompute_all_levels()
            self.landmark_toggle.setChecked(True)
            self.status.setText('Đã tự động tách vùng và đặt 6 mốc. Kiểm tra/sửa mốc rồi tích Xác nhận trước khi đo.')
            self.redraw()
            self.update_level_navigator_styles()
        self.run_task(compute, accepted, 'Đang tự động tách vùng và đặt mốc')

    def find_blobs(self):
        if self.worker is not None or self.pending_plane or not self.session:
            return
        snapshot, config = self.session, self.log_config()
        def accepted(detection):
            self.session.set_candidates(detection)
            self.refresh_blob_choices()
            self.show_blobs.setChecked(True)
            self.redraw()
            self.log_status.setText(f'Đã chạy LoG: {self.blob_choices.count()} ứng viên.')
            self.status.setText('Chọn tâm tham khảo nếu cần; vòng tròn LoG biểu diễn thang đo.')
        self.run_task(lambda: detect_blobs(snapshot.ct, snapshot.plane.spacing_xy_mm, snapshot.valid, **config),
                      accepted, 'Đang tìm ứng viên LoG')

    def candidate_changed(self, *_):
        self.redraw()

    def save(self, checked=False, *, target_dir=None, after=None):
        if self.worker is not None or not self.session:
            return
        try:
            config = self.current_sampling()
            parent = Path(target_dir) if target_dir else Path(self.output_root)
            parent.mkdir(parents=True, exist_ok=True)
            output = parent/f'{self.level}_{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex[:6]}'
            snapshot = copy.deepcopy(self.session)
            def compute():
                save_session(snapshot, output, **config)
                return snapshot
            def accepted(session):
                self.session = session
                self.last_saved_path = output
                self.last_saved_reviewed = session.reviewed
                self.saved_state = self.state_token()
                self._cache_current_level()
                self.status.setText(f'Đã lưu {"kết quả đo" if session.reviewed else "vùng nháp"}: {output.name}')
                self.redraw()
                if after:
                    after()
            self.run_task(compute, accepted, 'Đang lưu vùng và xuất kết quả')
        except (ValueError, OSError, RuntimeError) as error:
            self.error(error)

    def save_as(self):
        selected = QFileDialog.getExistingDirectory(self, 'Chọn thư mục lưu kết quả', str(self.output_root))
        if selected:
            self.save(target_dir=Path(selected))

    def open_saved(self):
        if not self.confirm_replace(self._choose_saved):
            return
        self._choose_saved()

    def _choose_saved(self):
        selected = QFileDialog.getExistingDirectory(self, 'Chọn thư mục chứa region.json', str(self.output_root))
        if selected:
            try:
                self.load_region(Path(selected))
            except (ValueError, OSError, RuntimeError, KeyError, TypeError) as error:
                self.error(error)

    def load_region(self, folder):
        session = load_session(folder, self.source, fingerprint=self.fingerprint)
        if session.level != self.level or session.source_kind != self.source_kind:
            raise ValueError('Vùng đã lưu thuộc đốt hoặc nguồn mask khác. Hãy chọn đúng đốt và Baseline/Consensus trong demo.')
        from spinal_ct.localization import (
    LEVELS,
    AOSPINE_TARGET_LEVELS,
    AOSPINE_CLASSIFIABLE_LEVELS,
    ANATOMICAL_REFERENCE_LEVELS,
    get_region_biomech_config,
)
        _, _, session.hint = sample_plane(self.source, session.plane, self.labels, LEVELS.index(self.level)+1)
        try:
            parameters = plane_parameters(self.source, self.labels, LEVELS.index(self.level)+1, session.plane)
        except ValueError:
            parameters = None
        self.stop_editing()
        self.session = session
        self.pending_plane = False
        self.history.clear()
        self.refresh_blob_choices()
        for widget, key in ((self.offset, 'offset_mm'), (self.yaw, 'yaw_deg'), (self.tilt, 'tilt_deg')):
            widget.blockSignals(True)
            widget.setValue(parameters[key] if parameters else 0.)
            widget.blockSignals(False)
        self.applied_controls = (self.offset.value(), self.yaw.value(), self.tilt.value())
        self.plane_note.setText('1. Mặt phẳng đã tải; các thông số được khôi phục' if parameters else
                               '1. Mặt phẳng tùy chỉnh đã tải; các ô bên dưới chỉ dùng để tạo mới')
        config = (session.candidates or {}).get('config')
        for widget in (self.log_min, self.log_max):
            widget.blockSignals(True)
            widget.setMinimum(float(np.ceil(max(session.plane.spacing_xy_mm)*100)/100))
            widget.blockSignals(False)
        displayed = config or dict(scales=8, max_candidates=30, window_hu=[-200., 1500.],
                                   min_sigma_mm=2., max_sigma_mm=12., threshold=.03)
        self.blob_extras = {key: displayed[key] for key in ('scales', 'max_candidates', 'window_hu')}
        for widget, key in ((self.log_min, 'min_sigma_mm'), (self.log_max, 'max_sigma_mm'), (self.log_threshold, 'threshold')):
            widget.blockSignals(True)
            widget.setMaximum(max(widget.maximum(), displayed[key]))
            widget.setValue(displayed[key])
            widget.blockSignals(False)
        self.log_status.setText('Đã khôi phục thông số và ứng viên LoG đã lưu.' if config else 'Vùng đã lưu chưa có kết quả LoG.')
        self.samples.blockSignals(True)
        self.samples.setValue(session.sampling_config['samples'])
        self.samples.blockSignals(False)
        self.seed.blockSignals(True)
        self.seed.setText(str(session.sampling_config['seed']))
        self.seed.blockSignals(False)
        self.age.blockSignals(True)
        self.age.setCurrentIndex(self.age.findData(session.age_group))
        self.age.blockSignals(False)
        self.last_saved_path = Path(folder)
        self.last_saved_reviewed = session.reviewed
        self.saved_state = self.state_token()
        self._sessions_by_level[self.level] = self.session
        self.session.adjacent_sessions = self._sessions_by_level
        self._cache_current_level()
        self.recompute_all_levels()
        self.update_level_navigator_styles()
        self.status.setText('Đã mở vùng, kiểm tra khớp CT. Phép đo sẽ được tính lại khi bấm Đo. '
                            'Số điểm và seed được khôi phục theo bản lưu.')
        self.redraw()

    def update_aospine_ui(self):
        if not self.session:
            self.aospine_group.hide()
            return
        self.aospine_group.show()
        ao = self.session.aospine or self.session.recompute_aospine_classification()
        if not ao:
            return

        cls_name = ao.get('predicted_class', 'Normal')
        conf = float(ao.get('confidence', 0.0))
        sec = f" (kèm {ao['secondary_subtype']})" if ao.get('secondary_subtype') else ''
        rank = ao.get('rank', 1)

        self.doctor_override_combo.blockSignals(True)
        if self.session.doctor_confirmed_class:
            idx = self.doctor_override_combo.findText(self.session.doctor_confirmed_class)
            if idx >= 0:
                self.doctor_override_combo.setCurrentIndex(idx)
        else:
            self.doctor_override_combo.setCurrentIndex(0)
        self.doctor_override_combo.blockSignals(False)

        has_landmarks = (self.session.landmarks is not None and len(self.session.landmarks) == 6)
        has_override = bool(self.session.doctor_confirmed_class)

        if not has_landmarks and not has_override:
            self.aospine_badge.setText("Chưa đặt đủ 6 mốc")
            self.aospine_badge.setStyleSheet('background:#7f8c8d; color:white; font-weight:bold; font-size:13px; border-radius:4px; padding:4px;')
            self.aospine_rank.setText("Trạng thái: Chưa đặt đủ 6 mốc chiều cao để phân loại AO Spine")

            placeholder = "— (Cần đặt 6 mốc chiều cao hoặc bấm Tự động tách vùng)"
            self.lbl_delta_pw.setText(placeholder)
            self.lbl_delta_pw.setStyleSheet('color:#7f8c8d; font-style:italic; font-size:11px;')

            self.lbl_isp.setText(placeholder)
            self.lbl_isp.setStyleSheet('color:#7f8c8d; font-style:italic; font-size:11px;')

            self.lbl_trans.setText(placeholder)
            self.lbl_trans.setStyleSheet('color:#7f8c8d; font-style:italic; font-size:11px;')

            self.lbl_collapse.setText(placeholder)
            self.lbl_collapse.setStyleSheet('color:#7f8c8d; font-style:italic; font-size:11px;')

            self.lbl_proto.setText(placeholder)
            self.lbl_proto.setStyleSheet('color:#7f8c8d; font-style:italic; font-size:11px;')

            self.lbl_dl.setText(placeholder)
            self.lbl_dl.setStyleSheet('color:#7f8c8d; font-style:italic; font-size:11px;')

            self.lbl_guards.setText(placeholder)
            self.lbl_guards.setStyleSheet('color:#7f8c8d; font-style:italic; font-size:11px;')

            self.aospine_warning.hide()
            self.aospine_rationale.setText(
                f"{self.level} - Bấm 'Tự động tách vùng và đặt 6 mốc' hoặc tự chấm 6 mốc để hệ thống tính toán tổn thương."
            )
            self._refresh_metric_label_heights()
            return

        eff_cls = self.session.doctor_confirmed_class or cls_name
        cfg_lvl = get_region_biomech_config(self.session.level)
        is_trunc = eff_cls == 'Ngoài vùng khảo sát (Chạm biên CT)' or ao.get('is_fov_truncated')
        is_ref_level = (
            (
                str(self.session.level).upper() in ANATOMICAL_REFERENCE_LEVELS
                or 'THAM CHIẾU' in eff_cls.upper()
                or ao.get('ai_mode') == 'anatomical_reference'
            )
            and not self.session.doctor_confirmed_class
        )
        is_unmarked = eff_cls == 'Chưa đặt đủ 6 mốc' or len(getattr(self.session, 'landmarks', [])) != 6

        if is_trunc or is_ref_level or is_unmarked:
            color = '#7f8c8d'
        elif eff_cls in ('C', 'A4', 'B1', 'B2', 'B3'):
            color = '#c0392b'
        elif eff_cls in ('A3', 'A2'):
            color = '#d35400'
        elif eff_cls == 'A1':
            color = '#f39c12'
        else:
            color = '#27ae60'

        if self.session.doctor_confirmed_class:
            self.aospine_badge.setText(f"[BS: {self.session.doctor_confirmed_class}] · AI: {cls_name} ({conf:.1%})")
        elif is_trunc:
            self.aospine_badge.setText("Ngoài vùng khảo sát (Chạm biên CT)")
        elif is_ref_level:
            self.aospine_badge.setText(eff_cls if 'Tham chiếu' in eff_cls else f"{self.session.level} (Tham chiếu)")
        elif is_unmarked:
            self.aospine_badge.setText("Chưa đặt đủ 6 mốc")
        else:
            self.aospine_badge.setText(f"{cls_name}{sec} · {conf:.1%}")
        self.aospine_badge.setStyleSheet(f'background:{color}; color:white; font-weight:bold; font-size:13px; border-radius:4px; padding:4px;')
        total_ranked = ao.get('total_ranked', len(self._sessions_by_level) or 1)
        if is_trunc:
            self.aospine_rank.setText("Trạng thái: Đốt sống bị cắt cụt do chạm mép biên trường chụp")
        elif is_ref_level:
            self.aospine_rank.setText("Trạng thái: Mốc tham chiếu giải phẫu (C1–C2 / S1)")
        elif is_unmarked:
            self.aospine_rank.setText("Trạng thái: Chưa đặt đủ 6 mốc giải phẫu")
        else:
            self.aospine_rank.setText(f"Hạng nghi ngờ: #{rank} / {total_ranked} (Mức độ nặng: {ao.get('lesion_severity_score', 0.0):.2f})")

        ret = self.session.retropulsion or {}
        delta_pw = float(ret.get('delta_posterior_mm', 0.0))
        c_probs = ao.get('concept_probs') or {}
        raw_m = ao.get('raw_metrics') or {}
        isp = float(raw_m.get('isp_ratio', c_probs.get('isp_ratio', 1.0)))
        trans = float(raw_m.get('translation_mm', c_probs.get('translation_mm', 0.0)))
        collapse = float(raw_m.get('relative_collapse_ratio', c_probs.get('relative_collapse_ratio', 1.0)))

        trans_thresh = cfg_lvl['trans_thresh_mm']
        pw_thresh = cfg_lvl['pw_thresh_mm']

        if is_trunc or is_ref_level or is_unmarked:
            delta_pw = 0.0
            isp = 1.0
            trans = 0.0
            collapse = 1.0
        elif eff_cls == 'Normal':
            delta_pw = 0.0
            isp = min(isp, 1.0)
            if trans < trans_thresh:
                trans = 0.0

        if delta_pw > pw_thresh:
            self.lbl_delta_pw.setText(f"🔴 {delta_pw:.1f} mm (Cảnh báo lồi > {pw_thresh:.1f} mm)")
            self.lbl_delta_pw.setStyleSheet('color:#c0392b; font-weight:bold; font-size:11px;')
        else:
            self.lbl_delta_pw.setText(f"🟢 {delta_pw:.1f} mm (Bình thường ≤ {pw_thresh:.1f} mm)")
            self.lbl_delta_pw.setStyleSheet('color:#27ae60; font-weight:bold; font-size:11px;')

        if isp >= 1.45:
            self.lbl_isp.setText(f"🔴 {isp:.2f} (Toác dải căng sau ≥ 1.45)")
            self.lbl_isp.setStyleSheet('color:#c0392b; font-weight:bold; font-size:11px;')
        elif isp > 1.15:
            self.lbl_isp.setText(f"🟡 {isp:.2f} (Nghi ngờ M1)")
            self.lbl_isp.setStyleSheet('color:#f39c12; font-weight:bold; font-size:11px;')
        else:
            self.lbl_isp.setText(f"🟢 {isp:.2f} (Bình thường ≤ 1.15)")
            self.lbl_isp.setStyleSheet('color:#27ae60; font-weight:bold; font-size:11px;')

        if trans >= trans_thresh:
            self.lbl_trans.setText(f"🔴 {trans:.1f} mm (Trượt/mất vững Type C ≥ {trans_thresh:.1f} mm)")
            self.lbl_trans.setStyleSheet('color:#c0392b; font-weight:bold; font-size:11px;')
        else:
            self.lbl_trans.setText(f"🟢 {trans:.1f} mm (Bình thường < {trans_thresh:.1f} mm)")
            self.lbl_trans.setStyleSheet('color:#27ae60; font-weight:bold; font-size:11px;')

        pct_loss = max(0.0, (1.0 - collapse) * 100.0)
        pct_kept = min(100.0, collapse * 100.0)
        if collapse <= 0.78:
            self.lbl_collapse.setText(f"🔴 Xẹp -{pct_loss:.0f}% (Bảo tồn {pct_kept:.0f}% - Vỡ nặng ≤ 78%)")
            self.lbl_collapse.setStyleSheet('color:#c0392b; font-weight:bold; font-size:11px;')
        elif collapse <= 0.85:
            self.lbl_collapse.setText(f"🟡 Xẹp -{pct_loss:.0f}% (Bảo tồn {pct_kept:.0f}% - Giảm nhẹ)")
            self.lbl_collapse.setStyleSheet('color:#f39c12; font-weight:bold; font-size:11px;')
        else:
            self.lbl_collapse.setText(f"🟢 Bảo tồn {pct_kept:.0f}% chiều cao")
            self.lbl_collapse.setStyleSheet('color:#27ae60; font-weight:bold; font-size:11px;')

        # Cập nhật Triage Banner toàn cột sống
        p_sum = ao.get('patient_summary') or {}
        if not p_sum and hasattr(self, '_sessions_by_level'):
            for s in self._sessions_by_level.values():
                if s.aospine and s.aospine.get('patient_summary'):
                    p_sum = s.aospine['patient_summary']
                    break

        if p_sum:
            top1_lvl = p_sum.get('primary_lesion_level', '—')
            top1_cls = p_sum.get('primary_aospine_class', 'Normal')
            top2_list = p_sum.get('top2_levels', [])
            has_surg = p_sum.get('has_surgical_instability', False)
            top2_str = ', '.join(top2_list) if top2_list else '—'

            if has_surg:
                self.aospine_triage_banner.setText(
                    f"⚠️ CẢNH BÁO MẤT VỮNG PHẪU THUẬT\n"
                    f"• Top-1 tổn thương: {top1_lvl} [{top1_cls}]\n"
                    f"• Vùng nghi ngờ: {top2_str}"
                )
                self.aospine_triage_banner.setStyleSheet(
                    'background:#fde8e8; color:#9b1c1c; border:1px solid #f8b4b4; border-radius:4px; padding:6px; font-weight:bold; font-size:11px;'
                )
            else:
                self.aospine_triage_banner.setText(
                    f"✓ Triage Toàn Cột Sống (Ổn định)\n"
                    f"• Top-1: {top1_lvl} [{top1_cls}] · Top-2: {top2_str}"
                )
                self.aospine_triage_banner.setStyleSheet(
                    'background:#e8f5e9; color:#1b5e20; border:1px solid #c8e6c9; border-radius:4px; padding:6px; font-size:11px;'
                )
        else:
            self.aospine_triage_banner.setText("Triage toàn cột sống: Chưa có dữ liệu")
            self.aospine_triage_banner.setStyleSheet(
                'background:#f1f5f9; color:#334155; border:1px solid #cbd5e1; border-radius:4px; padding:6px; font-size:11px;'
            )

        # Cập nhật Trụ cột 2 (Ngân hàng mẫu) & Trụ cột 3 (CNN) & Guards
        if is_ref_level:
            self.lbl_proto.setText("— (Mốc tham chiếu giải phẫu C1/C2/S1)")
            self.lbl_proto.setStyleSheet('color:#7f8c8d; font-style:italic; font-size:11px;')
            self.lbl_dl.setText("— (Mốc tham chiếu giải phẫu C1/C2/S1)")
            self.lbl_dl.setStyleSheet('color:#7f8c8d; font-style:italic; font-size:11px;')
            self.lbl_guards.setText("— (Không áp dụng guard cho mốc tham chiếu)")
            self.lbl_guards.setStyleSheet('color:#7f8c8d; font-style:italic; font-size:11px;')
        else:
            fusion_diag = ao.get('fusion_diagnostics') or {}
            proto_res = fusion_diag.get('prototype_result') or {}
            p_anom = proto_res.get('p_anomaly')
            if p_anom is not None:
                p_anom_float = float(p_anom)
                p_cls = proto_res.get('predicted_class', 'Normal')
                p_ref = proto_res.get('reference_level', self.level)
                if p_anom_float >= 0.50:
                    self.lbl_proto.setText(f"🔴 Bất thường {p_anom_float*100:.1f}% · Lớp {p_cls} (so {p_ref})")
                    self.lbl_proto.setStyleSheet('color:#c0392b; font-weight:bold; font-size:11px;')
                else:
                    self.lbl_proto.setText(f"🟢 Bình thường {p_anom_float*100:.1f}% (so {p_ref})")
                    self.lbl_proto.setStyleSheet('color:#27ae60; font-weight:bold; font-size:11px;')
            else:
                self.lbl_proto.setText("— (Chưa khớp mẫu vùng)" if cfg_lvl['ai_mode'] == 'regional_2pillar' else "— (Ngân hàng mẫu chạy Fallback)")
                self.lbl_proto.setStyleSheet('color:#7f8c8d; font-style:italic; font-size:11px;')

            dl_probs = fusion_diag.get('raw_p_dl') or fusion_diag.get('dl_probs') or {}
            if dl_probs:
                self.lbl_dl.setText(
                    f"P_frac={dl_probs.get('p_fracture', 0.0):.2f} · P_pw={dl_probs.get('p_pw', 0.0):.2f} · "
                    f"P_tb={dl_probs.get('p_post_tb', 0.0):.2f} · P_trans={dl_probs.get('p_trans', 0.0):.2f}"
                )
                self.lbl_dl.setStyleSheet('color:#2c3e50; font-size:11px;')
            elif cfg_lvl['ai_mode'] == 'regional_2pillar':
                self.lbl_dl.setText("— (Chế độ 2 Trụ cột vùng cổ–ngực; CNN chỉ áp dụng T10–L5)")
                self.lbl_dl.setStyleSheet('color:#7f8c8d; font-style:italic; font-size:11px;')
            else:
                self.lbl_dl.setText("— (Chạy Fallback: Chưa nạp checkpoint CNN)")
                self.lbl_dl.setStyleSheet('color:#7f8c8d; font-style:italic; font-size:11px;')

            guards = fusion_diag.get('triggered_guards') or []
            if guards:
                self.lbl_guards.setText('⚠ ' + '; '.join(guards))
                self.lbl_guards.setStyleSheet('color:#c0392b; font-weight:bold; font-size:11px;')
            else:
                self.lbl_guards.setText("✓ An toàn (Không kích hoạt guard)")
                self.lbl_guards.setStyleSheet('color:#27ae60; font-weight:bold; font-size:11px;')

        warnings_list = list(ao.get('modifiers', []))
        if ao.get('is_indeterminate'):
            for r in ao.get('rejection_reasons', []):
                warnings_list.append(f"Chưa chắc chắn: {r}")
        if warnings_list:
            self.aospine_warning.setText('⚠ ' + '\n⚠ '.join(warnings_list))
            self.aospine_warning.show()
        else:
            self.aospine_warning.hide()

        self.aospine_rationale.setText(ao.get('clinical_rationale_vi', ''))
        self._refresh_metric_label_heights()

    def _refresh_metric_label_heights(self):
        if not hasattr(self, 'ao_form'):
            return
        for lbl in (self.lbl_delta_pw, self.lbl_isp, self.lbl_trans, self.lbl_collapse, self.lbl_proto, self.lbl_dl, self.lbl_guards):
            if lbl is not None:
                lbl.setMinimumHeight(0)
                avail_w = max(100, lbl.width())
                needed_h = lbl.heightForWidth(avail_w)
                lbl.setMinimumHeight(max(18, needed_h))
        self.ao_form.invalidate()
        if hasattr(self, 'aospine_group'):
            self.aospine_group.updateGeometry()
        if hasattr(self, 'controls_panel'):
            self.controls_panel.updateGeometry()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._refresh_metric_label_heights()

    def redraw(self, *_):
        # A polygon selector owns its axes until completion; don't replace them.
        if self.selector:
            self.sync()
            return
        self.figure.clear()
        self.figure.set_facecolor('#1e1e2e')
        gs = self.figure.add_gridspec(1, 3)
        self.body_ax = self.figure.add_subplot(gs[0, 0])
        show_norm = getattr(self, 'toggle_norm_view', None) and self.toggle_norm_view.isChecked()
        if show_norm:
            self.clean_ax = self.figure.add_subplot(gs[0, 1])
            self.normalized_ax = self.clean_ax
        else:
            self.clean_ax = self.figure.add_subplot(gs[0, 1], sharex=self.body_ax, sharey=self.body_ax)
            self.normalized_ax = self.clean_ax
        self.convergence_ax = self.figure.add_subplot(gs[0, 2])
        self.table.setRowCount(0)

        show_mask = self.toggle_mask.isChecked() and not self.hide_overlays_temp
        show_landmarks = self.toggle_landmarks.isChecked() and not self.hide_overlays_temp
        show_aospine = self.toggle_aospine.isChecked() and not self.hide_overlays_temp

        if self.session:
            self.update_aospine_ui()
            draw_body(
                self.body_ax,
                self.session,
                show_points=self.show_points.isChecked() and not self.hide_overlays_temp,
                show_blobs=self.show_blobs.isChecked() and not self.hide_overlays_temp,
                show_aospine=show_aospine,
                show_mask=show_mask,
                show_landmarks=show_landmarks,
                dark_theme=True,
            )
            if show_norm:
                draw_normalized(self.normalized_ax, self.session, dark_theme=True)
            else:
                draw_clean_reference(self.clean_ax, self.session, dark_theme=True)
            candidates = (self.session.candidates or {}).get('candidates', [])
            index = self.blob_choices.currentIndex()
            if self.show_blobs.isChecked() and not self.hide_overlays_temp and 0 <= index < len(candidates):
                self.body_ax.plot(*candidates[index]['centre_xy_mm'], '+', color='#fc64f0', markersize=15, markeredgewidth=2)
            report = self.session.result if self.session.reviewed else None
            if report and 'monte_carlo_area' in report and 'convergence' in report['monte_carlo_area']:
                draw_convergence(self.convergence_ax, report, dark_theme=True)
            else:
                self.convergence_ax.set_facecolor('#1e1e2e')
                self.convergence_ax.text(.5, .5, 'Xác nhận và đo\nđể xem hội tụ MC', ha='center', va='center',
                                         transform=self.convergence_ax.transAxes, color='#888899', fontsize=10)
                self.convergence_ax.axis('off')
            if report:
                values = []
                if self.session.aospine:
                    ao = self.session.aospine
                    eff_cls = self.session.doctor_confirmed_class or ao.get('predicted_class', 'Normal')
                    sec = f" (kèm {ao['secondary_subtype']})" if ao.get('secondary_subtype') else ''
                    doc_str = f" [Bác sĩ xác nhận: {self.session.doctor_confirmed_class}]" if self.session.doctor_confirmed_class else ''
                    values.append(('AO Spine dự đoán', f"{eff_cls}{sec} ({ao.get('confidence', 0.0):.1%}){doc_str}"))
                    values.append(('Hạng tổn thương toàn cột sống', f"#{ao.get('rank', 1)}"))
                    ret = self.session.retropulsion or {}
                    values.append(('Độ lồi tường sau Δ_post (mm)', f"{ret.get('delta_posterior_mm', 0.0):.1f}"))
                    c_probs = ao.get('concept_probs') or {}
                    values.append(('Tỷ lệ liên gai sau (ISP)', f"{c_probs.get('isp_ratio', 1.0):.2f}"))
                    values.append(('Độ lệch trục translation (mm)', f"{c_probs.get('translation_mm', 0.0):.1f}"))
                    values.append(('Tỷ lệ xẹp tương đối R_collapse', f"{c_probs.get('relative_collapse_ratio', 1.0):.2f}"))
                    if ao.get('modifiers'):
                        values.append(('Cảnh báo Modifiers', '; '.join(ao['modifiers'])))
                f, mc = report['features'], report['monte_carlo_area']
                values += [('Diện tích đếm pixel (mm²)', f['area_mm2']), ('Cao/rộng theo mặt phẳng', f['height_width_ratio']),
                          ('Tỷ lệ lấp đầy hộp bao', f['fill_ratio']), ('Solidity', f['solidity']),
                          ('Góc ellipse (độ)', f['ellipse']['angle_deg']), ('Tỷ lệ trục ellipse', f['ellipse']['axis_ratio'])]
                for name, key in (('Chiều cao trước (mm)', 'anterior_mm'), ('Chiều cao giữa (mm)', 'middle_mm'),
                                  ('Chiều cao sau (mm)', 'posterior_mm'), ('Trước/sau', 'anterior_posterior_ratio'),
                                  ('Giữa/sau', 'middle_posterior_ratio')):
                    values.append((name, (report['heights'] or {}).get(key, 'Chưa đặt mốc')))
                low, high = mc['sampling_interval95_mm2']
                values += [('MC diện tích (mm²)', mc['area_mm2']), ('Sai lệch MC so với đếm pixel (mm²)', mc['error_vs_pixel_area_mm2']),
                           ('Khoảng lấy mẫu 95% MC (mm²)', f'{low:.2f} – {high:.2f}'), ('Số điểm / seed', f'{mc["samples"]} / {mc["seed"]}')]
                if 'elbow' in mc:
                    elbow = mc['elbow']
                    values.append(('Điểm Cùi chỏ (Elbow point) (mm²)', f"{elbow['area_mm2']:.4f} (N={elbow['samples']:,})"))
                self.table.setRowCount(len(values))
                for row, (name, value) in enumerate(values):
                    self.table.setItem(row, 0, QTableWidgetItem(name))
                    self.table.setItem(row, 1, QTableWidgetItem(f'{value:,.4f}' if isinstance(value, (float, int)) else str(value)))
        else:
            for ax in (self.body_ax, self.clean_ax, self.convergence_ax):
                ax.set_facecolor('#1e1e2e')
                ax.axis('off')
            self.body_ax.text(.5, .5, 'Áp dụng mặt phẳng để chọn vùng mới', ha='center', va='center',
                              transform=self.body_ax.transAxes, color='#e0e0e0')
        self.canvas.draw_idle()
        self.sync()
        self.update_level_navigator_styles()

    def state_token(self):
        if not self.session:
            return None
        return (self.session._signature(), self.session.reviewed, self.samples.value(), self.seed.text(),
                json.dumps(self.log_config(), sort_keys=True), self.session.doctor_confirmed_class)

    def is_dirty(self):
        return self.state_token() != self.saved_state

    def workflow_state(self):
        if self.last_saved_path and not self.is_dirty():
            return 'Đã lưu · '+('Đã xác nhận' if self.session.reviewed else 'Vùng nháp')
        if self.session and self.session.reviewed:
            if self.session.result and self.session.result['warnings']:
                return 'Đã xác nhận · Có cảnh báo'
            return 'Đã xác nhận'
        return 'Chưa kiểm tra'

    def confirm_replace(self, continuation, *, force=False):
        if self.worker is not None:
            self.status.setText('Đang xử lý. Hãy chờ tác vụ hoàn tất.')
            return False
        if not force and not self.is_dirty():
            return True
        choice = QMessageBox.question(self, 'Giữ vùng đang chỉnh',
            'Lưu vùng hiện tại trước khi tiếp tục? Bạn có thể lưu nháp khi chưa xác nhận.',
            QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel, QMessageBox.Cancel)
        if choice == QMessageBox.Save:
            self.save(after=continuation)
            return False
        return choice == QMessageBox.Discard

    def _finish_close(self):
        self.stop_editing()
        self._closing = True
        super().reject()

    def reject(self):
        if self._closing:
            super().reject()
        elif self.confirm_replace(self._finish_close):
            self._finish_close()

    def closeEvent(self, event):
        event.ignore()
        self.reject()
