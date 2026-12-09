"""Windows desktop UI: live endpoint discovery and project recovery."""
from __future__ import annotations

from pathlib import Path
from dataclasses import dataclass
import threading

from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal, Qt
from PySide6.QtWidgets import (
    QApplication, QComboBox, QFileDialog, QHBoxLayout, QLabel, QMainWindow,
    QMessageBox, QPushButton, QStackedWidget, QStatusBar, QVBoxLayout,
    QWidget, QStyle, QDialog, QDialogButtonBox, QGridLayout, QLineEdit,
    QFormLayout, QListWidget, QListWidgetItem, QCheckBox, QDoubleSpinBox,
)

from ..project_autosave import A10DProjectAutosave, ProjectAutosaveError
from ..wasapi_backend import PortAudioWindowsBackend
from ..capture_pipeline import execute_protocol_capture, CaptureCancelledError, CapturePipelineError
from ..level_calibration import calibrate_playback_level
from ..level_probe_capture import build_band_limited_level_probe, execute_level_probe_capture
from ..measurement_context import build_a10d_summation_context
from ..session_preparation import (
    prepare_and_add_a10d_emitter_session,
    confirmed_acoustic_crossover_from_workflow,
)
from ..microphone_calibration import (
    MicrophoneCalibration, MicrophoneCalibrationError,
    load_builtin_em01_calibration, load_microphone_calibration,
)
from ..session_log_controller import SessionLogController
from ..rew_exchange import export_rew_frd_file, import_rew_frd
from ..rew_ir_exchange import export_rew_ir_bundle
from .capture_setup import prepare_session_capture, validate_session_protocol
from .project_setup import (
    A10D_EMITTER_LABELS, build_initial_workflow,
    confirmed_dsp_state_from_workflow,
)
from .presentation import EMITTERS, project_summary
from .audio_formats import format_options, format_label
from .theme import APP_STYLESHEET
from .widgets import MetricCard, ResponsePlot, SectionCard, VehicleMap


class _Signals(QObject):
    done=Signal(object)
    failed=Signal(str,str)
    progress=Signal(object)


class _FormatProbe(QRunnable):
    def __init__(self,backend,device,direction):
        super().__init__(); self.backend=backend; self.device=device; self.direction=direction; self.signals=_Signals()
    def run(self):
        try:
            result=self.backend.probe_input_formats(self.device) if self.direction=="input" else self.backend.probe_output_formats(self.device)
            self.signals.done.emit((self.direction,self.device.transient_id,result))
        except Exception as exc: self.signals.failed.emit(self.direction, f"{type(exc).__name__}: {exc}")


class _CaptureTask(QRunnable):
    def __init__(self, backend, input_device, output_device, input_format,
                 output_format, protocol, session, input_channel, session_logger=None,
                 microphone_calibration=None):
        super().__init__()
        self.backend=backend; self.input_device=input_device; self.output_device=output_device
        self.input_format=input_format; self.output_format=output_format
        self.protocol=protocol; self.session=session; self.input_channel=input_channel
        self.session_logger=session_logger
        self.microphone_calibration=microphone_calibration
        self.cancel_event=threading.Event(); self.signals=_Signals()

    def run(self):
        try:
            result=execute_protocol_capture(
                self.backend, input_device=self.input_device,
                output_device=self.output_device, input_format=self.input_format,
                output_format=self.output_format, protocol=self.protocol,
                session=self.session, context_fingerprint=self.session.context_fingerprint,
                input_channel=self.input_channel, cancel_event=self.cancel_event,
                session_logger=self.session_logger,
                microphone_calibration=self.microphone_calibration,
            )
            self.signals.done.emit(result)
        except Exception as exc:
            self.signals.failed.emit(type(exc).__name__, str(exc))



class _LevelCalibrationTask(QRunnable):
    """Run bounded, band-limited playback-level probes away from the GUI thread."""
    def __init__(self, backend, input_device, output_device, input_format,
                 output_format, session, input_channel, low_hz, high_hz,
                 session_logger=None):
        super().__init__()
        self.backend=backend
        self.input_device=input_device
        self.output_device=output_device
        self.input_format=input_format
        self.output_format=output_format
        self.session=session
        self.input_channel=input_channel
        self.low_hz=float(low_hz)
        self.high_hz=float(high_hz)
        self.session_logger=session_logger
        self.cancel_event=threading.Event()
        self.signals=_Signals()

    def run(self):
        try:
            self.session.validate_guided_routing()
            def probe(level_dbfs):
                if self.cancel_event.is_set():
                    raise CaptureCancelledError("level calibration cancelled by user")
                signal=build_band_limited_level_probe(
                    low_hz=self.low_hz, high_hz=self.high_hz,
                    target_peak_dbfs=level_dbfs,
                    output_channel=self.session.sweep_channel,
                )
                report=execute_level_probe_capture(
                    self.backend,
                    input_device=self.input_device,
                    output_device=self.output_device,
                    input_format=self.input_format,
                    output_format=self.output_format,
                    probe=signal,
                    expected_level_dbfs=level_dbfs,
                    input_channel=self.input_channel,
                    cancel_event=self.cancel_event,
                )
                self.signals.progress.emit(report)
                return report
            result=calibrate_playback_level(
                probe,context_fingerprint=self.session.context_fingerprint,
            )
            self.session.validate_guided_routing()
            self.signals.done.emit(result)
        except Exception as exc:
            self.signals.failed.emit(type(exc).__name__,str(exc))



@dataclass(frozen=True)
class _AutomaticMeasurementResult:
    captures: tuple
    repeatability: object
    total_attempts: int
    retry_count: int


@dataclass(frozen=True)
class _AutomaticMeasurementProgress:
    completed_repeats: int
    required_repeats: int
    attempt: int
    max_attempts: int
    message: str


class _AutomaticMeasurementTask(QRunnable):
    """Acquire the complete repeat series with bounded retries and one final assessment."""
    MAX_ATTEMPTS_PER_REPEAT = 3

    def __init__(self, backend, input_device, output_device, input_format,
                 output_format, initial_protocol, session, input_channel,
                 session_logger=None, microphone_calibration=None):
        super().__init__()
        self.backend=backend
        self.input_device=input_device
        self.output_device=output_device
        self.input_format=input_format
        self.output_format=output_format
        self.initial_protocol=initial_protocol
        self.session=session
        self.input_channel=input_channel
        self.session_logger=session_logger
        self.microphone_calibration=microphone_calibration
        self.cancel_event=threading.Event()
        self.signals=_Signals()

    def run(self):
        captures=[]
        total_attempts=0
        retry_count=0
        protocol=self.initial_protocol
        try:
            self.session.validate_guided_routing()
            while self.session.completed_repeats < self.session.required_repeats:
                if self.cancel_event.is_set():
                    raise CaptureCancelledError("automatic measurement cancelled by user")
                if protocol is None:
                    protocol=prepare_session_capture(self.session,self.output_format)
                attempt=0
                while True:
                    if self.cancel_event.is_set():
                        raise CaptureCancelledError("automatic measurement cancelled by user")
                    attempt+=1
                    total_attempts+=1
                    self.signals.progress.emit(_AutomaticMeasurementProgress(
                        self.session.completed_repeats,
                        self.session.required_repeats,
                        attempt,self.MAX_ATTEMPTS_PER_REPEAT,
                        f"Повтор {self.session.completed_repeats+1}/{self.session.required_repeats}: попытка {attempt}/{self.MAX_ATTEMPTS_PER_REPEAT}",
                    ))
                    try:
                        result=execute_protocol_capture(
                            self.backend,
                            input_device=self.input_device,
                            output_device=self.output_device,
                            input_format=self.input_format,
                            output_format=self.output_format,
                            protocol=protocol,
                            session=self.session,
                            context_fingerprint=self.session.context_fingerprint,
                            input_channel=self.input_channel,
                            cancel_event=self.cancel_event,
                            session_logger=self.session_logger,
                            microphone_calibration=self.microphone_calibration,
                        )
                    except CaptureCancelledError:
                        if (self.session.state.value=="retry"
                                and self.session.completed_repeats < self.session.required_repeats):
                            self.session.resume_capture_after_retry()
                        raise
                    except CapturePipelineError as exc:
                        if (self.session.state.value=="retry"
                                and self.session.completed_repeats < self.session.required_repeats):
                            self.session.resume_capture_after_retry()
                        else:
                            raise
                        if attempt >= self.MAX_ATTEMPTS_PER_REPEAT:
                            raise CapturePipelineError(
                                f"Повтор {self.session.completed_repeats+1} не прошёл контроль после {attempt} попыток: {exc}",
                                integrity=exc.integrity,
                            ) from exc
                        retry_count+=1
                        self.signals.progress.emit(_AutomaticMeasurementProgress(
                            self.session.completed_repeats,
                            self.session.required_repeats,
                            attempt,self.MAX_ATTEMPTS_PER_REPEAT,
                            f"Попытка отклонена: {exc}. Автоматический повтор без сброса серии.",
                        ))
                        continue
                    captures.append(result)
                    protocol=None
                    self.signals.progress.emit(_AutomaticMeasurementProgress(
                        self.session.completed_repeats,
                        self.session.required_repeats,
                        attempt,self.MAX_ATTEMPTS_PER_REPEAT,
                        f"Принят повтор {self.session.completed_repeats}/{self.session.required_repeats}",
                    ))
                    break
            repeatability=self.session.assess_series()
            self.signals.done.emit(_AutomaticMeasurementResult(
                tuple(captures),repeatability,total_attempts,retry_count,
            ))
        except Exception as exc:
            self.signals.failed.emit(type(exc).__name__,str(exc))


class MainWindow(QMainWindow):
    def __init__(self,backend=None):
        super().__init__(); self.setWindowTitle("Awave PhaseAlign"); self.resize(1440,900); self.setMinimumSize(1160,740)
        self.backend=backend; self.devices=(); self.project=None; self.selected_emitter_index=0; self.tasks=[]; self.pool=QThreadPool.globalInstance(); self.capture_task=None; self.capture_active=False
        self.session_log_controller=SessionLogController()
        self.microphone_calibration: MicrophoneCalibration | None = None
        self.microphone_calibration_path: Path | None = None
        self._build(); self.setStyleSheet(APP_STYLESHEET); self.refresh_devices(False); self._update_project()

    def _icon(self,name): return self.style().standardIcon(name)

    def _build(self):
        root=QWidget(); root.setObjectName("root"); outer=QHBoxLayout(root); outer.setContentsMargins(0,0,0,0); outer.setSpacing(0)
        side_widget=QWidget(); side_widget.setObjectName("sidebar"); side_widget.setFixedWidth(224)
        side=QVBoxLayout(side_widget); side.setContentsMargins(18,24,18,18); side.setSpacing(8)
        brand=QLabel("AWAVE"); brand.setObjectName("brand"); sub=QLabel("PHASE ALIGN"); sub.setObjectName("brandAccent")
        side.addWidget(brand); side.addWidget(sub); side.addSpacing(28); self.nav=[]
        items=[("Обзор",QStyle.StandardPixmap.SP_DesktopIcon),("Аудиоустройства",QStyle.StandardPixmap.SP_MediaVolume),("Анализ измерений",QStyle.StandardPixmap.SP_FileDialogContentsView),("Проект и данные",QStyle.StandardPixmap.SP_DialogSaveButton)]
        self.stack=QStackedWidget()
        for i,(label,icon) in enumerate(items):
            b=QPushButton(label); b.setObjectName("nav"); b.setIcon(self._icon(icon)); b.setCheckable(True); b.clicked.connect(lambda _=False,n=i:self.select_page(n)); side.addWidget(b); self.nav.append(b)
        side.addStretch(1); foot=QLabel("WINDOWS 11 EDITION\nResearch build · 0.1.0"); foot.setObjectName("muted"); foot.setStyleSheet("font-size:8pt"); side.addWidget(foot)
        outer.addWidget(side_widget)
        content=QWidget(); col=QVBoxLayout(content); col.setContentsMargins(30,24,30,18); col.addWidget(self.stack)
        self.stack.addWidget(self._overview()); self.stack.addWidget(self._audio()); self.stack.addWidget(self._measurement_page()); self.stack.addWidget(self._project_page())
        outer.addWidget(content,1); self.setCentralWidget(root); self.setStatusBar(QStatusBar()); self.statusBar().showMessage("Ожидание · физическая проверка оборудования не выполнялась"); self.select_page(0)

    def _header(self,title,subtitle):
        box=QVBoxLayout(); a=QLabel(title); a.setObjectName("pageTitle"); b=QLabel(subtitle); b.setObjectName("subtitle"); box.addWidget(a); box.addWidget(b); return box

    def _overview(self):
        page=QWidget(); layout=QVBoxLayout(page); layout.setContentsMargins(0,0,0,0); layout.setSpacing(18); layout.addLayout(self._header("Панель проекта","Измерительная система · Awave A10D · Changan UNI-S"))
        self.metrics=QHBoxLayout(); self.metrics.setSpacing(12); layout.addLayout(self.metrics)
        row=QHBoxLayout(); row.setSpacing(16)
        car=SectionCard("Карта акустической системы","Выберите излучатель · правый CDT ES-02A — временная опора",raised=True)
        self.car=VehicleMap(); self.car.emitterSelected.connect(self._emitter_selected); car.body.addWidget(self.car,1)
        self.emitter_label=QLabel("CH2 · CDT ES-02A · RIGHT REFERENCE"); self.emitter_label.setObjectName("good"); self.emitter_label.setAlignment(Qt.AlignmentFlag.AlignCenter); car.body.addWidget(self.emitter_label); row.addWidget(car,3)
        right=QVBoxLayout(); state=SectionCard("Состояние системы","Обнаружение реальных аудиоустройств Windows")
        self.input_status=QLabel("Микрофон: проверка не выполнена"); self.input_status.setObjectName("muted")
        self.output_status=QLabel("Выход: проверка не выполнена"); self.output_status.setObjectName("muted")
        note=QLabel("Физическая проверка Windows 11, микрофона и DSP A10D ещё не проводилась."); note.setObjectName("muted"); note.setWordWrap(True)
        state.body.addWidget(self.input_status); state.body.addWidget(self.output_status); state.body.addWidget(note); right.addWidget(state)
        quick=SectionCard("Быстрые действия"); self.overview_open_button=QPushButton("Открыть проект"); self.overview_open_button.setObjectName("primary"); self.overview_open_button.setIcon(self._icon(QStyle.StandardPixmap.SP_DialogOpenButton)); self.overview_open_button.clicked.connect(self.open_project)
        audio_btn=QPushButton("Настроить аудиоустройства"); audio_btn.setIcon(self._icon(QStyle.StandardPixmap.SP_MediaVolume)); audio_btn.clicked.connect(lambda:self.select_page(1)); quick.body.addWidget(self.overview_open_button); quick.body.addWidget(audio_btn); right.addWidget(quick); right.addStretch(1); row.addLayout(right,2); layout.addLayout(row,1); return page

    def _audio(self):
        page=QWidget(); layout=QVBoxLayout(page); layout.setContentsMargins(0,0,0,0); layout.setSpacing(18); layout.addLayout(self._header("Аудиоустройства","Системные endpoints Windows · WASAPI · без whitelist производителей и моделей"))
        row=QHBoxLayout(); row.setSpacing(14)
        inp=SectionCard("Вход микрофона","Любой USB-микрофон, предоставленный Windows как capture endpoint")
        self.input_combo=QComboBox(); self.input_combo.currentIndexChanged.connect(lambda:self._device_changed("input")); self.input_format_combo=QComboBox(); self.input_format_combo.setEnabled(False); self.input_format_combo.currentIndexChanged.connect(self._input_format_changed); self.input_channel_combo=QComboBox(); self.input_channel_combo.setEnabled(False); self.input_info=QLabel("Обновите список устройств"); self.input_info.setObjectName("muted"); self.input_info.setWordWrap(True)
        self.input_probe=QPushButton("Проверить форматы"); self.input_probe.clicked.connect(lambda:self._probe("input")); inp.body.addWidget(self.input_combo); inp.body.addWidget(self.input_info); inp.body.addWidget(QLabel("Формат захвата")); inp.body.addWidget(self.input_format_combo); inp.body.addWidget(QLabel("Физический вход микрофона")); inp.body.addWidget(self.input_channel_combo); inp.body.addWidget(self.input_probe)
        out=SectionCard("Выход воспроизведения","Стереовыход компьютера, включая разъём наушников, если он виден Windows")
        self.output_combo=QComboBox(); self.output_combo.currentIndexChanged.connect(lambda:self._device_changed("output")); self.output_format_combo=QComboBox(); self.output_format_combo.setEnabled(False); self.output_info=QLabel("Обновите список устройств"); self.output_info.setObjectName("muted"); self.output_info.setWordWrap(True)
        self.output_probe=QPushButton("Проверить форматы"); self.output_probe.clicked.connect(lambda:self._probe("output")); out.body.addWidget(self.output_combo); out.body.addWidget(self.output_info); out.body.addWidget(QLabel("Формат воспроизведения")); out.body.addWidget(self.output_format_combo); out.body.addWidget(self.output_probe)
        row.addWidget(inp,1); row.addWidget(out,1); layout.addLayout(row)
        calibration=SectionCard("Калибровка микрофона","EM-01: выберите фактическую ориентацию 0° или 90°. Приложение не определяет её автоматически.")
        calibration_row=QHBoxLayout()
        self.mic_orientation_combo=QComboBox()
        self.mic_orientation_combo.addItem("Выберите ориентацию микрофона",None)
        self.mic_orientation_combo.addItem("0°",0)
        self.mic_orientation_combo.addItem("90°",90)
        self.mic_orientation_combo.currentIndexChanged.connect(self._mic_orientation_changed)
        self.mic_builtin_button=QPushButton("Загрузить EM-01")
        self.mic_builtin_button.clicked.connect(self._load_builtin_microphone_calibration)
        self.mic_file_button=QPushButton("Выбрать файл…")
        self.mic_file_button.clicked.connect(self._load_microphone_calibration_file)
        calibration_row.addWidget(self.mic_orientation_combo,1)
        calibration_row.addWidget(self.mic_builtin_button)
        calibration_row.addWidget(self.mic_file_button)
        calibration.body.addLayout(calibration_row)
        self.mic_calibration_info=QLabel("Калибровочная кривая не загружена. Сессия с привязанной калибровкой не будет записана без совпадающего файла.")
        self.mic_calibration_info.setObjectName("muted")
        self.mic_calibration_info.setWordWrap(True)
        calibration.body.addWidget(self.mic_calibration_info)
        layout.addWidget(calibration)
        actions=QHBoxLayout(); self.device_refresh_button=QPushButton("Обновить список устройств"); self.device_refresh_button.setIcon(self._icon(QStyle.StandardPixmap.SP_BrowserReload)); self.device_refresh_button.clicked.connect(lambda:self.refresh_devices(True)); actions.addWidget(self.device_refresh_button); actions.addStretch(1); layout.addLayout(actions)
        result=SectionCard("Поддерживаемые форматы","Результат фактического запроса к драйверу выбранного endpoint")
        self.format_result=QLabel("Проверка ещё не запускалась."); self.format_result.setObjectName("muted"); self.format_result.setWordWrap(True); result.body.addWidget(self.format_result); layout.addWidget(result); layout.addStretch(1); return page

    def _project_page(self):
        page=QWidget(); layout=QVBoxLayout(page); layout.setContentsMargins(0,0,0,0); layout.setSpacing(18); layout.addLayout(self._header("Проект и данные","Контрольные точки .awaveproj · восстановление после перезапуска"))
        card=SectionCard("Активный проект","Проверка архива и всех вложенных измерительных сессий",raised=True)
        self.path_label=QLabel("Проект не открыт"); self.path_label.setObjectName("cardTitle"); self.path_label.setWordWrap(True)
        self.name_label=QLabel("—"); self.name_label.setObjectName("muted")
        self.workflow_label=QLabel("Состояние GuidedWorkflow не загружено"); self.workflow_label.setObjectName("muted")
        self.sessions_label=QLabel("Сохранённых сессий: 0"); self.sessions_label.setObjectName("muted")
        self.autosave_label=QLabel("Автосохранение не активно"); self.autosave_label.setObjectName("muted")
        for widget in (self.path_label,self.name_label,self.workflow_label,self.sessions_label,self.autosave_label): card.body.addWidget(widget)
        buttons=QHBoxLayout(); self.project_create_button=QPushButton("Новый проект"); self.project_create_button.setIcon(self._icon(QStyle.StandardPixmap.SP_FileIcon)); self.project_create_button.clicked.connect(self.create_project)
        self.project_open_button=QPushButton("Открыть .awaveproj"); self.project_open_button.setObjectName("primary"); self.project_open_button.setIcon(self._icon(QStyle.StandardPixmap.SP_DialogOpenButton)); self.project_open_button.clicked.connect(self.open_project)
        self.save_btn=QPushButton("Сохранить контрольную точку"); self.save_btn.setIcon(self._icon(QStyle.StandardPixmap.SP_DialogSaveButton)); self.save_btn.clicked.connect(self.save_project); self.save_btn.setEnabled(False)
        buttons.addWidget(self.project_create_button); buttons.addWidget(self.project_open_button); buttons.addWidget(self.save_btn); buttons.addStretch(1); card.body.addLayout(buttons); layout.addWidget(card)
        guided=SectionCard("Текущий этап настройки","Ручные действия на DSP. Программа фиксирует подтверждение, но не изменяет DSP.")
        self.stage_title=QLabel("Проект не открыт"); self.stage_title.setObjectName("cardTitle")
        self.stage_status=QLabel("Создайте или откройте проект, чтобы увидеть последовательность настройки."); self.stage_status.setObjectName("muted"); self.stage_status.setWordWrap(True)
        self.stage_actions=QListWidget(); self.stage_actions.setMinimumHeight(190); self.stage_actions.setWordWrap(True)
        self.stage_confirm_button=QPushButton("Подтвердить выполненные действия"); self.stage_confirm_button.setObjectName("primary"); self.stage_confirm_button.clicked.connect(self._confirm_guided_stage)
        self.stage_advance_button=QPushButton("Следующий этап"); self.stage_advance_button.setEnabled(False); self.stage_advance_button.clicked.connect(self._advance_guided_stage)
        stage_buttons=QHBoxLayout(); stage_buttons.addWidget(self.stage_confirm_button); stage_buttons.addWidget(self.stage_advance_button); stage_buttons.addStretch(1)
        guided.body.addWidget(self.stage_title); guided.body.addWidget(self.stage_status); guided.body.addWidget(self.stage_actions); guided.body.addLayout(stage_buttons); layout.addWidget(guided)
        logging=SectionCard("Журнал измерений","Структурированные события проекта, маршрутизации, калибровки и захватов")
        self.log_status_label=QLabel("Журнал не запущен. Выберите папку для сохранения JSONL."); self.log_status_label.setObjectName("muted"); self.log_status_label.setWordWrap(True)
        self.log_start_button=QPushButton("Выбрать папку журнала"); self.log_start_button.setIcon(self._icon(QStyle.StandardPixmap.SP_DialogSaveButton)); self.log_start_button.clicked.connect(self._start_session_log)
        self.log_stop_button=QPushButton("Остановить журнал"); self.log_stop_button.setEnabled(False); self.log_stop_button.clicked.connect(self._stop_session_log)
        log_actions=QHBoxLayout(); log_actions.addWidget(self.log_start_button); log_actions.addWidget(self.log_stop_button); log_actions.addStretch(1)
        logging.body.addWidget(self.log_status_label); logging.body.addLayout(log_actions); layout.addWidget(logging)
        disclaimer=QLabel("Сырая PCM-запись не сохраняется. Принятая деконволюированная IR и её временная provenance сохраняются в проекте; экспорт WAV + JSON доступен в анализе измерений. Подготовка сессии требует подтверждённого маршрута, текущего состояния DSP, фиксированного положения микрофона и загруженной калибровки."); disclaimer.setObjectName("muted"); disclaimer.setWordWrap(True); layout.addWidget(disclaimer); layout.addStretch(1); return page


    def _measurement_page(self):
        page=QWidget(); layout=QVBoxLayout(page); layout.setContentsMargins(0,0,0,0); layout.setSpacing(14)
        layout.addLayout(self._header("Анализ измерений","Просмотр сохранённых комплексных FRF · данные из .awaveproj, без синтетических кривых"))
        selectors=QHBoxLayout(); selectors.setSpacing(10)
        self.session_combo=QComboBox(); self.session_combo.setMinimumWidth(280); self.session_combo.currentIndexChanged.connect(self._refresh_session_inspector)
        self.repeat_combo=QComboBox(); self.repeat_combo.setMinimumWidth(180); self.repeat_combo.currentIndexChanged.connect(self._show_selected_response)
        selectors.addWidget(QLabel("Излучатель")); selectors.addWidget(self.session_combo,2); selectors.addWidget(QLabel("Повтор")); selectors.addWidget(self.repeat_combo,1)
        self.magnitude_button=QPushButton("АЧХ"); self.magnitude_button.setCheckable(True); self.magnitude_button.setChecked(True); self.magnitude_button.clicked.connect(lambda:self._set_plot_mode("magnitude"))
        self.phase_button=QPushButton("Фаза"); self.phase_button.setCheckable(True); self.phase_button.clicked.connect(lambda:self._set_plot_mode("phase"))
        selectors.addWidget(self.magnitude_button); selectors.addWidget(self.phase_button); layout.addLayout(selectors)
        self.response_plot=ResponsePlot(); plot_card=SectionCard("Частотная характеристика","Измерения проекта и отдельный просмотр импортированного REW FRD",raised=True); plot_card.body.addWidget(self.response_plot,1); layout.addWidget(plot_card,1)
        self.imported_rew_response=None
        self.import_rew_frd_button=QPushButton("Импорт FRD · просмотр")
        self.import_rew_frd_button.clicked.connect(self._import_rew_frd)
        self.show_project_response_button=QPushButton("Вернуться к измерению")
        self.show_project_response_button.setEnabled(False)
        self.show_project_response_button.clicked.connect(self._show_selected_response)
        external_actions=QHBoxLayout()
        external_actions.addWidget(self.import_rew_frd_button); external_actions.addWidget(self.show_project_response_button); external_actions.addStretch(1)
        layout.addLayout(external_actions)
        details=SectionCard("Данные выбранной сессии","Экспорт измерений для REW без изменения исходных данных")
        self.measurement_details=QLabel("Откройте проект, содержащий сохранённые измерения."); self.measurement_details.setObjectName("muted"); self.measurement_details.setWordWrap(True); details.body.addWidget(self.measurement_details)
        rew_actions=QHBoxLayout()
        self.export_frd_button=QPushButton("Экспорт FRD · АЧХ/фаза")
        self.export_frd_button.setEnabled(False)
        self.export_frd_button.clicked.connect(self._export_selected_rew_frd)
        self.export_ir_button=QPushButton("Экспорт IR · WAV + JSON")
        self.export_ir_button.setEnabled(False)
        self.export_ir_button.clicked.connect(self._export_selected_rew_ir)
        rew_actions.addWidget(self.export_frd_button); rew_actions.addWidget(self.export_ir_button); rew_actions.addStretch(1)
        details.body.addLayout(rew_actions); layout.addWidget(details)
        capture=SectionCard("Автоматическая измерительная серия","Три принятых повтора · до двух повторных попыток на каждый · одинаковые DSP, уровень, микрофон и маршрут.")
        self.capture_readiness=QLabel("Откройте проект и выберите подготовленную сессию."); self.capture_readiness.setObjectName("muted"); self.capture_readiness.setWordWrap(True); capture.body.addWidget(self.capture_readiness)
        capture_actions=QHBoxLayout()
        self.prepare_session_button=QPushButton("Подготовить сессию")
        self.prepare_session_button.clicked.connect(self._prepare_selected_session)
        self.prepare_session_button.setEnabled(False)
        capture_actions.addWidget(self.prepare_session_button)
        self.level_calibration_button=QPushButton("Калибровать уровень")
        self.level_calibration_button.setEnabled(False)
        self.level_calibration_button.clicked.connect(self._start_level_calibration)
        capture_actions.addWidget(self.level_calibration_button)
        self.capture_button=QPushButton("Запустить автоматическую серию"); self.capture_button.setObjectName("primary"); self.capture_button.setEnabled(False); self.capture_button.clicked.connect(self._start_capture)
        self.capture_stop_button=QPushButton("Остановить"); self.capture_stop_button.setEnabled(False); self.capture_stop_button.clicked.connect(self._stop_capture)
        capture_actions.addWidget(self.capture_button); capture_actions.addWidget(self.capture_stop_button); capture_actions.addStretch(1); capture.body.addLayout(capture_actions); layout.addWidget(capture)
        return page

    def _set_plot_mode(self,mode):
        self.magnitude_button.setChecked(mode=="magnitude"); self.phase_button.setChecked(mode=="phase")
        if self.imported_rew_response is not None:
            self._show_imported_rew_response()
        else:
            self._show_selected_response()

    def _show_imported_rew_response(self):
        response=self.imported_rew_response
        if response is None:
            return
        mode="magnitude" if self.magnitude_button.isChecked() else "phase"
        values=response.magnitude_db if mode=="magnitude" else response.phase_deg
        if values is None:
            self.response_plot.set_empty("В импортированном FRD нет фазы. Фазовые данные не синтезируются.")
        else:
            self.response_plot.set_curve_data(response.frequencies_hz,values,mode=mode)
        phase_state="есть" if response.phase_deg is not None else "нет"
        self.measurement_details.setText(
            f"Внешний FRD для просмотра: {response.title or 'без названия'}\\n"
            f"Точек: {len(response.frequencies_hz)} · уровень: {response.level_kind} · фаза: {phase_state}\\n"
            "Файл не добавлен в измерительную сессию и не участвует в расчёте временной привязки."
        )
        self.show_project_response_button.setEnabled(True)
        self.export_frd_button.setEnabled(False)
        self.export_ir_button.setEnabled(False)

    def _import_rew_frd(self):
        path,_=QFileDialog.getOpenFileName(
            self,"Импорт измерения REW","","REW frequency response (*.frd *.txt);;Все файлы (*)"
        )
        if not path:
            return
        try:
            content=Path(path).read_bytes()
            response=import_rew_frd(content,title=Path(path).stem)
        except Exception as exc:
            QMessageBox.warning(self,"FRD не принят",f"{type(exc).__name__}: {exc}")
            return
        self.imported_rew_response=response
        if response.phase_deg is None:
            self.phase_button.setEnabled(False)
            self.magnitude_button.setChecked(True)
        else:
            self.phase_button.setEnabled(True)
        self._show_imported_rew_response()
        self.statusBar().showMessage(f"FRD загружен для отдельного просмотра: {path}")


    def _refresh_session_inspector(self,*_args):
        if not hasattr(self,"session_combo"): return
        self.session_combo.blockSignals(True); self.session_combo.clear()
        sessions=() if self.project is None else self.project.project.sessions
        for index,session in enumerate(sessions):
            channels=session.channel_group
            channel_label=("CH"+"/CH".join(str(ch) for ch in channels)) if channels else "Каналы не указаны"
            self.session_combo.addItem(f"{session.speaker_id} · {channel_label} · {len(session.responses)} повт.",index)
        self.session_combo.blockSignals(False)
        self.repeat_combo.blockSignals(True); self.repeat_combo.clear()
        session_index=self.session_combo.currentData()
        if session_index is not None:
            session=sessions[int(session_index)]
            for index in range(len(session.responses)):
                self.repeat_combo.addItem(f"Повтор {index+1}",index)
        self.repeat_combo.blockSignals(False)
        self._show_selected_response()
        self._update_capture_controls()
        self._update_session_preparation_button()

    def _show_selected_response(self,*_args):
        if not hasattr(self,"response_plot"): return
        if self.imported_rew_response is not None:
            self.imported_rew_response=None
            self.show_project_response_button.setEnabled(False)
            self.phase_button.setEnabled(True)
        self.export_frd_button.setEnabled(False)
        self.export_ir_button.setEnabled(False)
        if self.project is None:
            self.response_plot.set_empty("Откройте проект с сохранёнными измерениями")
            self.measurement_details.setText("Нет активного проекта.")
            return
        sessions=self.project.project.sessions
        session_index=self.session_combo.currentData()
        if session_index is None or not sessions:
            self.response_plot.set_empty("В проекте пока нет сохранённых измерительных сессий")
            self.measurement_details.setText("Создайте или откройте проект с измерительными сессиями. График не заполняется демонстрационными данными.")
            return
        session=sessions[int(session_index)]
        response_index=self.repeat_combo.currentData()
        if response_index is None or not session.responses:
            self.response_plot.set_empty("Для этой сессии ещё нет принятых FRF")
        else:
            response=session.responses[int(response_index)]
            self.response_plot.set_response(response,"magnitude" if self.magnitude_button.isChecked() else "phase")
            self.export_frd_button.setEnabled(True)
            ir_records=session.impulse_responses
            self.export_ir_button.setEnabled(
                int(response_index) < len(ir_records) and ir_records[int(response_index)] is not None
            )
        channels=session.channel_group
        channel_label="CH"+"/CH".join(str(ch) for ch in channels) if channels else "не назначены"
        repeatability=session.repeatability_result
        repeatability_text=("пройдена" if repeatability and repeatability.accepted else "не пройдена" if repeatability else "не оценена")
        arrivals=[value for value in session.arrival_times_ms if value is not None]
        arrival_text=(f"акустическое прибытие: {len(arrivals)} оценок" if arrivals else "акустическое прибытие: нет достоверных оценок")
        selected_arrival = (
            session.arrival_times_ms[int(response_index)]
            if response_index is not None and int(response_index) < len(session.arrival_times_ms)
            else None
        )
        ir_available = (
            response_index is not None
            and int(response_index) < len(session.impulse_responses)
            and session.impulse_responses[int(response_index)] is not None
        )
        timing_text = (
            f"выбранный повтор: прибытие {selected_arrival:.3f} мс; IR сохранена"
            if selected_arrival is not None and ir_available
            else "выбранный повтор: временная IR-привязка недоступна"
        )
        self.measurement_details.setText(
            f"Сессия: {session.speaker_id} · {channel_label}\n"
            f"Состояние: {session.state.value} · принято повторов: {session.completed_repeats} · осталось: {session.remaining_repeats}\n"
            f"Калибровка уровня: {'принята' if session.selected_level_dbfs is not None else 'не выполнена'} · повторяемость: {repeatability_text}\n"
            f"{arrival_text} · {timing_text} · попыток контроля качества: {len(session.capture_quality_history)}"
        )

    def _export_selected_rew_frd(self):
        if self.project is None:
            return
        session=self._selected_session()
        index=self.repeat_combo.currentData()
        if session is None or index is None or not 0 <= int(index) < len(session.responses):
            QMessageBox.information(self,"Экспорт REW","Выберите измерительную сессию и принятый повтор.")
            return
        index=int(index)
        channels=session.channel_group or ()
        channel_label="CH"+"/CH".join(str(ch) for ch in channels) if channels else "channels_unassigned"
        suggested=f"{session.speaker_id}_{channel_label}_repeat{index+1}.frd"
        path,_=QFileDialog.getSaveFileName(
            self,"Экспорт АЧХ/фазы для REW",suggested,"REW frequency response (*.frd *.txt)"
        )
        if not path:
            return
        destination=Path(path)
        if destination.suffix.lower() not in {".frd",".txt"}:
            destination=destination.with_suffix(".frd")
        try:
            export_rew_frd_file(
                destination,session.responses[index],
                title=f"{session.speaker_id} · {channel_label} · repeat {index+1}",
                metadata={
                    "speaker_id":session.speaker_id,
                    "channel_group":channel_label,
                    "repeat":str(index+1),
                    "context_fingerprint":session.context_fingerprint,
                },
                level_kind="relative_transfer_db",
            )
        except Exception as exc:
            QMessageBox.warning(self,"Экспорт FRD не выполнен",f"{type(exc).__name__}: {exc}")
            return
        self.statusBar().showMessage(f"FRD экспортирован: {destination}")
        QMessageBox.information(
            self,"Экспорт FRD завершён",
            f"Файл сохранён:\n{destination}\n\nУровень записан как относительная передаточная характеристика, не SPL."
        )

    def _export_selected_rew_ir(self):
        if self.project is None:
            return
        session=self._selected_session()
        index=self.repeat_combo.currentData()
        if session is None or index is None or not 0 <= int(index) < len(session.impulse_responses):
            QMessageBox.information(self,"Экспорт IR","Выберите повтор с сохранённой временной IR-привязкой.")
            return
        index=int(index)
        capture=session.impulse_responses[index]
        if capture is None:
            QMessageBox.information(self,"Экспорт IR","Для этого повтора нет подтверждённой IR с временной привязкой.")
            return
        channels=session.channel_group or ()
        channel_label="CH"+"/".join(str(ch) for ch in channels) if channels else "channels_unassigned"
        suggested=f"{session.speaker_id}_{channel_label}_repeat{index+1}.wav"
        path,_=QFileDialog.getSaveFileName(
            self,"Экспорт IR для REW",suggested,"WAV impulse response (*.wav)"
        )
        if not path:
            return
        destination=Path(path)
        if destination.suffix.lower()!=".wav":
            destination=destination.with_suffix(".wav")
        try:
            wav_path,sidecar_path=export_rew_ir_bundle(capture,destination)
        except Exception as exc:
            QMessageBox.warning(self,"Экспорт IR не выполнен",f"{type(exc).__name__}: {exc}")
            return
        self.statusBar().showMessage(f"IR экспортирована: {wav_path} + JSON")
        QMessageBox.information(
            self,"Экспорт IR завершён",
            f"WAV: {wav_path}\nJSON: {sidecar_path}\n\nВременная привязка сохранена в sidecar. Не отделяйте JSON от WAV."
        )

    def select_page(self,index):
        self.stack.setCurrentIndex(index)
        for i,b in enumerate(self.nav): b.setChecked(i==index)

    def _emitter_selected(self,index):
        self.selected_emitter_index=int(index)
        name,channels=EMITTERS[index]; self.emitter_label.setText(f"{channels} · {name.upper()}")
        self._update_session_preparation_button()

    def refresh_devices(self,show_errors=True):
        if self.capture_active:
            return
        if self.backend is None:
            try: self.backend=PortAudioWindowsBackend()
            except Exception as exc: self._device_error(str(exc),show_errors); return

        previous = {
            "input": self._selected_device("input"),
            "output": self._selected_device("output"),
        }
        try: devices=self.backend.list_devices()
        except Exception as exc: self._device_error(f"{type(exc).__name__}: {exc}",show_errors); return

        self.devices=devices
        self.input_format_combo.clear(); self.input_format_combo.setEnabled(False); self.input_channel_combo.clear(); self.input_channel_combo.setEnabled(False); self.output_format_combo.clear(); self.output_format_combo.setEnabled(False)
        selection_warnings = []
        for combo,direction in ((self.input_combo,"input"),(self.output_combo,"output")):
            eligible = [
                d for d in devices
                if (d.max_input_channels if direction=="input" else d.max_output_channels) > 0
            ]
            base_labels = [
                f"{d.name} · {d.host_api} · IN {d.max_input_channels}ch / OUT {d.max_output_channels}ch · {d.default_sample_rate:.0f} Hz"
                for d in eligible
            ]
            label_counts = {label: base_labels.count(label) for label in set(base_labels)}
            label_seen = {}
            combo.blockSignals(True); combo.clear()
            for d,label in zip(eligible,base_labels):
                if label_counts[label] > 1:
                    label_seen[label] = label_seen.get(label,0) + 1
                    label += f" · вариант {label_seen[label]}"
                default=d.is_default_input if direction=="input" else d.is_default_output
                combo.addItem(("По умолчанию · " if default else "")+label,d.transient_id)

            old = previous[direction]
            selected_index = -1
            warning = None
            if old is not None:
                stable_matches = [
                    i for i,d in enumerate(eligible) if d.identity_key == old.identity_key
                ]
                if len(stable_matches) == 1:
                    selected_index = stable_matches[0]
                elif len(stable_matches) > 1:
                    same_current_index = [
                        i for i,d in enumerate(eligible) if d.transient_id == old.transient_id
                    ]
                    if len(same_current_index) == 1:
                        selected_index = same_current_index[0]
                    else:
                        warning = "Найдено несколько неразличимых endpoint-записей. Выберите вариант вручную."
                else:
                    warning = "Ранее выбранное устройство больше не найдено. Выберите endpoint заново."
            elif eligible:
                defaults = [
                    i for i,d in enumerate(eligible)
                    if (d.is_default_input if direction=="input" else d.is_default_output)
                ]
                selected_index = defaults[0] if defaults else 0

            combo.setCurrentIndex(selected_index)
            combo.blockSignals(False)
            if warning:
                info_label = self.input_info if direction=="input" else self.output_info
                status_label = self.input_status if direction=="input" else self.output_status
                info_label.setText(warning)
                status_label.setText("Микрофон: требуется выбор" if direction=="input" else "Выход: требуется выбор")
                selection_warnings.append(warning)
            else:
                self._show_device(direction)

        summary = f"Найдено endpoint: {len(devices)} · входов: {self.input_combo.count()} · выходов: {self.output_combo.count()}"
        if selection_warnings:
            summary += " · требуется ручной выбор"
        self.statusBar().showMessage(summary)
        if not devices: self._device_error("Windows не вернула аудиоустройства.",False)
        self._update_capture_controls()

    def _device_error(self,message,show):
        self.input_combo.clear(); self.output_combo.clear(); self.input_format_combo.clear(); self.output_format_combo.clear(); self.input_channel_combo.clear(); self.input_channel_combo.setEnabled(False); self.input_format_combo.setEnabled(False); self.output_format_combo.setEnabled(False); self.input_info.setText(message); self.output_info.setText(message)
        self.input_status.setText("Микрофон: недоступен"); self.output_status.setText("Выход: недоступен")
        self.statusBar().showMessage("Аудиоустройства недоступны")
        if show: QMessageBox.warning(self,"Аудиоустройства",message)
        self._update_capture_controls()

    def _selected_device(self,direction):
        combo=self.input_combo if direction=="input" else self.output_combo; identity=combo.currentData()
        return next((d for d in self.devices if d.transient_id==identity),None)

    def _device_changed(self,direction):
        format_combo=self.input_format_combo if direction=="input" else self.output_format_combo
        format_combo.clear(); format_combo.setEnabled(False)
        if direction=="input":
            self.input_channel_combo.clear(); self.input_channel_combo.setEnabled(False)
        self._show_device(direction)
        self._update_capture_controls()

    def _show_device(self,direction):
        d=self._selected_device(direction)
        if d is None: return
        info=f"{d.host_api} · вход: {d.max_input_channels} ch · выход: {d.max_output_channels} ch · default {d.default_sample_rate:.0f} Hz\nВыбор сохраняется по профилю endpoint; индексы PortAudio временные."
        (self.input_info if direction=="input" else self.output_info).setText(info)
        (self.input_status if direction=="input" else self.output_status).setText(("Микрофон: " if direction=="input" else "Выход: ")+d.name)

    def _probe(self,direction):
        device=self._selected_device(direction)
        if device is None: QMessageBox.information(self,"Проверка форматов","Сначала выберите доступное устройство."); return
        task=_FormatProbe(self.backend,device,direction); task.signals.done.connect(self._probe_done); task.signals.failed.connect(self._probe_failed); self.tasks.append(task)
        (self.input_probe if direction=="input" else self.output_probe).setEnabled(False); self.format_result.setText("Запрашиваем поддерживаемые форматы у драйвера…"); self.pool.start(task)

    def _probe_done(self,result):
        direction,device_id,formats=result; source=self.sender(); self.tasks=[t for t in self.tasks if t.signals is not source]
        (self.input_probe if direction=="input" else self.output_probe).setEnabled(True)
        device_combo=self.input_combo if direction=="input" else self.output_combo
        format_combo=self.input_format_combo if direction=="input" else self.output_format_combo
        if device_combo.currentData()!=device_id:
            return
        options=format_options(formats,direction)
        format_combo.clear()
        for audio_format in options:
            format_combo.addItem(format_label(audio_format),audio_format)
        format_combo.setEnabled(bool(options))
        if direction=="input":
            self._input_format_changed()
        if not options:
            self.format_result.setText("Драйвер не подтвердил пригодный формат. Для воспроизведения требуется стерео float32; для микрофона — минимум один входной канал.")
        else:
            self.format_result.setText(f"Выбрано: {format_label(options[0])}. Подтверждено пригодных форматов: {len(options)}. Выбор получен из ответа драйвера.")
        self._update_capture_controls()

    def _input_format_changed(self,*_args):
        if not hasattr(self,"input_channel_combo"):
            return
        self.input_channel_combo.clear()
        audio_format=self.input_format_combo.currentData()
        if audio_format is None:
            self.input_channel_combo.setEnabled(False)
            return
        for channel in range(audio_format.channels):
            self.input_channel_combo.addItem(f"Входной канал {channel + 1}",channel)
        # A mono endpoint has only one physically possible choice. For a
        # multi-channel endpoint, require an explicit user selection.
        if audio_format.channels == 1:
            self.input_channel_combo.setCurrentIndex(0)
        else:
            self.input_channel_combo.setCurrentIndex(-1)
        self.input_channel_combo.setEnabled(True)
        self._update_capture_controls()

    def _probe_failed(self,direction,message):
        source=self.sender(); self.tasks=[t for t in self.tasks if t.signals is not source]
        (self.input_probe if direction=="input" else self.output_probe).setEnabled(True)
        self.format_result.setText(("Проверка входа" if direction=="input" else "Проверка выхода")+": не завершена. "+message)
        self._update_capture_controls()

    def _selected_session(self):
        if self.project is None or not hasattr(self,"session_combo"):
            return None
        index=self.session_combo.currentData()
        if index is None:
            return None
        sessions=self.project.project.sessions
        return sessions[int(index)] if 0 <= int(index) < len(sessions) else None

    def _mic_orientation_changed(self,*_args):
        orientation=self.mic_orientation_combo.currentData()
        if self.microphone_calibration is not None and self.microphone_calibration.orientation_deg != orientation:
            self.microphone_calibration=None
            self.microphone_calibration_path=None
            self.mic_calibration_info.setText("Ориентация изменена. Предыдущая кривая сброшена; загрузите соответствующий файл.")
            self.mic_calibration_info.setObjectName("warn")
        enabled=orientation in {0,90} and not self.capture_active
        self.mic_builtin_button.setEnabled(enabled)
        self.mic_file_button.setEnabled(enabled)
        self._update_capture_controls()

    def _set_microphone_calibration(self, calibration, source_path=None):
        if not isinstance(calibration,MicrophoneCalibration):
            raise TypeError("Ожидался проверенный объект калибровки микрофона")
        if calibration.orientation_deg != self.mic_orientation_combo.currentData():
            raise MicrophoneCalibrationError("Ориентация файла не совпадает с выбранной ориентацией микрофона")
        self.microphone_calibration=calibration
        self.microphone_calibration_path=Path(source_path) if source_path is not None else None
        low,high=calibration.frequency_range_hz
        phase="есть" if calibration.has_phase_correction else "нет"
        sensitivity=("не указана" if calibration.sensitivity_dbfs_per_pa is None
                     else f"{calibration.sensitivity_dbfs_per_pa:.3f} dBFS/Pa")
        source=("встроенный файл" if source_path is None else str(Path(source_path)))
        self.mic_calibration_info.setText(
            f"{calibration.source_name} · {source}\n"
            f"Ориентация: {calibration.orientation_deg}° · точек: {len(calibration.frequencies_hz)} · "
            f"диапазон: {low:.2f}–{high:.2f} Hz\n"
            f"Фазовая коррекция: {phase} · чувствительность: {sensitivity}\n"
            f"SHA-256: {calibration.source_sha256}\nFingerprint: {calibration.fingerprint}"
        )
        self.mic_calibration_info.setObjectName("good")
        if self.session_log_controller.active:
            self.session_log_controller.event(
                "microphone_calibration_loaded",source_name=calibration.source_name,
                orientation_deg=calibration.orientation_deg,
                source_sha256=calibration.source_sha256,
                fingerprint=calibration.fingerprint,
            )
        self._update_capture_controls()

    def _load_builtin_microphone_calibration(self):
        orientation=self.mic_orientation_combo.currentData()
        if orientation not in {0,90}:
            QMessageBox.information(self,"Калибровка EM-01","Сначала укажите фактическую ориентацию микрофона: 0° или 90°.")
            return
        try:
            calibration=load_builtin_em01_calibration(orientation_deg=orientation)
            self._set_microphone_calibration(calibration)
        except Exception as exc:
            QMessageBox.warning(self,"Калибровка EM-01",f"Не удалось загрузить встроенную кривую: {exc}")

    def _load_microphone_calibration_file(self):
        orientation=self.mic_orientation_combo.currentData()
        if orientation not in {0,90}:
            QMessageBox.information(self,"Калибровка микрофона","Сначала укажите фактическую ориентацию микрофона: 0° или 90°.")
            return
        path,_=QFileDialog.getOpenFileName(
            self,"Выбрать файл калибровки микрофона","","Текстовые файлы (*.txt *.csv);;Все файлы (*)"
        )
        if not path:
            return
        try:
            calibration=load_microphone_calibration(path,orientation_deg=orientation)
            self._set_microphone_calibration(calibration,source_path=path)
        except Exception as exc:
            QMessageBox.warning(self,"Файл калибровки не принят",f"{type(exc).__name__}: {exc}")

    def _microphone_calibration_for_session(self,session):
        expected=session.microphone_calibration_fingerprint
        loaded=self.microphone_calibration
        if expected is None:
            if loaded is not None:
                raise RuntimeError(
                    "Выбранная сессия подготовлена без калибровки микрофона. "
                    "Загруженная кривая не будет применена; подготовьте новую сессию с ней."
                )
            return None
        if loaded is None:
            raise RuntimeError(
                "Сессия привязана к калибровке микрофона. Загрузите тот же файл и выберите сохранённую ориентацию."
            )
        provenance=session.microphone_calibration_provenance
        if (loaded.fingerprint!=expected
                or loaded.orientation_deg!=provenance["orientation_deg"]
                or loaded.source_sha256!=provenance["source_sha256"]):
            raise RuntimeError(
                "Загруженная калибровка не совпадает с fingerprint сессии. "
                "Выберите исходный файл и правильную ориентацию; захват заблокирован."
            )
        return loaded

    def _update_session_preparation_button(self):
        if not hasattr(self,"prepare_session_button"):
            return
        existing = set()
        if self.project is not None:
            existing = {session.speaker_id for session in self.project.project.sessions}
        speaker_id = f"a10d_emitter_{self.selected_emitter_index}"
        enabled = self.project is not None and not self.capture_active and speaker_id not in existing
        self.prepare_session_button.setEnabled(bool(enabled))
        self.prepare_session_button.setText(
            "Сессия уже создана" if speaker_id in existing else "Подготовить сессию"
        )


    def _level_calibration_band_defaults(self,session):
        crossover=session.acoustic_crossover
        low=None if crossover is None or crossover.hpf is None else crossover.hpf.frequency_hz * (2.0 ** 0.5)
        high=None if crossover is None or crossover.lpf is None else crossover.lpf.frequency_hz / (2.0 ** 0.5)
        return low,high

    def _update_level_calibration_button(self):
        if not hasattr(self,"level_calibration_button"):
            return
        session=self._selected_session()
        enabled=False
        if session is not None and not self.capture_active and session.selected_level_dbfs is None:
            try:
                session.validate_guided_routing()
                if not session.routing_confirmed:
                    raise RuntimeError("Маршрут DSP ещё не подтверждён")
                self._microphone_calibration_for_session(session)
                input_device=self._selected_device("input")
                output_device=self._selected_device("output")
                input_format=self.input_format_combo.currentData()
                output_format=self.output_format_combo.currentData()
                channel=self.input_channel_combo.currentData()
                if None in (input_device,output_device,input_format,output_format,channel):
                    raise RuntimeError("Не выбраны аудиоустройства или форматы")
                if input_format.sample_rate!=48000 or output_format.sample_rate!=48000:
                    raise RuntimeError("Для калибровки требуется 48 kHz на входе и выходе")
                if output_format.channels!=2 or output_format.dtype!="float32":
                    raise RuntimeError("Выход должен быть stereo float32")
                enabled=True
            except Exception:
                enabled=False
        self.level_calibration_button.setEnabled(enabled)
        if session is not None and session.selected_level_dbfs is not None:
            self.level_calibration_button.setText(f"Уровень принят · {session.selected_level_dbfs:.1f} dBFS")
        else:
            self.level_calibration_button.setText("Калибровать уровень")

    def _start_level_calibration(self):
        if self.project is None or self.capture_active:
            return
        session=self._selected_session()
        if session is None:
            return
        try:
            session.validate_guided_routing()
            if not session.routing_confirmed:
                raise RuntimeError("Сначала подтвердите фактически выполненную маршрутизацию DSP.")
            self._microphone_calibration_for_session(session)
            input_device=self._selected_device("input")
            output_device=self._selected_device("output")
            input_format=self.input_format_combo.currentData()
            output_format=self.output_format_combo.currentData()
            input_channel=self.input_channel_combo.currentData()
            if None in (input_device,output_device,input_format,output_format,input_channel):
                raise RuntimeError("Выберите вход, выход, подтверждённые форматы и входной канал.")
            input_format.validate(max_channels=input_device.max_input_channels)
            output_format.validate(max_channels=output_device.max_output_channels,allow_integer=False)
            if input_format.sample_rate!=48000 or output_format.sample_rate!=48000:
                raise RuntimeError("Калибровка уровня требует 48 kHz на входе и выходе.")
            if output_format.channels!=2 or output_format.dtype!="float32":
                raise RuntimeError("Выходной формат должен быть stereo float32.")
        except Exception as exc:
            QMessageBox.warning(self,"Калибровка уровня недоступна",str(exc))
            self._update_level_calibration_button()
            return

        suggested_low,suggested_high=self._level_calibration_band_defaults(session)
        dialog=QDialog(self)
        dialog.setWindowTitle("Безопасная полоса калибровки")
        dialog.setMinimumWidth(540)
        layout=QVBoxLayout(dialog)
        note=QLabel(
            "Калибровочный сигнал — ограниченный по частоте шум. Укажите полосу, "
            "в которой выбранный излучатель может безопасно воспроизводить сигнал. "
            "Предложенные границы отступают примерно на половину октавы от заданных "
            "акустических срезов; это не подтверждение допустимой мощности или SPL. "
            "Если физический предел не задан акустическим срезом, границу нужно указать вручную. "
            "Перед запуском установите умеренную громкость системы и DSP. "
            "Программа не меняет Windows volume, усиление микрофона или AGC."
        )
        note.setWordWrap(True)
        note.setObjectName("muted")
        layout.addWidget(note)
        form=QFormLayout()
        low_edit=QLineEdit("" if suggested_low is None else f"{suggested_low:.1f}")
        high_edit=QLineEdit("" if suggested_high is None else f"{suggested_high:.1f}")
        low_edit.setPlaceholderText("Укажите вручную: HPF не задан")
        high_edit.setPlaceholderText("Укажите вручную: LPF не задан")
        form.addRow("Нижняя граница, Hz",low_edit)
        form.addRow("Верхняя граница, Hz",high_edit)
        layout.addLayout(form)
        limits=QLabel(
            "Предложенные ограничения: "
            + (f"не ниже {suggested_low:.1f} Hz" if suggested_low is not None else "нижняя граница не определена")
            + " · "
            + (f"не выше {suggested_high:.1f} Hz" if suggested_high is not None else "верхняя граница не определена")
        )
        limits.setObjectName("muted")
        layout.addWidget(limits)
        confirm=QCheckBox("Подтверждаю, что выбранная полоса безопасна для этого излучателя и текущих усилений")
        layout.addWidget(confirm)
        buttons=QDialogButtonBox(QDialogButtonBox.StandardButton.Ok|QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Запустить калибровку")
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        if dialog.exec()!=QDialog.DialogCode.Accepted:
            return
        try:
            low=float(low_edit.text().replace(",","."))
            high=float(high_edit.text().replace(",","."))
            if not confirm.isChecked():
                raise ValueError("Не подтверждена безопасность выбранной полосы.")
            if not (20.0<=low<high<=20000.0):
                raise ValueError("Полоса должна находиться в диапазоне 20–20000 Hz.")
            if ((suggested_low is not None and low<suggested_low-1e-6)
                    or (suggested_high is not None and high>suggested_high+1e-6)):
                raise ValueError("Выбранная полоса выходит за предложенные границы акустических срезов.")
            if high/low<1.25:
                raise ValueError("Полоса слишком узкая для устойчивого калибровочного сигнала.")
        except Exception as exc:
            QMessageBox.warning(self,"Некорректная полоса",str(exc))
            return

        task=_LevelCalibrationTask(
            self.backend,input_device,output_device,input_format,output_format,
            session,int(input_channel),low,high,
            session_logger=self.session_log_controller.logger,
        )
        task.signals.progress.connect(self._level_calibration_progress)
        task.signals.done.connect(self._level_calibration_done)
        task.signals.failed.connect(self._level_calibration_failed)
        self.capture_task=task
        self._set_capture_busy(True)
        self.capture_readiness.setText(
            f"Калибровка уровня: полоса {low:.0f}–{high:.0f} Hz. "
            "Не меняйте громкость, микрофон, усиления или маршрут DSP."
        )
        self.capture_readiness.setObjectName("muted")
        self.pool.start(task)

    def _level_calibration_progress(self,report):
        self.capture_readiness.setText(
            f"Проба {report.playback_level_dbfs:.1f} dBFS · "
            f"пик микрофона {report.captured_peak_dbfs:.1f} dBFS · "
            f"SNR {report.snr_db:.1f} dB · клиппинг {report.clipping_fraction:.3g} · "
            f"стабильность {'да' if report.stable else 'нет'}"
        )

    def _level_calibration_done(self,result):
        self.capture_task=None
        self._set_capture_busy(False)
        session=self._selected_session()
        try:
            if session is None:
                raise RuntimeError("Измерительная сессия была изменена во время калибровки.")
            session.validate_guided_routing()
            session.level_calibration_finished(result)
            self._update_project()
            if result.accepted:
                self.capture_readiness.setText(
                    f"Уровень принят: {result.selected_level_dbfs:.1f} dBFS. "
                    "Этот уровень фиксируется для всех повторов данной сессии."
                )
                self.capture_readiness.setObjectName("good")
                self.statusBar().showMessage("Калибровка уровня принята")
            else:
                details="\n".join(result.reasons) or "Не найден допустимый уровень."
                QMessageBox.warning(self,"Калибровка не принята",details+"\nПроверьте шум, усиления и выбранную полосу; затем повторите.")
                self.capture_readiness.setText("Калибровка не принята. Исправьте условия и повторите.")
                self.capture_readiness.setObjectName("warn")
        except Exception as exc:
            QMessageBox.warning(self,"Результат калибровки не сохранён",str(exc))
            self.capture_readiness.setText(f"Калибровка не сохранена: {exc}")
            self.capture_readiness.setObjectName("warn")
        self._update_capture_controls()
        self._update_project()

    def _level_calibration_failed(self,error_type,message):
        self.capture_task=None
        self._set_capture_busy(False)
        if error_type=="CaptureCancelledError":
            self.capture_readiness.setText("Калибровка отменена. Уровень не изменён.")
            self.capture_readiness.setObjectName("muted")
        else:
            self.capture_readiness.setText(f"Калибровка не выполнена: {error_type}: {message}")
            self.capture_readiness.setObjectName("warn")
            QMessageBox.warning(self,"Ошибка калибровки уровня",f"{error_type}: {message}")
        self._update_capture_controls()
        self._update_level_calibration_button()

    def _prepare_selected_session(self):
        if self.project is None or self.capture_active:
            return
        emitter_index = self.selected_emitter_index
        speaker_id = f"a10d_emitter_{emitter_index}"
        if any(item.speaker_id == speaker_id for item in self.project.project.sessions):
            QMessageBox.information(self,"Подготовка сессии","Для выбранного физического излучателя сессия уже существует.")
            return
        try:
            input_device=self._selected_device("input")
            output_device=self._selected_device("output")
            input_format=self.input_format_combo.currentData()
            output_format=self.output_format_combo.currentData()
            input_channel=self.input_channel_combo.currentData()
            calibration=self.microphone_calibration
            if input_device is None or output_device is None:
                raise RuntimeError("Выберите отдельные входной микрофон и выход воспроизведения.")
            if input_format is None or output_format is None or input_channel is None:
                raise RuntimeError("Сначала проверьте форматы обоих устройств и выберите физический вход микрофона.")
            if calibration is None:
                raise RuntimeError("Загрузите калибровку EM-01 с правильной ориентацией 0° или 90°.")
            workflow=self.project.project.workflow
            dsp_state=confirmed_dsp_state_from_workflow(workflow)
            crossover=confirmed_acoustic_crossover_from_workflow(workflow,emitter_index)
        except Exception as exc:
            QMessageBox.warning(self,"Сессия не подготовлена",str(exc))
            return

        existing_sessions=tuple(self.project.project.sessions)
        initial_context=(
            getattr(existing_sessions[0],"summation_context",None)
            if existing_sessions else None
        )
        position_tracking_available=(
            not existing_sessions
            or (
                initial_context is not None
                and initial_context.microphone_position_offset_mm is not None
            )
        )
        if existing_sessions and initial_context is not None and (
            initial_context.microphone_position_offset_mm is not None
            and (
                any(abs(value)>1e-9 for value in initial_context.microphone_position_offset_mm)
                or any(abs(value)>1e-9 for value in initial_context.microphone_position_orientation_deg)
            )
        ):
            QMessageBox.warning(
                self,"Некорректная исходная точка",
                "Первая сессия проекта не содержит нулевую координатную опору. "
                "Автоматический контроль смещения для этого проекта отключён.",
            )
            position_tracking_available=False

        dialog=QDialog(self)
        dialog.setWindowTitle("Подготовка измерительной сессии")
        dialog.setMinimumWidth(620)
        layout=QVBoxLayout(dialog)
        explanation=QLabel(
            f"{A10D_EMITTER_LABELS[emitter_index]}\n"
            "Маршрутизация DSP должна быть подтверждена и фактически выполнена. "
            "Во время серии свипов микрофон остаётся неподвижным. При продолжении "
            "сессии после перерыва смещение указывается от первой позиции проекта, "
            "а не от последнего замера."
        )
        explanation.setWordWrap(True)
        explanation.setObjectName("muted")
        layout.addWidget(explanation)
        form=QFormLayout()
        position=QLineEdit()
        position.setPlaceholderText("Например: капсюль на уровне уха водителя, центр подголовника")
        form.addRow("Описание исходной точки",position)
        layout.addLayout(form)

        position_tracking=QCheckBox(
            "Вести координатный контроль относительно первой сессии проекта"
        )
        position_tracking.setChecked(
            position_tracking_available and (
                not existing_sessions or initial_context.microphone_position_offset_mm is not None
            )
        )
        position_tracking.setEnabled(not existing_sessions)
        if existing_sessions and not position_tracking_available:
            position_tracking.setChecked(False)
            position_tracking.setToolTip(
                "Первая сессия создана без координатного контроля; "
                "нельзя включить его только для последующих замеров."
            )
        layout.addWidget(position_tracking)

        coordinate_widget=QWidget()
        coordinate_grid=QGridLayout(coordinate_widget)
        coordinate_grid.setContentsMargins(0,0,0,0)
        coordinate_grid.setHorizontalSpacing(8)
        coordinate_grid.setVerticalSpacing(4)
        coordinate_grid.addWidget(QLabel("Смещение от исходной точки, мм"),0,0,1,6)
        coordinate_specs=(
            ("X · вправо", -100.0, 100.0),
            ("Y · вперёд", -100.0, 100.0),
            ("Z · вверх", -100.0, 100.0),
        )
        offset_spins=[]
        for column,(label,minimum,maximum) in enumerate(coordinate_specs):
            spin=QDoubleSpinBox()
            spin.setRange(minimum,maximum)
            spin.setDecimals(1)
            spin.setSingleStep(0.5)
            spin.setSuffix(" мм")
            spin.setKeyboardTracking(False)
            spin.setFixedWidth(112)
            coordinate_grid.addWidget(QLabel(label),1,column*2)
            coordinate_grid.addWidget(spin,1,column*2+1)
            offset_spins.append(spin)
        coordinate_grid.addWidget(QLabel("Изменение ориентации вокруг осей X/Y/Z, °"),2,0,1,6)
        orientation_spins=[]
        for column,label in enumerate(("X", "Y", "Z")):
            spin=QDoubleSpinBox()
            spin.setRange(-180.0,180.0)
            spin.setDecimals(1)
            spin.setSingleStep(0.5)
            spin.setSuffix("°")
            spin.setKeyboardTracking(False)
            spin.setFixedWidth(112)
            coordinate_grid.addWidget(QLabel(label),3,column*2)
            coordinate_grid.addWidget(spin,3,column*2+1)
            orientation_spins.append(spin)
        # The first session defines the immutable origin; its offset and
        # orientation are exactly zero by definition and cannot be edited.
        coordinate_widget.setEnabled(
            position_tracking.isChecked() and bool(existing_sessions)
        )
        position_tracking.toggled.connect(
            lambda checked: coordinate_widget.setEnabled(checked and bool(existing_sessions))
        )
        layout.addWidget(coordinate_widget)

        position_note=QLabel(
            "Координаты вводятся вручную: X — вправо, Y — вперёд автомобиля, Z — вверх. "
            "Углы — поворот вокруг соответствующих осей. Ноль означает исходную позицию. "
            "Это оценка пользователя, а не автоматическое отслеживание датчиком."
        )
        position_note.setWordWrap(True)
        position_note.setObjectName("muted")
        layout.addWidget(position_note)
        if not existing_sessions:
            baseline_note=QLabel(
                "Первая сессия задаёт неизменную опору (0,0,0). Если координатный контроль "
                "отключить сейчас, он останется недоступен для этой серии проекта."
            )
        elif position_tracking_available:
            baseline_note=QLabel(
                "Координатный контроль уже задан первой сессией. Для этой сессии введите "
                "смещение от неё; исходная точка не меняется."
            )
        else:
            baseline_note=QLabel(
                "Первая сессия не содержит координат. Смещение нельзя восстановить задним "
                "числом; расчёт будет выполняться без позиционной поправки и с явным статусом «не отслеживается»."
            )
        baseline_note.setWordWrap(True)
        baseline_note.setObjectName("muted")
        layout.addWidget(baseline_note)

        fixed=QCheckBox("Подтверждаю: микрофон жёстко зафиксирован и не перемещается между свипами")
        layout.addWidget(fixed)
        buttons=QDialogButtonBox(QDialogButtonBox.StandardButton.Save|QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Save).setText("Создать сессию")
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        if dialog.exec()!=QDialog.DialogCode.Accepted:
            return
        try:
            tracked_position=position_tracking.isChecked()
            position_offset=(
                tuple(spin.value() for spin in offset_spins)
                if tracked_position else None
            )
            position_orientation=(
                tuple(spin.value() for spin in orientation_spins)
                if tracked_position else None
            )
            summation_context=build_a10d_summation_context(
                workflow=workflow,
                emitter_index=emitter_index,
                current_dsp_state=dsp_state,
                microphone_position_description=position.text(),
                microphone_position_fixed=fixed.isChecked(),
                microphone_position_offset_mm=position_offset,
                microphone_position_orientation_deg=position_orientation,
                input_device=input_device,
                output_device=output_device,
                input_format=input_format,
                output_format=output_format,
                input_channel=int(input_channel),
                microphone_calibration=calibration,
            )
            session=prepare_and_add_a10d_emitter_session(
                self.project,
                emitter_index,
                current_dsp_state=dsp_state,
                summation_context=summation_context,
                acoustic_crossover=crossover,
                input_device=input_device,
                output_device=output_device,
                input_format=input_format,
                output_format=output_format,
                input_channel=int(input_channel),
                microphone_calibration=calibration,
                session_logger=self.session_log_controller.logger,
            )
        except Exception as exc:
            QMessageBox.warning(self,"Сессия не создана",f"{type(exc).__name__}: {exc}")
            return
        self._update_project()
        for index in range(self.session_combo.count()):
            if self.session_combo.itemText(index).startswith(session.speaker_id+" ·"):
                self.session_combo.setCurrentIndex(index)
                break
        self.statusBar().showMessage(
            f"Сессия подготовлена и сохранена · {A10D_EMITTER_LABELS[emitter_index]}"
        )

    def _capture_configuration(self, *, prepare=False):
        session=self._selected_session()
        if session is None:
            raise RuntimeError("В проекте нет выбранной измерительной сессии")
        microphone_calibration=self._microphone_calibration_for_session(session)
        input_device=self._selected_device("input")
        output_device=self._selected_device("output")
        input_format=self.input_format_combo.currentData()
        output_format=self.output_format_combo.currentData()
        input_channel=self.input_channel_combo.currentData()
        if input_device is None or output_device is None:
            raise RuntimeError("Выберите входной и выходной аудиоendpoint")
        if input_format is None or output_format is None:
            raise RuntimeError("Проверьте форматы обоих устройств через драйвер")
        if input_channel is None:
            raise RuntimeError("Выберите физический входной канал микрофона")
        input_format.validate(max_channels=input_device.max_input_channels)
        output_format.validate(max_channels=output_device.max_output_channels,allow_integer=False)
        if self.capture_active:
            raise RuntimeError("Измерительный захват уже выполняется")
        if prepare:
            protocol=prepare_session_capture(session,output_format)
        else:
            validate_session_protocol(session,output_format)
            protocol=None
        return session,input_device,output_device,input_format,output_format,protocol,int(input_channel),microphone_calibration

    def _update_capture_controls(self):
        if not hasattr(self,"capture_button"):
            return
        try:
            self._capture_configuration()
        except Exception as exc:
            self.capture_button.setEnabled(False)
            self.capture_readiness.setText(str(exc))
            self.capture_readiness.setObjectName("warn")
        else:
            self.capture_button.setEnabled(not self.capture_active)
            self.capture_readiness.setText("Готово: подтверждённая сессия, калиброванный уровень, выбранные устройства, форматы и входной канал.")
            self.capture_readiness.setObjectName("good")
        self.capture_stop_button.setEnabled(self.capture_active)
        self._update_level_calibration_button()

    def _set_capture_busy(self,busy):
        self.capture_active=bool(busy)
        for widget in (self.input_combo,self.output_combo,self.input_format_combo,
                       self.output_format_combo,self.input_channel_combo,
                       self.input_probe,self.output_probe,
                       self.mic_orientation_combo,self.mic_builtin_button,self.mic_file_button):
            widget.setEnabled(not busy and widget.count()>0 if isinstance(widget,QComboBox) else not busy)
        self.session_combo.setEnabled(not busy and self.session_combo.count()>0)
        self.repeat_combo.setEnabled(not busy and self.repeat_combo.count()>0)
        for widget in (self.device_refresh_button,self.overview_open_button,self.project_open_button,self.project_create_button,self.prepare_session_button,self.level_calibration_button):
            widget.setEnabled(not busy)
        self.save_btn.setEnabled(not busy and self.project is not None)
        self.log_start_button.setEnabled(not busy and not self.session_log_controller.active)
        self.log_stop_button.setEnabled(not busy and self.session_log_controller.active)
        self.capture_stop_button.setEnabled(busy)
        self.capture_button.setEnabled(False if busy else True)
        if not busy:
            self._update_capture_controls()

    def _start_capture(self):
        if self.capture_active:
            return
        session=self._selected_session()
        try:
            if session is not None and session.state.value=="retry":
                session.resume_capture_after_retry()
            session,input_device,output_device,input_format,output_format,protocol,input_channel,microphone_calibration=self._capture_configuration(prepare=True)
        except Exception as exc:
            QMessageBox.warning(self,"Измерение не готово",str(exc))
            self._update_capture_controls()
            return
        task=_AutomaticMeasurementTask(
            self.backend,input_device,output_device,input_format,
            output_format,protocol,session,input_channel,
            session_logger=self.session_log_controller.logger,
            microphone_calibration=microphone_calibration,
        )
        task.signals.done.connect(self._capture_done)
        task.signals.failed.connect(self._capture_failed)
        task.signals.progress.connect(self._capture_progress)
        self.capture_task=task
        self._set_capture_busy(True)
        self.capture_readiness.setText("Автоматическая серия запущена. Не меняйте громкость, микрофон или маршрут DSP.")
        self.capture_readiness.setObjectName("muted")
        self.pool.start(task)

    def _stop_capture(self):
        if self.capture_task is not None:
            self.capture_task.cancel_event.set()
            self.capture_stop_button.setEnabled(False)
            self.capture_readiness.setText("Остановка запрошена. Потоки будут закрыты безопасно.")

    def _capture_progress(self,progress):
        self.capture_readiness.setText(
            f"{progress.message}\nПринято: {progress.completed_repeats}/{progress.required_repeats} · "
            f"попытка: {progress.attempt}/{progress.max_attempts}"
        )
        self.capture_readiness.setObjectName("muted")

    def _capture_done(self,result):
        self.capture_task=None
        self._set_capture_busy(False)
        self._refresh_session_inspector()
        repeatability=result.repeatability
        report=repeatability.report
        if repeatability.accepted and report is not None:
            self.capture_readiness.setText(
                f"Серия принята: {report.measurement_count} повторов · "
                f"разброс АЧХ P95 {report.magnitude_std_p95_db:.3f} dB · "
                f"разброс фазы P95 {report.phase_std_p95_deg:.2f}° · "
                f"макс. разброс фазы {report.phase_std_max_deg:.2f}° · "
                f"согласованность фазы P05 {report.phase_consistency_p05:.4f}. "
                f"Повторных попыток: {result.retry_count}."
            )
            self.capture_readiness.setObjectName("good")
            self.statusBar().showMessage("Автоматическая серия и проверка повторяемости пройдены")
        else:
            reasons="; ".join(repeatability.reasons) or "Повторяемость не удалось оценить."
            self.capture_readiness.setText(
                f"Серия записана, но не принята по повторяемости: {reasons}. "
                "Автоматическая серия не запускается повторно: требуется проверить положение микрофона, шум и стабильность системы."
            )
            self.capture_readiness.setObjectName("warn")
            self.statusBar().showMessage("Серия измерена, но повторяемость не подтверждена")
        self._update_project()

    def _capture_failed(self,error_type,message):
        self.capture_task=None
        self._set_capture_busy(False)
        self._refresh_session_inspector()
        if error_type == "CaptureCancelledError":
            self.capture_readiness.setText("Автоматическая серия отменена. Принятые ранее повторы сохранены; незавершённый повтор можно запустить снова.")
            self.capture_readiness.setObjectName("muted")
            self.statusBar().showMessage("Серия отменена; принятые повторы сохранены")
        else:
            self.capture_readiness.setText(f"{error_type}: {message}")
            self.capture_readiness.setObjectName("warn")
            self.statusBar().showMessage("Измерительный захват не принят")
        self._update_project()

    def _attach_logger_to_project(self, logger):
        if self.project is None:
            return
        project=self.project.project
        project.workflow.set_session_logger(logger)
        for session in project.sessions:
            session.set_session_logger(logger)

    def _refresh_guided_stage(self):
        if not hasattr(self,"stage_actions"):
            return
        self.stage_actions.clear()
        if self.project is None:
            self.stage_title.setText("Проект не открыт")
            self.stage_status.setText("Создайте или откройте проект, чтобы увидеть последовательность настройки.")
            self.stage_confirm_button.setEnabled(False)
            self.stage_advance_button.setEnabled(False)
            return
        workflow=self.project.project.workflow
        if workflow.is_complete:
            self.stage_title.setText("Последовательность завершена")
            self.stage_status.setText("Все текущие этапы подтверждены. Следующие этапы появятся после получения и анализа необходимых измерений.")
            self.stage_confirm_button.setEnabled(False)
            self.stage_advance_button.setEnabled(False)
            return
        stage=workflow.current_stage
        pending=workflow.pending_actions
        confirmed=workflow.current_stage_confirmed
        self.stage_title.setText(stage.title)
        self.stage_status.setText(
            f"Этап {len(workflow.journal)+1} · "
            + ("Выполнение подтверждено. Перейдите дальше." if confirmed else
               f"Требуется подтвердить действий: {len(pending)}. Отметьте только то, что действительно выполнено на DSP.")
        )
        for action in pending:
            value_text=str(action.desired_value)
            if len(value_text)>240:
                value_text=value_text[:237]+"..."
            item=QListWidgetItem(f"{action.category.upper()} · {action.instruction}\nОжидаемая запись: {value_text}")
            item.setData(Qt.ItemDataRole.UserRole,action.action_id)
            item.setFlags(item.flags()|Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Unchecked)
            self.stage_actions.addItem(item)
        self.stage_confirm_button.setEnabled(not confirmed and bool(pending))
        self.stage_advance_button.setEnabled(confirmed)

    def _confirm_guided_stage(self):
        if self.project is None or self.capture_active:
            return
        workflow=self.project.project.workflow
        checked=tuple(
            self.stage_actions.item(index).data(Qt.ItemDataRole.UserRole)
            for index in range(self.stage_actions.count())
            if self.stage_actions.item(index).checkState()==Qt.CheckState.Checked
        )
        try:
            workflow.confirm_current_stage(checked)
        except Exception as exc:
            QMessageBox.warning(self,"Этап не подтверждён",str(exc))
            return
        self._update_project()
        self.statusBar().showMessage("Выполнение этапа зафиксировано в проекте")

    def _advance_guided_stage(self):
        if self.project is None or self.capture_active:
            return
        try:
            self.project.project.workflow.advance()
        except Exception as exc:
            QMessageBox.warning(self,"Переход невозможен",str(exc))
            return
        self._update_project()
        workflow=self.project.project.workflow
        self.statusBar().showMessage(
            "Последовательность завершена" if workflow.is_complete
            else f"Следующий этап: {workflow.current_stage.title}"
        )

    def _refresh_log_controls(self):
        if not hasattr(self,"log_status_label"):
            return
        controller=self.session_log_controller
        if controller.active:
            self.log_status_label.setText(f"Журнал записывается: {controller.log_path}")
            self.log_status_label.setObjectName("good")
        elif controller.status=="error":
            self.log_status_label.setText(f"Ошибка журнала: {controller.last_error}")
            self.log_status_label.setObjectName("warn")
        elif controller.status=="cancelled":
            self.log_status_label.setText("Выбор папки отменён. Журнал не создан.")
            self.log_status_label.setObjectName("muted")
        elif controller.log_path is not None:
            self.log_status_label.setText(f"Последний журнал: {controller.log_path}")
            self.log_status_label.setObjectName("muted")
        else:
            self.log_status_label.setText("Журнал не запущен. Выберите папку для сохранения JSONL.")
            self.log_status_label.setObjectName("muted")
        self.log_start_button.setEnabled(not controller.active and not self.capture_active)
        self.log_stop_button.setEnabled(controller.active and not self.capture_active)

    def _start_session_log(self):
        if self.capture_active or self.session_log_controller.active:
            return
        try:
            logger=self.session_log_controller.start_with_chooser(
                lambda: QFileDialog.getExistingDirectory(
                    self,"Выберите папку журнала измерений",""
                )
            )
            if logger is not None:
                self._attach_logger_to_project(logger)
                self.session_log_controller.event(
                    "desktop_logging_enabled",
                    project_name=None if self.project is None else self.project.project.name,
                )
        except Exception as exc:
            try:
                self._attach_logger_to_project(None)
            finally:
                try:
                    self.session_log_controller.stop(status="attachment_failed")
                except Exception:
                    pass
            QMessageBox.warning(self,"Журнал измерений",f"Не удалось запустить журнал.\n\n{type(exc).__name__}: {exc}")
        self._refresh_log_controls()
        self._update_session_preparation_button()

    def _stop_session_log(self):
        if self.capture_active or not self.session_log_controller.active:
            return
        try:
            self.session_log_controller.event("desktop_logging_disabled")
            self._attach_logger_to_project(None)
            self.session_log_controller.stop(status="user_stopped")
        except Exception as exc:
            QMessageBox.warning(self,"Журнал измерений",f"Ошибка завершения журнала: {type(exc).__name__}: {exc}")
        self._refresh_log_controls()

    def create_project(self):
        if self.capture_active:
            return
        dialog=QDialog(self)
        dialog.setWindowTitle("Новый проект Awave PhaseAlign")
        dialog.setMinimumWidth(1120)
        layout=QVBoxLayout(dialog)
        intro=QLabel("Укажите фактические акустические HPF/LPF каждого излучателя. Для отсутствующего фильтра введите OFF. Проект не будет создан с неподтверждёнными значениями.")
        intro.setWordWrap(True)
        intro.setObjectName("muted")
        layout.addWidget(intro)
        form=QFormLayout()
        name_edit=QLineEdit("Awave A10D")
        name_edit.setPlaceholderText("Название проекта")
        form.addRow("Название проекта",name_edit)
        layout.addLayout(form)
        grid=QGridLayout()
        grid.addWidget(QLabel("Физический излучатель"),0,0)
        grid.addWidget(QLabel("Акустический HPF"),0,1)
        grid.addWidget(QLabel("Акустический LPF"),0,2)
        entries=[]
        for row,label in enumerate(A10D_EMITTER_LABELS,1):
            grid.addWidget(QLabel(label),row,0)
            hpf=QLineEdit()
            lpf=QLineEdit()
            hpf.setPlaceholderText("OFF или 400; Linkwitz-Riley; 24")
            lpf.setPlaceholderText("OFF или 400; Linkwitz-Riley; 24")
            if row in (1,2):
                hpf.setText("400; Linkwitz-Riley; 24")
                lpf.setText("OFF")
            grid.addWidget(hpf,row,1)
            grid.addWidget(lpf,row,2)
            entries.append((hpf,lpf))
        layout.addLayout(grid)
        note=QLabel("Формат: частота в Hz; точное обозначение типа фильтра; крутизна в dB/oct. CH1 и CH2 предварительно заполнены согласованным HPF 400 Hz LR24; проверьте значения перед созданием.")
        note.setWordWrap(True)
        note.setObjectName("muted")
        layout.addWidget(note)

        dsp_card=SectionCard("Исходное состояние DSP A10D","Введите значения непосредственно с DSP. Пустые поля не заменяются нулями или заводскими настройками.")
        dsp_grid=QGridLayout()
        dsp_grid.addWidget(QLabel("Физический излучатель"),0,0)
        dsp_grid.addWidget(QLabel("Delay · ms"),0,1)
        dsp_grid.addWidget(QLabel("Polarity"),0,2)
        dsp_grid.addWidget(QLabel("Phase Rotation"),0,3)
        dsp_entries=[]
        for row,label in enumerate(A10D_EMITTER_LABELS,1):
            dsp_grid.addWidget(QLabel(label),row,0)
            delay=QLineEdit()
            delay.setPlaceholderText("0–15 ms · фактическое значение")
            polarity=QComboBox()
            polarity.addItem("Выберите…",None)
            polarity.addItem("0°",0)
            polarity.addItem("180°",180)
            phase=QComboBox()
            phase.addItem("Выберите…",None)
            for angle in range(0,361,6):
                phase.addItem(f"{angle}°",angle)
            dsp_grid.addWidget(delay,row,1)
            dsp_grid.addWidget(polarity,row,2)
            dsp_grid.addWidget(phase,row,3)
            dsp_entries.append((delay,polarity,phase))
        dsp_card.body.addLayout(dsp_grid)
        dsp_note=QLabel("CH7 и CH8 представлены одним физическим сабвуфером: программа запишет одинаковые Delay, Polarity и Phase Rotation для обоих выходов. Перед подтверждением сверьте значения на DSP. Программа не считывает их автоматически.")
        dsp_note.setWordWrap(True)
        dsp_note.setObjectName("muted")
        dsp_card.body.addWidget(dsp_note)
        layout.addWidget(dsp_card)

        buttons=QDialogButtonBox(QDialogButtonBox.StandardButton.Save|QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Save).setText("Создать проект")
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        if dialog.exec()!=QDialog.DialogCode.Accepted:
            return
        name=name_edit.text().strip()
        if not name:
            QMessageBox.warning(self,"Новый проект","Введите название проекта.")
            return
        try:
            values=tuple((hpf.text(),lpf.text()) for hpf,lpf in entries)
            dsp_values=tuple((delay.text(),polarity.currentData(),phase.currentData()) for delay,polarity,phase in dsp_entries)
            workflow=build_initial_workflow(values,dsp_baseline_entries=dsp_values)
        except Exception as exc:
            QMessageBox.warning(self,"Проверьте акустические кроссоверы",str(exc))
            return
        path,_=QFileDialog.getSaveFileName(
            self,"Сохранить новый проект",f"{name}.awaveproj",
            "Проекты Awave PhaseAlign (*.awaveproj)"
        )
        if not path:
            return
        if not path.lower().endswith(".awaveproj"):
            path += ".awaveproj"
        try:
            candidate=A10DProjectAutosave.create(Path(path),name=name,workflow=workflow)
        except Exception as exc:
            QMessageBox.critical(self,"Не удалось создать проект",f"{type(exc).__name__}: {exc}")
            return
        previous=self.project
        if previous is not None:
            try:
                previous.close()
            except ProjectAutosaveError as exc:
                candidate.close()
                QMessageBox.critical(self,"Сохранение текущего проекта",f"Новый проект не активирован: текущий проект не удалось сохранить.\\n\\n{exc}")
                return
        self.project=candidate
        if self.session_log_controller.active:
            try:
                self._attach_logger_to_project(self.session_log_controller._logger)
                self.session_log_controller.event("project_created",project_name=name)
            except Exception as exc:
                QMessageBox.warning(self,"Журнал измерений",f"Проект создан, но журнал не подключён: {exc}")
        self._update_project()
        self.statusBar().showMessage(f"Создан проект · {Path(path).name} · автосохранение активно")
        self.select_page(3)

    def open_project(self):
        if self.capture_active:
            return
        path,_=QFileDialog.getOpenFileName(self,"Открыть проект Awave PhaseAlign","","Проекты Awave PhaseAlign (*.awaveproj)")
        if not path: return
        try: candidate=A10DProjectAutosave.open(Path(path))
        except Exception as exc: QMessageBox.critical(self,"Не удалось открыть проект",f"Архив не загружен. Текущее состояние не изменено.\n\n{type(exc).__name__}: {exc}"); return
        previous=self.project
        if previous is not None:
            try: previous.close()
            except ProjectAutosaveError as exc:
                candidate.close(); QMessageBox.critical(self,"Сохранение текущего проекта",f"Переключение отменено: текущий проект не удалось сохранить.\n\n{exc}"); return
        self.project=candidate
        if self.session_log_controller.active:
            try:
                self._attach_logger_to_project(self.session_log_controller._logger)
                self.session_log_controller.event("project_opened",project_name=candidate.project.name)
            except Exception as exc:
                QMessageBox.warning(self,"Журнал измерений",f"Проект открыт, но журнал не подключён: {exc}")
        self._update_project(); self._refresh_session_inspector(); self.statusBar().showMessage(f"Проект открыт · {Path(path).name} · автосохранение активно")

    def save_project(self):
        if self.capture_active or self.project is None: return
        try: self.project.flush()
        except ProjectAutosaveError as exc: QMessageBox.critical(self,"Ошибка сохранения",str(exc)); self._update_project(); return
        self._update_project(); self.statusBar().showMessage("Контрольная точка сохранена")

    def _update_project(self):
        if self.project is None:
            self.path_label.setText("Проект не открыт"); self.name_label.setText("—"); self.workflow_label.setText("Состояние GuidedWorkflow не загружено")
            self.sessions_label.setText("Сохранённых сессий: 0"); self.autosave_label.setText("Автосохранение не активно"); self.save_btn.setEnabled(False)
            cards=(MetricCard("Проект","Не открыт","Откройте .awaveproj"),MetricCard("Измерения","0 / 7","Физических излучателей"),MetricCard("Этап","Ожидание","Нет загруженного проекта"))
        else:
            p=self.project.project; summary=project_summary(p); status=self.project.status
            self.path_label.setText(str(status.path)); self.name_label.setText(summary["name"])
            self.workflow_label.setText(f"Этап: {summary['current_stage']} · подтверждено {summary['confirmed_count']} из {summary['stage_count']}")
            self.sessions_label.setText(f"Сохранённых сессий: {summary['sessions']}")
            self.autosave_label.setText(("Требуется повторная запись: "+str(status.last_error)) if status.dirty else f"Автосохранение активно · контрольных точек: {status.save_count}")
            self.autosave_label.setObjectName("warn" if status.dirty else "good"); self.save_btn.setEnabled(True)
            cards=(MetricCard("Проект",str(summary["name"]),Path(status.path).name),MetricCard("Измерения",f"{summary['sessions']} / 7","Сохранённых сессий"),MetricCard("Этап",str(summary["current_stage"]),f"{summary['confirmed_count']} / {summary['stage_count']} подтверждено"))
        while self.metrics.count():
            item=self.metrics.takeAt(0)
            if item.widget(): item.widget().deleteLater()
        for card in cards: self.metrics.addWidget(card,1)
        self._refresh_session_inspector()
        self._refresh_guided_stage()
        self._refresh_log_controls()

    def closeEvent(self,event):
        if self.capture_active:
            if self.capture_task is not None:
                self.capture_task.cancel_event.set()
            self.statusBar().showMessage("Дождитесь безопасного завершения захвата перед закрытием")
            event.ignore()
            return
        if self.project is not None:
            try: self.project.close()
            except ProjectAutosaveError as exc:
                choice=QMessageBox.warning(self,"Не удалось сохранить проект",f"Последняя контрольная точка не записана:\n{exc}\n\nЗакрыть приложение без подтверждённого сохранения?",QMessageBox.StandardButton.Close|QMessageBox.StandardButton.Cancel,QMessageBox.StandardButton.Cancel)
                if choice!=QMessageBox.StandardButton.Close: event.ignore(); return
        if self.session_log_controller.active:
            try:
                self.session_log_controller.event("desktop_application_closed")
                self._attach_logger_to_project(None)
                self.session_log_controller.stop(status="application_closed")
            except Exception as exc:
                QMessageBox.warning(self,"Журнал измерений",f"Не удалось корректно завершить журнал: {exc}")
        event.accept()


def run():
    app=QApplication.instance() or QApplication([]); app.setApplicationName("Awave PhaseAlign"); app.setOrganizationName("Awave")
    app.setStyle("Fusion"); window=MainWindow(); window.show(); return app.exec()
