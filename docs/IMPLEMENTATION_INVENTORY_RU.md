# Инвентаризация Awave PhaseAlign

Дата: 2026-12-09  
Ветка: feature/microphone-arrival-delay-integration  
Назначение текущей версии: оптимизация по готовым измерениям REW.

## Продуктовый контракт

- REW — единственный источник акустических измерений.
- PhaseAlign не записывает звук, не генерирует измерительные сигналы и не калибрует микрофон в текущем workflow.
- Вход оптимизатора — готовые REW измерения с комплексной информацией magnitude/phase.
- Выход — математические рекомендации по delay, polarity и Phase Rotation Awave A10D.
- DSP изменяется пользователем вручную.
- Не менять crossover, EQ, target curves и уровни.
- Рекомендованные параметры не подменяют фактический подтверждённый DSP baseline.

## Карта существующих частей

| Подсистема | Фактическое состояние | Файлы / комментарий |
|---|---|---|
| A10D emitter map | Модель семи физических излучателей и восьми выходов | a10d_dsp_state.py, global_optimizer.py |
| REW FRD/TXT exchange | Парсер и конвертация complex response существуют | rew_exchange.py; проверить варианты экспорта |
| REW seven-emitter adapter | Core adapter существует; требует phase, общую сетку, подтверждение общего timing reference, scale и DSP baseline. Передаёт текущие Delay в solver, композирует фазовые поправки с абсолютными Polarity/Phase Rotation и сохраняет DSP/context fingerprints в результате | rew_system_optimizer.py |
| Global optimizer | Системный математический solver существует; физическая и численная корректность подлежат отдельному аудиту | global_optimizer.py |
| Session-based optimizer | Старый путь через MeasurementSession и summation context; зависит от legacy capture domain | system_session_optimizer.py |
| DSP baseline | Типизированное состояние A10D и fingerprint; confirmation — пользовательское, не аппаратный read-back | a10d_dsp_state.py |
| GUI | MainWindow всё ещё содержит audio device selection, capture tasks, level calibration и legacy workflow; REW import/view пока не образует полного системного wizard | ui/main_window.py |
| Project persistence | Архив проекта/сессии и autosave существуют; требуется интеграция REW-native measurement model | project_archive.py, session_archive.py, project_autosave.py |
| Windows CI | pytest 3.10/3.11/3.12 и Qt smoke на Windows runners | .github/workflows/tests.yml |
| Legacy signal generation | Сохранённый исследовательский код, не часть текущего продукта | excitation.py, signal_protocol.py |
| Legacy audio capture | Сохранённый исследовательский код, не часть текущего продукта | audio_backend.py, wasapi_backend.py, capture_pipeline.py |
| Legacy calibration/quality | Сохранённые модули микрофонной/уровневой калибровки, SNR, IR и repeatability | microphone_calibration.py, level_calibration.py, quality.py, quality_gate.py, session.py |
| Legacy workflow/archive | Исторические guided measurement sessions, capture logs и архивы | guided_workflow.py, group_session.py, session_archive.py, project_archive.py |

## Текущие пробелы — блокируют завершение REW-only продукта

1. **REW core adapter не подключён к GUI.** Он не запускается из основного пользовательского workflow.
2. **Нет законченного мастера назначения измерений.** Нужно связать семь физических излучателей, файлы и повторы, сохранив CH2 как правый CDT reference.
3. **Нет завершённой модели общего контекста REW.** Нужна воспроизводимая фиксация timing reference, DSP baseline, уровня/масштаба, routing и условий экспорта.
4. **Нет end-to-end REW project persistence.** Текущие session/project archive были спроектированы вокруг старой measurement session модели.
5. **Основной GUI пока не REW-only.** Существующие audio-device и capture actions должны быть отключены из текущего пути; legacy implementation сохраняется отдельно.
6. **Математический аудит не завершён.** Отдельно проверить знак delay, common offset, дискретность фазовых состояний, polarity, overlap и чувствительность к входным ошибкам.
7. **Неопределённость пока описана ограниченно.** Не выдавать фазовую повторяемость за coherence; не изобретать coherence, SPL calibration или аппаратную верификацию.

## Что сохранено для возможного будущего расширения

Следующие модули и их тесты не удалять в рамках REW-only миграции:
- генерация marker/sweep и протокол;
- PortAudio/WASAPI backend и stream monitoring;
- clock drift estimation/resampling;
- sweep deconvolution, IR и собственный FRF pipeline;
- microphone/level calibration;
- capture quality, SNR, repeatability и линейность;
- measurement sessions, guided workflow и связанные архивы/логи.

Сохранение не означает включение этих функций в текущий продукт. До отдельного решения пользователя они остаются изолированным legacy/research code. Не допускать зависимости REW-only workflow от этих модулей.

## Проверки и ограничения

- CI workflow настроен только на Windows runners, Python 3.10/3.11/3.12.
- После последних изменений выполняются/перезапускаются Windows CI runs на последовательных PR commits; промежуточные runs отменялись из-за последующих push. Итоговый полный прогон по финальному HEAD пакета 2 ещё не завершён.
- Аппаратная проверка в автомобиле и фактическая передаточная функция Phase Rotation A10D не подтверждены.
- Installer/EXE не создавался в рамках текущего пакета.
