# ЛР №12. Устойчивость обучения GAN

**Вариант 7** — синтетические сцены `disc`, сильный дискриминатор. Скорость D в десять раз выше скорости G. В режиме A цель D для реальных сцен равна 1,0, в B — 0,9. Данные, 1000 шагов, пакет 64 и пять seed совпадают.

В Engee CPU выполнены демо и все десять обучений варианта 7. Разрыв оценок D подтвердил его доминирование в A. Средний охват изменился с 0,655 до 0,593. Модуль разности 0,062 меньше допуска 0,10 и порога 2s_A ≈ 0,112. Эффект сглаживания по охвату не обнаружен при пяти seed. Все шесть средних по метрикам качества находятся в контрольных интервалах Engee. Повтор в новом процессе Python дал те же значения всех трёх метрик по каждому seed и режиму. [Сводка](artifacts/metrics.json) · [Сверка повтора](artifacts/repeat_session/repeat_check.json).

## Как повторить

1. Подготовить Python с PyTorch, NumPy, Pillow и Matplotlib. Основной прогон выполнен в Engee 26.11.2-H1, Python 3.11.11, PyTorch 2.4.1+cpu и четыре потока PyTorch. [Паспорт](artifacts/passport.json).
2. Из родительского каталога папки LR12 выполнить демо и основной вариант. Для независимого повтора запустить вариант 7 отдельным процессом с новым каталогом. Одинаковый каталог продолжает незавершённый расчёт при совпадении конфигурации и среды.

   ```sh
   python LR12/src/lab12_experiment.py --phase demo
   python LR12/src/lab12_experiment.py --phase variant
   python LR12/src/lab12_experiment.py --phase variant --out LR12/scratch/repeat_check
   ```

3. Открыть [lab12.ipynb](lab12.ipynb), чтобы увидеть сохранённые таблицы и листы Engee. Ноутбук по умолчанию читает архив основного прогона. Для собственного запуска в Jupyter или Colab CPU поместить рядом папку LR12, задать её в `LAB_ROOT` при необходимости и включить `RUN_TRAINING`.

| Материал | Где находится |
| --- | --- |
| Методика и контроль | [Методичка, с. 23–24 и 56–57](artifacts/engee_reference/methodology.pdf), [контрольная сводка](artifacts/engee_reference/results_30_summary.txt), [журнал преподавателя](artifacts/engee_reference/engee_run_log.md) |
| Исходники и настройки | [src/](src/), [configs/run_config.json](configs/run_config.json) |
| Гипотеза, допуски и аудит методики | [Журнал](reports/journal.md) |
| Результаты по seed и контрольным шагам | [По seed](artifacts/per_seed_metrics.csv), [снимки](artifacts/checkpoint_metrics.csv), [сверка с контрольной серией](artifacts/engee_comparison.json) |
| Визуальная диагностика | [График D и потерь](artifacts/training_curves.png), [динамика образцов](artifacts/training_progress.png), [32 образца A и B](artifacts/comparison.png), [визуальная проверка](artifacts/visual_check.json) |
| Прогоны | [Полный ZIP основного прогона](artifacts/lr12_engee_run.zip), [CSV повтора](artifacts/repeat_session/per_seed_metrics.csv), [паспорт повтора](artifacts/repeat_session/passport.json), [сверка](artifacts/repeat_session/repeat_check.json) |
| Отчёт и защита | [PDF](reports/report.pdf), [DOCX](reports/report.docx), [Markdown](reports/report.md), [среда](reports/environment.txt), [вопросы](reports/defense.md) |

Полный ZIP повтора сохранён в Engee по пути `/user/ai-in-ci/LR12/lr12_engee_repeat.zip`. Локальные CSV и паспорт совпадают с исходными файлами Engee по SHA-256.
