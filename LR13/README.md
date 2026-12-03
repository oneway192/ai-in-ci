# ЛР №13. Оценка изображений с помощью FID

**Вариант 7** — набор «диск и прямоугольник» (`disc_rect`). Для той же модели `base_3000` меняется число реальных и сгенерированных изображений с 500 до 2000 на каждой стороне. Фиксированы Inception pool3, предобработка bilinear, обучающий пул реальных сцен и seed подвыборок 101–105.

[Отчёт PDF](reports/report.pdf) · [Ноутбук с результатами](lab13.ipynb) · [Сверка по методичке](reports/journal.md#сверка-с-планом-методички) · [Вопросы к защите](reports/defense.md).

[Методичка, с. 16–17](artifacts/engee_reference/methodology.pdf) · [Настройки](configs/run_config.json) · [Контрольная сводка преподавателя](artifacts/engee_reference/results_30_summary.txt).

## Как повторить

Нужны Python 3.11, PyTorch и TorchVision для CPU, NumPy, Pillow, Matplotlib и библиотека [pytorch-fid 0.3.0](https://pypi.org/project/pytorch-fid/0.3.0/). При первом запуске загружаются веса Inception для FID.

Из корневого каталога репозитория:

```sh
python -m pip install pytorch-fid==0.3.0 matplotlib
python LR13/src/lab13_experiment.py --phase prepare
python LR13/src/lab13_experiment.py --phase calculate
python LR13/src/lab13_experiment.py --phase calculate --repeat --out LR13/scratch/repeat
```

Подготовка сохраняет пулы изображений и признаков в `LR13/scratch/pools`. Расчёт сохраняет метрики по подвыборкам, кривую FID, контрольные проверки, листы образцов и паспорт в `LR13/scratch/run`. Повтор берёт тот же набор признаков и пишет результаты в новый каталог. Ноутбук по умолчанию показывает сохранённые результаты Engee и открывается из корня репозитория или папки `LR13`.

## Результаты

В Engee на CPU FID снизился с 231,890 до 229,397 (Δ −2,493, −1,08 %). Модуль разности ниже 2s_A ≈ 2,801 и допуска 20 %. Сдвиг FID∞ меньше, KID изменился в пределах разброса. Все десять повторных расчётов дали те же три метрики качества по каждому seed и режиму. Абсолютные средние вышли за контрольные интервалы преподавателя, направления сдвигов и классификация метрик качества по 2s_A совпали.

| Материал | Где находится |
| --- | --- |
| Код и параметры | [src/](src/) · [конфигурация](configs/run_config.json) · [ноутбук с результатами](lab13.ipynb) |
| Метрики и диагностика | [По seed](artifacts/per_seed_metrics.csv) · [сводка](artifacts/metrics.json) · [график FID](artifacts/fid_curve.png) · [проверка смещения](artifacts/gaussian_check.json) |
| Визуальное сравнение | [Реальные сцены](artifacts/real_samples.png) · [образцы GAN](artifacts/generated_samples.png) · [наблюдения](artifacts/visual_check.json) |
| Паспорт и повтор | [Паспорт](artifacts/passport.json) · [сверка](artifacts/repeat_session/repeat_check.json) · [ZIP обоих расчётов](artifacts/lr13_engee_results.zip) |
| Отчёт и защита | [PDF](reports/report.pdf) · [DOCX](reports/report.docx) · [Markdown](reports/report.md) · [журнал](reports/journal.md) · [среда](reports/environment.txt) · [вопросы](reports/defense.md) |

В рабочей папке Engee `/user/ai-in-ci/LR13/` пулы хранятся в `work/gen13_disc_rect.npz` и `work/feat13_disc_rect.npz`, веса Inception — в `torch_cache/hub/checkpoints/`. Архив для сдачи содержит численные результаты обоих расчётов. Чтобы восстановить пулы и скачать веса, запустите этап `--phase prepare`. Контрольные суммы исходного прогона записаны в паспорте.
