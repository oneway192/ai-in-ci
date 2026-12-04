# ЛР №14. Перенос художественного стиля

**Вариант 7** — обложка подкаста о городской среде (бриф 2 ЛР5) и «Композиция VII» Кандинского. Единственное изменение между A и B — отношение веса содержания к весу стиля, α/β = 0,01 → 0,001.

[Отчёт PDF](reports/report.pdf) · [Журнал и сверка с методичкой](reports/journal.md) · [Вопросы к защите](reports/defense.md).

## Как повторить

В каталоге `LR14` в Engee на CPU доступны Python 3.11, PyTorch 2.4.1, TorchVision 0.19.1, NumPy и Pillow. Первый запуск загрузит веса VGG19 IMAGENET1K_V1. Включённые в комплект входные изображения обеспечивают повтор на той же паре. Каждая фаза записывает параметры, измерения и хэши в отдельный JSON. Используйте свежий каталог результатов при полном перезапуске.

```sh
export TORCH_HOME="$PWD/torch_cache"
python3 -u src/experiment14.py pair --inputs artifacts/inputs
python3 -u src/experiment14.py repeat --inputs artifacts/inputs
python3 -u src/experiment14.py threads --inputs artifacts/inputs
```

Чтобы заново получить обложку и картину, запустите `HF_HOME="$PWD/hf_cache" LAB_THREADS=3 python3 -u src/engee_prepare.py`. Для подготовки использовались Diffusers 0.32.2 и Transformers 4.57.6. Новые входы хранятся в `inputs/`. Для эксперимента на них опустите `--inputs`. [Среда](reports/environment.txt) · [Реестр источников](reports/sources.md).

| Материал | Где находится |
| --- | --- |
| Методичка и контроль | [Методичка, с. 20–21 и 67–68](artifacts/engee_reference/methodology.pdf) · [сводка, строка 7](artifacts/engee_reference/summary14.txt) · [журнал преподавателя](artifacts/engee_reference/engee_run_log.md) |
| Сценарии и параметры | [Учебные файлы и сценарии варианта](src/) · [протокол A/B](configs/protocol.json) |
| Собственный расчёт | [Входы](artifacts/inputs/) · [лист A/B](artifacts/run/comparison.png) · [метрики и контроль](artifacts/comparison_metrics.csv) · [паспорт](artifacts/run/pair.json) |
| Повтор и потоки | [Повтор A](artifacts/run/repeat.json) · [A на одном потоке](artifacts/run/threads.json) · [сверка пикселей](artifacts/repeat_check.json) |
| Отчёт | [PDF](reports/report.pdf) · [DOCX](reports/report.docx) · [Markdown](reports/report.md) |

## Результат

В Engee снижение α/β уменьшило style_dist с 0,3759 до 0,2719 (Δ −0,1040) и SSIM с 0,6587 до 0,6119 (Δ −0,0468). Content_dist вырос на 0,2848. Эти три изменения превысили допуски, а color_dist и время остались в пределах допусков. Повтор A с тремя потоками дал тот же SHA-256. При одном потоке хэш изменился.
