# Table Detector
Небольшой CV-проект по определению загруженности столика

## Установка и запуск
Потребуется пакетный менеджер [uv](https://docs.astral.sh/uv/getting-started/installation/).
После установки uv нужно скопировать к себе репозиторий, и выполнить синхронизацию
```
uv sync --frozen
```

После синхронизации можно запустить распознавание видео:
1) Через uv run:
```
uv run main.py --video "video.mp4"
```
2) Напрямую через Python
После активации виртуального окружения ввести:
```
python main.py --video "video.mp4"
```
Рекомендую первый вариант, так как uv автоматически управляет виртуальным окружением

## CLI
В приложении присутствует CLI, созданный при помощи утилиты [Typer](https://typer.tiangolo.com/)

Для вызова подсказки можно ввести ```uv run main.py --help```
```

 Usage: main.py [OPTIONS]

 Команда для запуска распознавания видео и генерации статистики по распознаванию

 Args:
 video_file_path (str): Путь до видеофайла для распознавания
 output_video (str): Названия файла для обработанного видео
 output_analytics (str): Название Excel-файла для сохранения статистики по распознаванию видео
 yolo_model (Literal['yolov8n.pt', 'yolo11n.pt', 'yolo26n.pt']): Опция для выбора версии модели Ultralytics YOLO,
 модели можнот посмотреть в официальной документации: https://docs.ultralytics.com/models/
 min_stable_fps (int): Минимальное количество кадров, которые должно длиться событие, чтобы оно было засчитано в
 статистику

╭─ Options ────────────────────────────────────────────────────────────────────────────────────────────────────────────╮
│ *  --video                     TEXT                                Путь до видеофайла для распознавания [required]   │
│    --output-video              TEXT                                Название файла для обработанного видео            │
│                                                                    [default: output.mp4]                             │
│    --output-analytics          TEXT                                Название Excel-файла для статистики               │
│                                                                    [default: analytics.xlsx]                         │
│    --yolo-model                [yolov8n.pt|yolo11n.pt|yolo26n.pt]  Версия модели YOLO [default: yolo26n.pt]          │
│    --min-stable-fps            INTEGER                             Минимальное количество кадров, которые должно     │
│                                                                    длиться событие, чтобы оно было засчитано в       │
│                                                                    статистику                                        │
│                                                                    [default: 6]                                      │
│    --install-completion                                            Install completion for the current shell.         │
│    --show-completion                                               Show completion for the current shell, to copy it │
│                                                                    or customize the installation.                    │
│    --help                                                          Show this message and exit.                       │
╰──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────╯
```

С помощью CLI можно передать аргумент по количеству "стабильных кадров" для событий, чтобы предотвратить "дребезг" (Ложные срабатывания нейронки), а также выбрать модель YOLO.