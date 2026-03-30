import os
from dataclasses import dataclass
from enum import StrEnum
from typing import Literal, Self

import cv2
import pandas as pd
from rich import print
from tqdm import tqdm
from typer import Option, Typer
from ultralytics import YOLO

CV2_WINDOW_NAME = "Select ROI"  # Название окна для cv2

app = Typer()


@dataclass(frozen=True, slots=True)
class ROITableCoordinates:
    """
    Координаты столика для дальнейшего распознавания

    Attributes:
        x (int): Координаты по оси X
        y (int): Координаты по оси Y
        h (int): Высота кадра
        w (int): Ширина кадра
    """

    x: int
    y: int
    h: int
    w: int

    @property
    def table_area(self) -> int:
        return (self.w - self.x) * (self.h - self.y)


@dataclass(frozen=True, slots=True)
class BoxCoordinates:
    """
    Координаты распознанной области

    Attributes:
        x1 (int): Координата x1
        x2 (int): Координата x2
        y1 (int): Координата y1
        y2 (int): Координата y2
    """

    x1: int
    x2: int
    y1: int
    y2: int

    @property
    def person_area(self) -> int:
        """
        Вычисляет площадь распознанного человека на изображении для вычисления площади пересечения

        Returns:
            int: Площадь распознанного человека
        """
        return (self.x2 - self.x1) * (self.y2 - self.y1)


@dataclass
class IntersectionCoordinates:
    """
    Координаты для вычисления процента пересечения, чтобы исключить ложные срабатывания распознавания

    Attributes:
        inter_x1 (int): Координата x1 в пересечении
        inter_x2 (int): Координата x2 в пересечении
        inter_y1 (int): Координата y1 в пересечении
        inter_y2 (int): Координата y2 в пересечении
        inter_area (int): Вычисленная площадь пересечения
    """

    inter_x1: int
    inter_y1: int
    inter_x2: int
    inter_y2: int

    @property
    def inter_area(self) -> int:
        return (self.inter_x2 - self.inter_x1) * (self.inter_y2 - self.inter_y1)

    @classmethod
    def from_box_coordinates(
        cls, box_coords: BoxCoordinates, table_cords: ROITableCoordinates
    ) -> Self:
        table_x2 = table_cords.x + table_cords.w
        table_y2 = table_cords.y + table_cords.h
        return cls(
            inter_x1=max(box_coords.x1, table_cords.x),
            inter_y1=max(box_coords.y1, table_cords.y),
            inter_x2=min(box_coords.x2, table_x2),
            inter_y2=min(box_coords.y2, table_y2),
        )


class TableState(StrEnum):
    """
    Состояния столика

    Attributes:
        EMPTY: Столик пустой
        OCCUPIED: Столик занят
    """

    EMPTY = "Пустой"
    OCCUPIED = "Занят"


@dataclass(frozen=True, slots=True)
class TableEvent:
    """
    Запись о событии связанного с выбранным столиком

    Attributes:
        timestamp (float): Временная отметка события
        previous_state (TableState): Предыдущее состояние столика
        current_state (TableState): На какое состояние сменился столик
    """

    timestamp: float
    previous_state: TableState
    current_state: TableState


def select_table_roi(video: cv2.VideoCapture) -> ROITableCoordinates:
    """
    Открывает окно для выбора ROI-координатов столика и возвращает координаты для дальнейшей работы с распознаванием объектов

    Args:
        video (str): Открытый через OpenCV видеофайл

    Returns:
        `ROITableCoordinates`: Координаты необходимого столика

    Raises:
        RuntimeError: Если не удалось считать первый кадр видео
    """

    ret, frame = video.read()
    if not ret:
        raise RuntimeError("Не удалось считать первый кадр видео")

    roi = cv2.selectROI(CV2_WINDOW_NAME, frame, showCrosshair=True, fromCenter=False)
    cv2.destroyWindow(CV2_WINDOW_NAME)

    x, y, w, h = roi
    return ROITableCoordinates(x=x, y=y, h=h, w=w)


def process_video(
    video_file_path: str,
    output_video: str = "output.mp4",
    output_dataframe: str = "results.xlsx",
    yolo_model: Literal["yolov8n.pt", "yolo11n.pt", "yolo26n.pt"] = "yolo26n.pt",
    min_stable_count: int = 6,
):
    """
    Обрабатывает кадры на видео с использованием YOLOv8, и сохраняет видео с распознанными объектами, а также аналитику по каждому столику

    Args:
        video_file_path (str): Путь до видеофайла
        output_video (str): Название для видеофайла с распознанными объектами
        output_dataframe (str): Название для выходного файла с аналитикой
        yolo_model (Literal['yolov8n.pt', 'yolo11n.pt', 'yolo26n.pt']): Опция для выбора версии модели Ultralytics YOLO, модели можнот посмотреть в официальной документации: https://docs.ultralytics.com/models/
        min_stable_fps (int): Минимальное кол-во кадров, которое должно длиться событие, чтобы оно было засчитано в статистике
    Raises:
        FileNotFoundError: Если переданный путь до файла с исходным видео не существует
    """
    if not os.path.isfile(video_file_path):
        raise FileNotFoundError()
    cap = cv2.VideoCapture(video_file_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Подготовка координат и данных для создания итогового видео
    cords = select_table_roi(cap)
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")  # type: ignore
    output = cv2.VideoWriter(output_video, int(fourcc), fps, (width, height))

    yolo = YOLO(yolo_model)  # Модель можно кастомизировать в параметрах CLI

    prev_state: TableState | None = None
    last_detected: TableState | None = None
    events: list[TableEvent] = []
    frame_idx = 0  # Номер текущего кадра для подсчета timestamp'ов
    stable_counter = 0

    print("[italic blue] Обработка видео начата [/italic blue]")

    if total_frames > 0:
        pbar = tqdm(
            total=total_frames, desc="Обработка видео", unit="кадр"
        )  # Для красивого вывода в консоли
    else:
        pbar = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if pbar:
            pbar.update(1)

        results = yolo(
            frame, classes=[0], conf=0.2, verbose=False
        )  # classes[0] - это распознавание людей, можно посмотреть в документации Ultralytics - https://docs.ultralytics.com/tasks/segment/
        occupied = False
        for entry in results:
            boxes = entry.boxes.xyxy.cpu().numpy()
            for x1, y1, x2, y2 in boxes:
                box_cords = BoxCoordinates(int(x1), int(y1), int(x2), int(y2))
                cx = (box_cords.x1 + box_cords.x2) // 2
                cy = (box_cords.y1 + box_cords.y2) // 2

                if (cords.x <= cx <= cords.x + cords.w) and (
                    cords.y <= cy <= cords.y + cords.h
                ):
                    occupied = True
                    break

            if occupied:
                break

        current_detected = TableState.OCCUPIED if occupied else TableState.EMPTY
        if current_detected == last_detected:
            stable_counter += 1
        else:
            stable_counter = 1
            last_detected = current_detected

        current_state = (
            last_detected if stable_counter >= min_stable_count else prev_state
        )
        if current_state is None:
            current_state = current_detected
        if (prev_state is not None) and current_state != prev_state:
            timestamp = frame_idx / fps
            events.append(
                TableEvent(
                    timestamp=timestamp,
                    previous_state=prev_state,
                    current_state=current_state,
                )
            )
            print(f"\n{timestamp:.2f} сек: {prev_state} -> {current_state}")

        prev_state = current_state

        # Окраска столика в красный или зеленый цвет в зависимости от того, занят он или нет
        color = (0, 255, 0) if current_state == TableState.EMPTY else (0, 0, 255)
        cv2.rectangle(
            frame,
            (cords.x, cords.y),
            (cords.x + cords.w, cords.y + cords.h),
            color,
            2,
        )
        cv2.putText(
            frame,
            current_state,
            (cords.x, cords.y - 10),
            cv2.FONT_HERSHEY_COMPLEX,
            0.5,
            color,
            2,
        )

        output.write(frame)

        frame_idx += 1

    # Очистка ресурсов
    if pbar:
        pbar.close()

    cap.release()
    output.release()
    cv2.destroyAllWindows()

    # Блок вычисления аналитики
    if not events:
        print(
            "[bold yellow] Не найдено событий на видео, невозможно составить статистику [/bold yellow]"
        )
        return

    df = pd.DataFrame(
        [
            {
                "timestamp": e.timestamp,
                "previous_state": e.previous_state,
                "current_state": e.current_state,
            }
            for e in events
        ]
    )

    # Считаем кол-во событий, где столик становится пустым или наоборот возле него появляется клиент
    empties = df[df["previous_state"] == TableState.OCCUPIED.value]
    occupations = df[df["previous_state"] == TableState.EMPTY.value]

    wait_times = []
    for _, empty_row in empties.iterrows():
        empty_time = empty_row["timestamp"]
        next_occ = occupations[occupations["timestamp"] > empty_time]
        if not next_occ.empty:
            occ_time = next_occ.iloc[0]["timestamp"]
            wait_times.append(occ_time - empty_time)

    if wait_times:
        avg_wait = sum(wait_times) / len(wait_times)
        print(
            f"[italic green] Среднее время между уходом гостя из-за столика и приходом нового составило {avg_wait:.2f} секунд"
        )
    else:
        print(
            "[italic red] Не удалось составить статистику из-за отсутствия на видео событий [/italic red]"
        )

    df.to_excel(output_dataframe, index=False)
    print(
        f"[bold green] Статистика по видео успешно сохранена в {output_dataframe} [/bold green]"
    )


@app.command()
def run_pipeline(
    video_file_path: str = Option(
        ..., "--video", help="Путь до видеофайла для распознавания"
    ),
    output_video: str = Option(
        "output.mp4", "--output-video", help="Название файла для обработанного видео"
    ),
    output_analytics: str = Option(
        "analytics.xlsx",
        "--output-analytics",
        help="Название Excel-файла для статистики",
    ),
    yolo_model: Literal["yolov8n.pt", "yolo11n.pt", "yolo26n.pt"] = Option(
        "yolo26n.pt", "--yolo-model", help="Версия модели YOLO"
    ),
    min_stable_fps: int = Option(
        6,
        "--min-stable-fps",
        help="Минимальное количество кадров, которые должно длиться событие, чтобы оно было засчитано в статистику",
    ),
) -> None:
    """
    Команда для запуска распознавания видео и генерации статистики по распознаванию

    Args:
        video_file_path (str): Путь до видеофайла для распознавания
        output_video (str): Названия файла для обработанного видео
        output_analytics (str): Название Excel-файла для сохранения статистики по распознаванию видео
        yolo_model (Literal['yolov8n.pt', 'yolo11n.pt', 'yolo26n.pt']): Опция для выбора версии модели Ultralytics YOLO, модели можнот посмотреть в официальной документации: https://docs.ultralytics.com/models/
        min_stable_fps (int): Минимальное количество кадров, которые должно длиться событие, чтобы оно было засчитано в статистику
    """
    if ".xlsx" not in output_analytics:
        print(
            f"[bold red] Предоставлено неверное название для файла статистики: {output_analytics}, требуется файл с расширением .xlsx [/bold red]"
        )
        return
    try:
        process_video(
            video_file_path,
            output_video,
            output_dataframe=output_analytics,
            yolo_model=yolo_model,
            min_stable_count=min_stable_fps,
        )
    except RuntimeError:
        print(
            "[italic red] Произошла ошибка при считывании первого кадра видео! Перепроверьте целостность файла и попробуйте заново [/italic red]"
        )

    except FileNotFoundError:
        print(f"[bold red] Файл {video_file_path} не найден! [/bold red]")


if __name__ == "__main__":
    app()