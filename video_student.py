"""Чтение видео и анализ движения. Здесь нет обучения или разметки игроков."""
import cv2
import numpy as np
from pathlib import Path

def read_frames(path, stride=2, width=640, max_frames=None):
    """Последовательно читать видео, не загружая его целиком в память.

    Аргументы:
        path (str | Path): путь к видео.
        stride (int): выдавать каждый stride-й исходный кадр, начиная с 0.
        width (int): ширина результата; высоту менять пропорционально.
        max_frames (int | None): предел числа выданных кадров.

    Генерирует:
        dict: frame — исходный номер; time_s = frame / исходный FPS;
            image — уменьшенный BGR-кадр uint8 [H, W, 3].

    Используйте cv2.VideoCapture. Для недоступного видео и неположительных
    параметров вызывайте ValueError. Освобождайте видео в finally, в том
    числе если вызывающий код завершил генератор через close().
    """
    path = Path(path)
    if not path.exists():
        raise ValueError(f'Видео не найдено: {path}')
    if stride <= 0 or width <= 0:
        raise ValueError('stride и width должны быть положительными')
    
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f'Не удалось открыть видео: {path}')
    
    try:
        original_fps = cap.get(cv2.CAP_PROP_FPS)
        if original_fps <= 0:
            raise ValueError('Некорректный FPS видео')
        
        frame_idx = 0
        emitted = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            if frame_idx % stride == 0:
                # Пропорциональное изменение высоты
                h, w = frame.shape[:2]
                new_h = int(h * width / w)
                resized = cv2.resize(frame, (width, new_h))
                
                yield {
                    'frame': frame_idx,
                    'time_s': frame_idx / original_fps,
                    'image': resized
                }
                
                emitted += 1
                if max_frames is not None and emitted >= max_frames:
                    break
            
            frame_idx += 1
    finally:
        cap.release()


def motion_mask(previous, current, threshold=25, min_area=25):
    """Выделить изменившиеся пиксели между двумя кадрами.

    Аргументы:
        previous, current (np.ndarray): BGR-кадры одинаковой формы.
        threshold (int): порог абсолютной разности яркости, от 0 до 255.
        min_area (int): минимальная площадь связной области в пикселях.

    Возвращает:
        np.ndarray: маска uint8 [H, W] со значениями 0 и 255.

    Переведите кадры в grayscale, примените absdiff и порог > threshold.
    Удалите области с площадью < min_area (связность 8). Кадры не меняйте.
    """
    if previous.shape != current.shape:
        raise ValueError('Кадры должны иметь одинаковую форму')
    
    # Перевод в grayscale
    prev_gray = cv2.cvtColor(previous, cv2.COLOR_BGR2GRAY)
    curr_gray = cv2.cvtColor(current, cv2.COLOR_BGR2GRAY)
    
    # Абсолютная разность и порог
    diff = cv2.absdiff(prev_gray, curr_gray)
    mask = (diff > threshold).astype(np.uint8) * 255
    
    # Удаление мелких областей
    if min_area > 0:
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        for i in range(1, num_labels):  # Пропускаем фон (label=0)
            if stats[i, cv2.CC_STAT_AREA] < min_area:
                mask[labels == i] = 0
    
    return mask


def dense_flow(previous, current):
    """Рассчитать плотный оптический поток между двумя кадрами.

    Аргументы:
        previous, current (np.ndarray): BGR-кадры одинаковой формы.

    Возвращает:
        np.ndarray: float32 [H, W, 2], смещение dx, dy в пикселях за шаг.

    Используйте cv2.calcOpticalFlowFarneback по grayscale. Параметры можно
    выбрать самостоятельно; единица результата — не метры в секунду.
    """
    if previous.shape != current.shape:
        raise ValueError('Кадры должны иметь одинаковую форму')
    
    prev_gray = cv2.cvtColor(previous, cv2.COLOR_BGR2GRAY)
    curr_gray = cv2.cvtColor(current, cv2.COLOR_BGR2GRAY)
    
    # Параметры Farneback (можно подстроить)
    flow = cv2.calcOpticalFlowFarneback(
        prev_gray, curr_gray,
        None,
        pyr_scale=0.5,
        levels=3,
        winsize=15,
        iterations=3,
        poly_n=5,
        poly_sigma=1.2,
        flags=0
    )
    
    return flow.astype(np.float32)


def summarize_motion(mask, flow, delta_s):
    """Перевести смещения в скорость и кратко описать движение кадра.

    Аргументы:
        mask (np.ndarray): маска [H, W], ненулевые пиксели считаются движущимися.
        flow (np.ndarray): смещения [H, W, 2] в пикселях за шаг.
        delta_s (float): положительное время между кадрами, в секундах.

    Возвращает:
        dict: moving_fraction — доля ненулевой маски; median_speed_px_s —
            медиана нормы flow / delta_s только по ненулевой маске.
            Если маска пуста, оба значения равны 0.

    При неверных формах, NaN/Inf или неположительном delta_s — ValueError.
    """
    if delta_s <= 0:
        raise ValueError('delta_s должен быть положительным')
    if mask.ndim != 2:
        raise ValueError('mask должен быть двумерным')
    if flow.ndim != 3 or flow.shape[2] != 2:
        raise ValueError('flow должен иметь форму [H, W, 2]')
    if mask.shape != flow.shape[:2]:
        raise ValueError('mask и flow должны иметь одинаковые H, W')
    if np.any(np.isnan(flow)) or np.any(np.isinf(flow)):
        raise ValueError('flow содержит NaN или Inf')
    
    # Доля движущихся пикселей
    moving_pixels = np.count_nonzero(mask)
    total_pixels = mask.size
    moving_fraction = moving_pixels / total_pixels if total_pixels > 0 else 0.0
    
    # Медианная скорость только по движущимся пикселям
    if moving_pixels == 0:
        median_speed_px_s = 0.0
    else:
        moving_mask = mask > 0
        flow_moving = flow[moving_mask]
        
        # Норма векторов потока
        speeds = np.linalg.norm(flow_moving, axis=1)
        
        # Проверка на NaN/Inf в скоростях
        valid_speeds = speeds[~np.isnan(speeds) & ~np.isinf(speeds)]
        
        if len(valid_speeds) == 0:
            median_speed_px_s = 0.0
        else:
            # Перевод в пиксели/секунду
            median_speed_px_s = float(np.median(valid_speeds) / delta_s)
    
    return {
        'moving_fraction': float(moving_fraction),
        'median_speed_px_s': float(median_speed_px_s)
    }
