"""Часть 2: сравните признаки внешности и подключите DeepSORT.

Реализуйте три функции. Загрузка данных, метрики и видео уже готовы.
После базового запуска исследуйте ошибки и проверьте своё улучшение.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment
import math
from deep_sort_realtime.deepsort_tracker import DeepSort

def cosine_distances(queries, gallery):
    """Вычислить косинусные расстояния между запросами и образцами.

    Аргументы:
        queries (np.ndarray): признаки запросов [Q, D].
        gallery (np.ndarray): признаки известных образцов [G, D].

    Возвращает:
        np.ndarray: расстояния [Q, G] от 0 до 2; меньше — больше сходство.

    Нормализуйте векторы, не меняя входные массивы. Нулевой вектор,
    NaN/Inf или неверная размерность должны вызывать ValueError.
    Пустые Q и G допустимы: сохраните форму результата [Q, G].
    """
    if queries.ndim != 2 or gallery.ndim != 2:
        raise ValueError("queries и gallery должны быть 2D массивами")
    
    if queries.shape[1] != gallery.shape[1]:
        raise ValueError("Размерности признаков не совпадают")
    
    if len(queries) == 0 or len(gallery) == 0:
        return np.zeros((len(queries), len(gallery)), dtype=np.float32)
    
    if np.any(np.isnan(queries)) or np.any(np.isinf(queries)):
        raise ValueError("queries содержит NaN или Inf")
    if np.any(np.isnan(gallery)) or np.any(np.isinf(gallery)):
        raise ValueError("gallery содержит NaN или Inf")
    
    q_norms = np.linalg.norm(queries, axis=1, keepdims=True)
    g_norms = np.linalg.norm(gallery, axis=1, keepdims=True)
    
    if np.any(q_norms == 0) or np.any(g_norms == 0):
        raise ValueError("Нулевой вектор в queries или gallery")
    
    q_normalized = queries / q_norms
    g_normalized = gallery / g_norms
    cosine_sim = q_normalized @ g_normalized.T
    distances = 1 - cosine_sim
    
    return distances.astype(np.float32)


def identify_people(queries, gallery, gallery_ids, threshold=0.3):
    """Найти ближайший известный образец или ответить «неизвестно».

    Аргументы:
        queries (np.ndarray): признаки запросов [Q, D].
        gallery (np.ndarray): признаки образцов [G, D].
        gallery_ids (np.ndarray): целочисленные ID образцов [G].
        threshold (float): наибольшее допустимое расстояние.

    Возвращает:
        np.ndarray: целочисленные ID [Q]. Если ближайшее расстояние больше
            threshold или gallery пуста, верните -1 для этого запроса.

    Используйте cosine_distances. При равных расстояниях выбирайте
    первый образец. Правильные ID запросов этой функции неизвестны.
    """
    if len(gallery) == 0:
        return np.full(len(queries), -1, dtype=np.int32)
    
    distances = cosine_distances(queries, gallery)
    nearest_indices = np.argmin(distances, axis=1)
    nearest_distances = distances[np.arange(len(queries)), nearest_indices]
    result = np.full(len(queries), -1, dtype=np.int32)
    mask = nearest_distances <= threshold
    result[mask] = gallery_ids[nearest_indices[mask]]
    
    return result


def track_with_deepsort(data, fps, max_age_s=1.0, cosine_threshold=0.3):
    """Сопроводить людей по готовым детекциям и признакам внешности.

    Аргументы:
        data (dict): frames — все шаги; det_frame — кадр каждой детекции;
            bbox [N, 4] — рамки xyxy; confidence [N] — уверенность;
            embeddings [N, 512] — признаки внешности.
        fps (float): частота исходного видео, до прореживания кадров.
        max_age_s (float): время ожидания трека без наблюдений, в секундах.
        cosine_threshold (float): порог сопоставления по внешности.

    Возвращает:
        list[dict]: по одному элементу {frame, time_s, tracks} на шаг.
            Формат каждого трека с примером приведён в docs/API.md.

    Используйте библиотеку deep-sort-realtime с внешними признаками.
    Выполняйте predict/update и на пустых шагах. Шаг кадров получите
    из frames (для единственного кадра примите 2). Время ожидания
    в шагах: ceil(max_age_s * fps / шаг). Разметка в data не передаётся.
    """
    frames = data['frames']
    if isinstance(frames, list) and len(frames) > 1:
        if isinstance(frames[0], dict):
            stride = frames[1]['frame'] - frames[0]['frame']
        else:
            stride = 2
    else:
        stride = 2
    max_age_steps = math.ceil(max_age_s * fps / stride)

    tracker = DeepSort(
        max_age=max_age_steps,
        n_init=3,
        max_iou_distance=0.7,
        max_cosine_distance=cosine_threshold,
        embedder=None
    )
    
    results = []
    for frame_info in frames:
        if isinstance(frame_info, dict):
            frame_idx = int(frame_info['frame'])
            time_s = float(frame_info['time_s'])
        else:
            frame_idx = int(frame_info)
            time_s = frame_idx / fps
        det_mask = np.array(data['det_frame']) == frame_idx
        bboxes = np.array(data['bbox'])[det_mask]
        confidences = data['confidence'][det_mask]
        embeddings = data['embeddings'][det_mask]
        det_indices = np.where(np.array(data['det_frame']) == frame_idx)[0]

        if len(bboxes) > 0:
            raw_detections = []
            for bbox in bboxes:
                x1, y1, x2, y2 = bbox
                raw_detections.append([[float(x1), float(y1), float(x2 - x1), float(y2 - y1)], 1.0])
            tracks = tracker.update_tracks(
                raw_detections=raw_detections,
                embeds=embeddings.tolist(),
                frame=frame_idx
            )
        else:
            tracks = tracker.update_tracks(
                raw_detections=[],
                embeds=[],
                frame=frame_idx
            )
        
        confirmed_tracks_data = []
        for track in tracks:
            if not track.is_confirmed():
                continue
            bbox_xywh = track.to_tlwh()
            if bbox_xywh is not None:
                x, y, w, h = bbox_xywh
                x1, y1, x2, y2 = x, y, x + w, y + h
                if x2 < x1:
                    x1, x2 = x2, x1
                if y2 < y1:
                    y1, y2 = y2, y1
                if w <= 0 or h <= 0:
                    continue
                confirmed_tracks_data.append({
                    'track_id' : track.track_id,
                    'bbox_xyxy' : [float(x1), float(y1), float(x2), float(y2)],
                    'track_obj' : track,
                })
        det_idx_map = {}
        if confirmed_tracks_data and len(bboxes) > 0:
            iou_matrix = np.zeros((len(confirmed_tracks_data), len(bboxes)))
            for i, ct in enumerate(confirmed_tracks_data):
                for j, orig_bbox in enumerate(bboxes):
                    iou_matrix[i, j] = get_iou(ct['bbox_xyxy'], orig_bbox.tolist())

            row_ind, col_ind = linear_sum_assignment(1 - iou_matrix)
            for r, c in zip(row_ind, col_ind):
                if iou_matrix[r, c] > 0:
                    det_idx_map[r] = int(det_indices[c])
        
        frame_tracks = []
        for i, ct in enumerate(confirmed_tracks_data):
            det_idx = det_idx_map.get(i, -1)
            if det_idx >= 0:
                frame_tracks.append({
                    'track_id' : str(ct['track_id']),
                    'bbox' : ct['bbox_xyxy'],
                    'confirmed' : True,
                    'observed' : True,
                    'missed_steps' : 0,
                    'detection_index' : det_idx,
                })
            else:
                ts = int(getattr(ct['track_obj'], 'time_since_update', 0))
                frame_tracks.append({
                    'track_id' : str(ct['track_id']),
                    'bbox' : ct['bbox_xyxy'],
                    'confirmed' : True,
                    'observed' : False,
                    'missed_steps' : ts,
                    'detection_index' : -1,
                })
        
        results.append({
            'frame' : frame_idx,
            'time_s' : time_s,
            'tracks' : frame_tracks
        })

    return results

def get_iou(box1, box2):
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])
        
        intersection = max(0, x2 - x1) * max(0, y2 - y1)
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union = area1 + area2 - intersection

        return intersection / union if union > 0 else 0

def track_with_iou(data, fps, max_age_s=0.5, iou_threshold=0.3):
    """Реализовать простой трекер без признаков внешности и фильтра Калмана.

    Аргументы:
        data (dict): тот же формат детекций, что у track_with_deepsort.
        fps (float): частота исходного видео.
        max_age_s (float): срок хранения трека после последней детекции.
        iou_threshold (float): минимальное IoU для допустимого сопоставления.

    Возвращает:
        list[dict]: тот же формат кадров и треков, что у DeepSORT.

    Сопоставляйте последние рамки и текущие детекции один-к-одному по IoU.
    Можно использовать жадный выбор или scipy.linear_sum_assignment.
    Несопоставленная детекция создаёт новый ID. Просроченный трек удаляется
    до сопоставления; номера не переиспользуются. Пока трек ждёт наблюдения,
    сохраняйте последнюю рамку и observed=False. Все треки confirmed=True
    с создания. Признаки embeddings не используйте. IoU можно взять из
    players/people_metrics.py. Обработайте также пустые шаги и пустое видео.
    """
    frames = data['frames']
    if isinstance(frames, list) and len(frames) > 1:
        if isinstance(frames[0], dict):
            stride = frames[1]['frame'] - frames[0]['frame']
        else:
            stride = 2
    else:
        stride = 2
    '''
    if len(frames) > 1:
        stride = frames[1]['frame'] - frames[0]['frame']
    else:
        stride = 2
    '''
    max_age_steps = math.ceil(max_age_s * fps / stride)
    tracks = []
    next_track_id = 1
    results = []
    
    for frame_info in frames:
        if isinstance(frame_info, dict):
            frame_idx = frame_info['frame']
            time_s = frame_info['time_s']
        elif isinstance(frame_info, (int, float, np.integer, np.floating)):
            frame_idx = int(frame_info)
            time_s = frame_idx / fps
        else:
            frame_idx = frame_info[0] if isinstance(frame_info, (list, tuple)) else frame_info
            time_s = frame_idx / fps
        #frame_idx = frame_info['frame']
        #time_s = frame_info['time_s']
        det_mask = np.array(data['det_frame']) == frame_idx
        bboxes = np.array(data['bbox'])[det_mask]
        confidences = data['confidence'][det_mask]
        det_indices = np.where(det_mask)[0]
        for track in tracks:
            track['missed_steps'] += 1
        tracks = [t for t in tracks if t['missed_steps'] <= max_age_steps]
        if len(tracks) > 0 and len(bboxes) > 0:
            iou_matrix = np.zeros((len(tracks), len(bboxes)))
            for i, track in enumerate(tracks):
                for j, bbox in enumerate(bboxes):
                    iou_matrix[i, j] = get_iou(track['bbox'], bbox)
            matches = []
            unmatched_tracks = list(range(len(tracks)))
            unmatched_dets = list(range(len(bboxes)))
            
            while len(unmatched_tracks) > 0 and len(unmatched_dets) > 0:
                max_iou = -1
                max_i, max_j = -1, -1
                
                for i in unmatched_tracks:
                    for j in unmatched_dets:
                        if iou_matrix[i, j] > max_iou:
                            max_iou = iou_matrix[i, j]
                            max_i = i
                            max_j = j
                
                if max_iou >= iou_threshold:
                    matches.append((max_i, max_j))
                    unmatched_tracks.remove(max_i)
                    unmatched_dets.remove(max_j)
                else:
                    break

            for track_idx, det_idx in matches:
                bbox = bboxes[det_idx].tolist()
                if bbox[2] < bbox[0]:
                    bbox[0], bbox[2] = bbox[2], bbox[0]
                if bbox[3] < bbox[1]:
                    bbox[1], bbox[3] = bbox[3], bbox[1]
                if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
                    continue
                tracks[track_idx]['bbox'] = bbox
                tracks[track_idx]['missed_steps'] = 0
                tracks[track_idx]['observed'] = True
                tracks[track_idx]['detection_index'] = int(det_indices[det_idx])
            for det_idx in unmatched_dets:
                bbox = bboxes[det_idx].tolist()

                if bbox[2] < bbox[0]:
                    bbox[0], bbox[2] = bbox[2], bbox[0]
                if bbox[3] < bbox[1]:
                    bbox[1], bbox[3] = bbox[3], bbox[1]
                if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
                    continue
                tracks.append({
                    'track_id' : next_track_id,
                    'bbox' : bbox,
                    'missed_steps' : 0,
                    'observed' : True,
                    'confirmed' : True,
                    'detection_index' : int(det_indices[det_idx])
                })
                next_track_id += 1
        
        elif len(bboxes) > 0:
            for det_idx, bbox in enumerate(bboxes):
                tracks.append({
                    'track_id' : next_track_id,
                    'bbox' : bbox.tolist(),
                    'missed_steps' : 0,
                    'observed' : True,
                    'confirmed' : True,
                    'detection_index' : int(det_indices[det_idx])
                })
                next_track_id += 1
        frame_tracks = []
        for track in tracks:
            if track['missed_steps'] == 0:
                frame_tracks.append({
                    'track_id' : str(track['track_id']),
                    'bbox' : track['bbox'],
                    'confirmed' : track['confirmed'],
                    'observed' : True,
                    'missed_steps' : 0,
                    'detection_index' : track['detection_index']
                })
            else:
                frame_tracks.append({
                    'track_id' : str(track['track_id']),
                    'bbox' : track['bbox'],
                    'confirmed' : track['confirmed'],
                    'observed' : False,
                    'missed_steps' : track['missed_steps'],
                    'detection_index' : -1
                })
        
        results.append({
            'frame' : frame_idx,
            'time_s' : time_s,
            'tracks' : frame_tracks
        })
    
    return results


def player_statistics(rows, fps, image_size, grid_size=(12, 8)):
    """Рассчитать движение и карту посещений отдельно для каждого ID.

    Аргументы:
        rows (list[dict]): полная последовательность выходов трекера.
        fps (float): частота обработанных шагов (частота кеша, не исходника).
        image_size (tuple): ширина и высота исходного кадра в пикселях.
        grid_size (tuple): число столбцов и строк тепловой карты.

    Возвращает:
        dict: ключ — строковый ID; значение — словарь с observed_frames,
            observed_time_s, distance_px, mean_speed_px_s, max_speed_px_s
            и heatmap — список строк счётчиков посещений [строки, столбцы].

    Учитывайте только confirmed=True, observed=True и bbox не None.
    Положение — середина нижней стороны bbox. Время наблюдения равно
    observed_frames / fps. Путь и скорости считайте только между соседними
    шагами с наблюдением того же ID: через пропуски не соединяйте.
    Средняя скорость = суммарный путь / время этих соседних интервалов;
    без интервалов скорость 0. Для карты ограничьте точку границами кадра.
    Это статистика в плоскости изображения, не физические метры на площадке.
    """
    width, height = image_size
    grid_cols, grid_rows = grid_size
    stats = {}
    observations = {}
    
    for frame_data in rows:
        for track in frame_data['tracks']:
            if not track.get('confirmed', False) or not track.get('observed', False):
                continue
            
            bbox = track.get('bbox')
            if bbox is None:
                continue
            
            track_id = str(track['track_id'])
            
            if track_id not in observations:
                observations[track_id] = []
            x = (bbox[0] + bbox[2]) / 2
            y = bbox[3]
            
            observations[track_id].append({
                'frame' : frame_data['frame'],
                'time_s' : frame_data['time_s'],
                'x' : x,
                'y' : y
            })
    for track_id, obs_list in observations.items():
        if len(obs_list) == 0:
            continue
        
        observed_frames = len(obs_list)
        observed_time_s = observed_frames / fps
        total_distance = 0.0
        max_speed = 0.0
        total_time_intervals = 0.0
        
        expected_dt = 1.0 / fps

        for i in range(1, len(obs_list)):
            prev = obs_list[i - 1]
            curr = obs_list[i]
            dt = curr['time_s'] - prev['time_s']
            if dt > expected_dt * 1.5:
                continue
            
            dx = curr['x'] - prev['x']
            dy = curr['y'] - prev['y']
            distance = math.sqrt(dx**2 + dy**2)
            total_distance += distance
            total_time_intervals += dt
            if dt > 0:
                speed = distance / dt
                max_speed = max(max_speed, speed)
        mean_speed = total_distance / total_time_intervals if total_time_intervals > 0 else 0.0
        heatmap = np.zeros((grid_rows, grid_cols), dtype=np.int32)
        
        for obs in obs_list:
            x = max(0, min(obs['x'], width - 1))
            y = max(0, min(obs['y'], height - 1))
            col = int(x / width * grid_cols)
            row = int(y / height * grid_rows)
            col = max(0, min(col, grid_cols - 1))
            row = max(0, min(row, grid_rows - 1))
            heatmap[row, col] += 1
        
        stats[track_id] = {
            'observed_frames' : observed_frames,
            'observed_time_s' : observed_time_s,
            'distance_px' : total_distance,
            'mean_speed_px_s' : mean_speed,
            'max_speed_px_s' : max_speed,
            'heatmap' : heatmap.tolist()
        }
    
    return stats
