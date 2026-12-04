"""Часть 1: реализуйте функции для мяча, бросков и обучения модели.

Начните с track_ball и find_candidates, затем перейдите к обучению.
Загрузка данных, сохранение весов, оценка и видео уже готовы.
"""

from torch import nn
import numpy as np
import torch
import torch.nn.functional as F


class FrameBaseline(nn.Module):
    """Готовый пример: модель исхода по последнему кадру окна."""

    def __init__(self):
        """Создать небольшую сеть: 70 признаков → 32 числа → один logit."""
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(70, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, features):
        """Преобразовать тензор [пачка, время, 70] в logits [пачка]."""
        last_frame = features[:, -1]
        return self.net(last_frame).squeeze(-1)


class TemporalOutcomeModel(nn.Module):
    """Модель исхода броска: последний кадр, среднее или GRU."""

    def __init__(self, kind='gru'):
        """Создать слои выбранной модели.

        Аргументы:
            kind (str): «last», «mean» или «gru». Для «last» можно
                использовать готовый FrameBaseline.
        """
        super().__init__()
        self.kind = kind
                
        if kind == 'last':
            self.model = FrameBaseline()
        elif kind == 'mean':
            self.model = nn.Sequential(
                nn.Linear(70, 32),
                nn.ReLU(),
                nn.Linear(32, 1),
            )
        elif kind == 'gru':
            self.gru = nn.GRU(input_size=70, hidden_size=32, batch_first=True)
            self.fc = nn.Linear(32, 1)
        else:
            raise ValueError(f'Неизвестная модель: {kind}')

    def forward(self, features):
        """Вычислить исход для каждого окна.

        Аргументы:
            features (torch.Tensor): окна [пачка, время, 70].

        Возвращает:
            torch.Tensor: logits [пачка], без sigmoid.
        """
        if self.kind == 'last':
            return self.model(features)
        elif self.kind == 'mean':
            pooled = features.mean(dim=1)
            return self.model(pooled).squeeze(-1)
        elif self.kind == 'gru':
            _, hidden = self.gru(features)
            return self.fc(hidden[-1]).squeeze(-1)


def build_training_windows(features, time_s, attempts, length):
    """Собрать окна с известными исходами для обучения.

    Аргументы:
        features (np.ndarray): признаки [кадры, признаки], уже нормализованы.
        time_s (np.ndarray): время каждого шага в секундах.
        attempts (list[dict]): попытки с reference_time_s и outcome.
        length (int): число шагов в окне.

    Возвращает:
        tuple: X [окна, length, признаки] и y [окна], оба float32.
            made = 1, missed = 0; uncertain пропускается.

    Концы окон: range(length - 1, len(features), 2). Конец должен попасть
    в интервал [reference_time_s + 0.8, reference_time_s + 1.8].
    Если примеров нет, верните пустые массивы с теми же размерностями.
    """
    if len(attempts) == 0:
        return np.zeros((0, length, features.shape[1]), dtype=np.float32), \
                np.zeros(0, dtype=np.float32)
    windows = []
    labels = []
    end_indices = list(range(length - 1, len(features), 2))
    
    for attempt in attempts:
        ref_time = attempt['reference_time_s']
        outcome = attempt['outcome']
        if outcome == 'uncertain':
            continue
        label = 1.0 if outcome == 'made' else 0.0
        for end_idx in end_indices:
            end_time = time_s[end_idx]
            if ref_time + 0.8 <= end_time <= ref_time + 1.8:
                start_idx = end_idx - length + 1
                if start_idx >= 0:
                    window = features[start_idx:end_idx + 1]
                    windows.append(window)
                    labels.append(label)
    if len(windows) == 0:
        return np.zeros((0, length, features.shape[1]), dtype=np.float32), \
                np.zeros(0, dtype=np.float32)
    return np.array(windows, dtype=np.float32), np.array(labels, dtype=np.float32)


def train_model(model, train_data, validation_data, config):
    """Обучить переданную модель на CPU и восстановить её лучшие веса.

    Аргументы:
        model (nn.Module): модель, которую нужно обучить.
        train_data (tuple): обучающие массивы (X, y).
        validation_data (tuple): проверочные массивы (X, y).
        config (dict): epochs — число эпох, lr — шаг обучения, seed.

    Возвращает:
        dict: curve — список {epoch, train_loss, validation_brier};
            best_epoch — номер лучшей эпохи, начиная с 1.

    Используйте BCEWithLogitsLoss. Лучшие веса выбирайте по минимальному
    validation Brier. Сохранять файлы здесь не нужно: это делает runner.
    """
    X_train, y_train = train_data
    X_val, y_val = validation_data
    if len(X_train) == 0 or len(X_val) == 0:
        return {'curve': [], 'best_epoch': 0}
    seed = config.get('seed', 42)
    torch.manual_seed(seed)
    np.random.seed(seed)
    epochs = config.get('epochs', 120)
    lr = config.get('lr', 0.001)
    batch_size = config.get('batch_size', 64)
    early_stopping = config.get('early_stopping', 20)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    criterion = nn.BCEWithLogitsLoss()
    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.float32)
    X_val_t = torch.tensor(X_val, dtype=torch.float32)
    y_val_t = torch.tensor(y_val, dtype=torch.float32)
    curve = []
    best_brier = float('inf')
    best_epoch = 0
    best_state = None
    patience_counter = 0
    model.train()
    
    for epoch in range(1, epochs + 1):
        indices = torch.randperm(len(X_train_t))
        X_train_t = X_train_t[indices]
        y_train_t = y_train_t[indices]
        epoch_loss = 0.0
        num_batches = 0
        for i in range(0, len(X_train_t), batch_size):
            batch_X = X_train_t[i:i+batch_size]
            batch_y = y_train_t[i:i+batch_size]
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            num_batches += 1
        train_loss = epoch_loss / num_batches
        model.eval()
        with torch.no_grad():
            val_outputs = model(X_val_t)
            val_probs = torch.sigmoid(val_outputs)
            val_brier = torch.mean((val_probs - y_val_t) ** 2).item()
        model.train()
        
        curve.append({
            'epoch': epoch,
            'train_loss': train_loss,
            'validation_brier': val_brier
        })
        
        if val_brier < best_brier:
            best_brier = val_brier
            best_epoch = epoch
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= early_stopping:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    
    return {'curve': curve, 'best_epoch': best_epoch}


def track_ball(detections, rim):
    """Сопроводить мяч фильтром Калмана, используя только доступное прошлое.

    Аргументы:
        detections (list): шаги (frame, time_s, объекты). Каждый объект —
            словарь с class_name, confidence и box = [x1, y1, x2, y2].
        rim (np.ndarray): прямоугольник кольца [x1, y1, x2, y2].

    Возвращает:
        list[dict]: по одному состоянию на шаг: frame, time_s, observed,
            x, y, vx, vy. Координаты — в пикселях, скорости — в пикселях/с.
            До появления состояния x, y, vx, vy равны None.

    Обработайте пропуски и выбросы. При прогнозе без принятого наблюдения
    observed = False. Входные данные не изменяйте.
    """
    class KalmanFilter:
        def __init__(self):
            self.x = None
            self.P = None
            self.F = None
            self.H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]])
            self.Q = None
            self.R = np.eye(2) * 10
            self.initialized = False
        def predict(self, dt):
            if not self.initialized:
                return None, None
            self.F = np.array([
                [1, 0, dt, 0],
                [0, 1, 0, dt],
                [0, 0, 1, 0],
                [0, 0, 0, 1]
            ])
            q = 1.0
            self.Q = np.array([
                [dt**4/4, 0, dt**3/2, 0],
                [0, dt**4/4, 0, dt**3/2],
                [dt**3/2, 0, dt**2, 0],
                [0, dt**3/2, 0, dt**2]
            ]) * q
            self.x = self.F @ self.x
            self.P = self.F @ self.P @ self.F.T + self.Q
            
            return self.x[:2], self.x[2:]
        
        def update(self, z):
            if not self.initialized:
                self.x = np.array([z[0], z[1], 0.0, 0.0])
                self.P = np.eye(4) * 100
                self.initialized = True
                return
            
            y = z - self.H @ self.x
            S = self.H @ self.P @ self.H.T + self.R
            K = self.P @ self.H.T @ np.linalg.inv(S)
            self.x = self.x + K @ y
            self.P = (np.eye(4) - K @ self.H) @ self.P
    
    kf = KalmanFilter()
    tracks = []
    prev_time = None
    
    for frame, time_s, objects in detections:
        ball = None
        for obj in objects:
            if obj['class_name'] == 'ball' and obj['confidence'] >= 0.2:
                ball = obj
                break
        if prev_time is None:
            dt = 0.1
        else:
            dt = time_s - prev_time
        pred_pos, pred_vel = kf.predict(dt)
        if ball is not None:
            box = ball['box']
            cx = (box[0] + box[2]) / 2
            cy = (box[1] + box[3]) / 2
            kf.update(np.array([cx, cy]))
            observed = True
            x, y = kf.x[0], kf.x[1]
            vx, vy = kf.x[2], kf.x[3]
        else:
            observed = False
            if kf.initialized:
                x, y = kf.x[0], kf.x[1]
                vx, vy = kf.x[2], kf.x[3]
            else:
                x, y, vx, vy = None, None, None, None
        
        tracks.append({
            'frame': frame,
            'time_s': time_s,
            'observed': observed,
            'x': x,
            'y': y,
            'vx': vx,
            'vy': vy
        })
        
        prev_time = time_s
    
    return tracks


def find_candidates(tracks, rim):
    """Найти попытки броска по движению мяча около кольца.

    Аргументы:
        tracks (list[dict]): состояния из track_ball.
        rim (np.ndarray): прямоугольник кольца [x1, y1, x2, y2].

    Возвращает:
        list[float]: возрастающие времена кандидатов в секундах.
            Используйте время наблюдаемого кадра, без интерполяции назад.

    Подавляйте повторы. Правило пересечения и численные параметры
    для базового сравнения описаны в docs/API.md.
    """
    candidates = []
    rim_x1, rim_y1, rim_x2, rim_y2 = rim
    rim_width = rim_x2 - rim_x1
    rim_cx = (rim_x1 + rim_x2) / 2
    rim_cy = (rim_y1 + rim_y2) / 2
    approach_line_y = rim_y1 - 0.5 * rim_width
    horizontal_tolerance = 1.5 * rim_width
    suppression_time = 1.2
    last_candidate_time = -float('inf')
    for i in range(1, len(tracks)):
        prev = tracks[i - 1]
        curr = tracks[i]
        if not prev['observed'] or not curr['observed']:
            continue
        if prev['y'] < approach_line_y <= curr['y']:
            if abs(curr['x'] - rim_cx) <= horizontal_tolerance:
                if curr['time_s'] - last_candidate_time >= suppression_time:
                    candidates.append(curr['time_s'])
                    last_candidate_time = curr['time_s']
    
    return candidates
