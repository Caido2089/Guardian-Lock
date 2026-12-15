FIELDS = (
    ("lock_after_seconds", "Блокировать без владельца, сек"),
    ("unknown_grace_seconds", "Ждать при чужом лице, сек"),
    ("scan_interval", "Интервал проверки, сек"),
    ("recognition_threshold", "Порог распознавания"),
    ("required_hits", "Подтверждений подряд"),
    ("min_face_size", "Минимальный размер лица, px"),
    ("recognition_min_face_size", "Мин. лицо для узнавания, px"),
    ("register_min_face_size", "Мин. лицо для записи, px"),
    ("detect_max_width", "Ширина кадра для анализа, px"),
    ("yunet_score_threshold", "Уверенность детектора"),
    ("captures_to_keep", "Хранить снимков (0 — без ограничения)"),
)

CHECKS = (
    ("liveness_enabled", "Проверка живости"),
    ("liveness_replay_protection", "Проверка против видео (случайные повороты, YuNet)"),
    ("show_preview", "Показывать превью"),
    ("lock_on_unknown", "Блокировать при чужом лице"),
    ("capture_on_unknown", "Сохранять снимок чужого лица"),
    ("detect_rotations_enabled", "Искать лицо в поворотах (медленнее)"),
)
