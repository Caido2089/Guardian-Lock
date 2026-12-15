"""Preferences and local password dialogs."""
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QFormLayout, QLineEdit,
                               QScrollArea, QWidget)
from . import config, preferences
from .qt_widgets import label, layout, button


class Form(QDialog):
    def __init__(self, owner, title):
        super().__init__(owner)
        self.setWindowTitle(title)
        self.box = layout(self, pad=22, gap=14)
        self.box.addWidget(label(title, "value"))
        self.error = label("", "notice")
        self.error.setWordWrap(True)
        self.error.hide()

    def buttons(self, text):
        self.box.addWidget(self.error)
        row = layout(horizontal=True)
        row.addStretch()
        row.addWidget(button("Отмена", self.reject))
        ok = button(text, self.accept, "primary")
        ok.setDefault(True)
        row.addWidget(ok)
        self.box.addLayout(row)

    def warn(self, text):
        self.error.setText(text)
        self.error.show()


class Password(Form):
    def __init__(self, owner, title, change=False):
        super().__init__(owner, title)
        self.setMinimumWidth(370)
        self.fields = []
        if change:
            self.box.addWidget(label("Оставьте оба поля пустыми, чтобы снять пароль.", "muted"))
        for desc in (("Новый пароль", "Повторите пароль") if change else ("Введите пароль",)):
            field = QLineEdit()
            field.setEchoMode(QLineEdit.Password)
            field.setPlaceholderText(desc)
            self.box.addWidget(field)
            self.fields.append(field)
        self.buttons("Сохранить" if change else "Продолжить")

    def accept(self):
        if len(self.fields) == 2 and self.fields[0].text() != self.fields[1].text():
            self.warn("Пароли не совпадают.")
            return
        super().accept()


class Settings(Form):
    def __init__(self, owner, cfg):
        super().__init__(owner, "Настройки")
        self.resize(555, min(740, owner.screen().availableGeometry().height()-85))
        self.edits, self.flags = {}, {}
        area = QScrollArea()
        area.setWidgetResizable(True)
        content = QWidget()
        content.setObjectName("fields")
        fields = layout(content, gap=7)
        for key, title in preferences.CHECKS:
            box = QCheckBox(title)
            box.setChecked(bool(cfg[key]))
            self.flags[key] = box
            fields.addWidget(box)
        form = QFormLayout()
        form.setVerticalSpacing(9)
        self.level = QComboBox()
        for text, value in (("Низкая","low"),("Средняя","medium"),("Высокая","high")):
            self.level.addItem(text, value)
        self.level.setCurrentIndex(self.level.findData(cfg["liveness_strictness"]))
        form.addRow("Строгость проверки живости", self.level)
        for key, title in preferences.FIELDS:
            entry = QLineEdit(str(cfg[key]))
            entry.setMaximumWidth(130)
            lo,hi = config.numeric_range(key)
            entry.setToolTip(f"От {lo:g} до {hi:g}")
            form.addRow(title, entry)
            self.edits[key] = entry
        fields.addLayout(form)
        area.setWidget(content)
        self.box.addWidget(area)
        self.buttons("Сохранить")

    def accept(self):
        updates = {key: box.isChecked() for key, box in self.flags.items()}
        for key, title in preferences.FIELDS:
            try:
                updates[key] = config.parse_number(key, self.edits[key].text())
            except ValueError:
                lo, hi = config.numeric_range(key)
                self.warn(f"«{title}» — допустимый диапазон от {lo:g} до {hi:g}.")
                self.edits[key].setFocus()
                self.edits[key].selectAll()
                return
        updates["liveness_strictness"] = self.level.currentData()
        self.updates = updates
        super().accept()
