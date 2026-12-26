"""Visual identity: midnight navy surfaces, one turquoise accent, hairline borders, monospace numerals.
Flat surfaces and 1 px borders instead of shadows (instrument-panel look); no icons or emoji, standard UI copy."""
BG, PANEL, PANEL2, LINE = "#0A1424", "#0E1B31", "#122340", "#1F3556"
TEXT, DIM = "#D9E5F3", "#8095B0"
ACCENT, ACCENT2 = "#2CC4BF", "#4CA9E3"
OK, WARN, BAD = "#4CC38A", "#E3A93B", "#E36B5E"
FONT = '"IBM Plex Mono","JetBrains Mono","DejaVu Sans Mono","Consolas",monospace'

QSS = f"""
* {{ font-family: {FONT}; font-size: 12px; color: {TEXT}; }}
QMainWindow, QWidget#root, QDialog {{ background: {BG}; }}
QWidget {{ background: transparent; }}
QFrame#panel, QWidget#panel {{ background: {PANEL}; border: 1px solid {LINE}; }}
QLabel#h1 {{ font-size: 15px; letter-spacing: 3px; color: {TEXT}; }}
QLabel#h2 {{ font-size: 11px; letter-spacing: 1px; color: {DIM}; }}
QLabel#big {{ font-size: 30px; color: {ACCENT}; }}
QLabel#dim {{ color: {DIM}; }}
QLabel#chip {{ background: {PANEL2}; border: 1px solid {LINE}; padding: 3px 8px; color: {DIM}; }}
QPushButton {{ background: {PANEL2}; border: 1px solid {LINE}; padding: 6px 12px; }}
QPushButton:hover {{ border-color: {ACCENT}; }}
QPushButton:disabled {{ color: #4A5B74; border-color: #16263F; }}
QPushButton#nav {{ background: transparent; border: none; border-bottom: 2px solid transparent; padding: 10px 14px; color: {DIM}; }}
QPushButton#nav:checked {{ color: {TEXT}; border-bottom: 2px solid {ACCENT}; }}
QPushButton#primary {{ background: {ACCENT}; color: #06121F; border: 1px solid {ACCENT}; }}
QPushButton#primary:disabled {{ background: #17545A; color: #7FA9AD; border-color: #17545A; }}
QPushButton:checked {{ border-color: {ACCENT}; color: {ACCENT}; }}
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QPlainTextEdit, QTextEdit {{ background: {BG}; border: 1px solid {LINE}; padding: 4px 6px; selection-background-color: {ACCENT}; }}
QComboBox QAbstractItemView {{ background: {PANEL}; border: 1px solid {LINE}; selection-background-color: {PANEL2}; }}
QTableWidget {{ background: {PANEL}; gridline-color: {LINE}; border: 1px solid {LINE}; alternate-background-color: {PANEL2}; }}
QHeaderView::section {{ background: {PANEL2}; border: none; border-bottom: 1px solid {LINE}; padding: 4px 6px; color: {DIM}; }}
QTableWidget::item:selected {{ background: #17406B; }}
QSlider::groove:horizontal {{ height: 2px; background: {LINE}; }}
QSlider::handle:horizontal {{ background: {ACCENT}; width: 10px; margin: -5px 0; }}
QCheckBox::indicator {{ width: 12px; height: 12px; border: 1px solid {LINE}; background: {BG}; }}
QCheckBox::indicator:checked {{ background: {ACCENT}; }}
QScrollBar:vertical {{ background: {BG}; width: 10px; }} QScrollBar::handle:vertical {{ background: {LINE}; min-height: 20px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; width: 0; }}
QSplitter::handle {{ background: {LINE}; }}
QToolTip {{ background: {PANEL2}; border: 1px solid {LINE}; }}
"""
