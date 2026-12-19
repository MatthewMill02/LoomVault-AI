"""Wspólny motyw graficzny QSS dla LoomVault AI Workbench (PySide6)."""

DARK_THEME_QSS = """
/* ===== Baza ===== */
QMainWindow, QDialog, QWidget {
    background-color: #0f1117;
    color: #e6e8f0;
    font-family: 'Segoe UI', 'Inter', Arial, sans-serif;
    font-size: 13px;
}

QLabel {
    background: transparent;
}

/* ===== Sidebar ===== */
QFrame#sidebar {
    background-color: #141720;
    border-right: 1px solid #232838;
}

QLabel#brandTitle {
    font-size: 18px;
    font-weight: 700;
    color: #f4f5f9;
    letter-spacing: 0.2px;
}

QLabel#brandSubtitle {
    font-size: 11px;
    color: #8b92a8;
}

QPushButton.navBtn {
    text-align: left;
    background-color: transparent;
    color: #b4bad0;
    border: 1px solid transparent;
    border-radius: 8px;
    padding: 10px 12px;
    font-size: 13px;
    font-weight: 500;
}

QPushButton.navBtn:hover {
    background-color: #1e2332;
    color: #f1f3f9;
}

QPushButton.navBtn:checked {
    background-color: #262044;
    color: #d8ccff;
    border: 1px solid #5c46a6;
    font-weight: 600;
}

/* ===== Nagłówek ===== */
QFrame#topHeader {
    background-color: #131620;
    border-bottom: 1px solid #232838;
}

QLabel#pageTitle {
    font-size: 17px;
    font-weight: 700;
    color: #f4f5f9;
}

QLabel#pageSubtitle {
    font-size: 12px;
    color: #8b92a8;
}

/* ===== Karty i kontenery ===== */
QFrame.card {
    background-color: #161923;
    border: 1px solid #252a3b;
    border-radius: 10px;
}

QFrame.subCard {
    background-color: #1c202e;
    border: 1px solid #2b3146;
    border-radius: 8px;
}

QFrame.providerCard {
    background-color: #191d28;
    border: 1px solid #2b3146;
    border-radius: 10px;
}

QFrame.providerCard[selected="true"] {
    background-color: #201c36;
    border: 1.5px solid #7c5cff;
}

QFrame.kpiCard {
    background-color: #1c202e;
    border: 1px solid #293044;
    border-radius: 8px;
}

QLabel.sectionTitle {
    font-size: 13px;
    font-weight: 700;
    color: #c4b5fd;
}

QLabel.muted {
    font-size: 12px;
    color: #8b92a8;
}

QLabel.kpiLabel {
    font-size: 10px;
    font-weight: 600;
    color: #8b92a8;
    text-transform: uppercase;
}

QLabel.kpiValue {
    font-size: 14px;
    font-weight: 700;
    color: #f4f5f9;
}

QLabel.badge {
    border-radius: 10px;
    padding: 3px 9px;
    font-size: 11px;
    font-weight: 600;
}

/* ===== Kontrolki tekstowe i listy ===== */
QTextEdit, QTextBrowser, QListWidget, QTreeWidget {
    background-color: #12151d;
    border: 1px solid #252a3b;
    border-radius: 8px;
    color: #e6e8f0;
    padding: 6px;
    selection-background-color: #5b3fd6;
    selection-color: #ffffff;
}

QListWidget::item, QTreeWidget::item {
    padding: 6px 8px;
    border-radius: 5px;
    margin: 1px 0px;
}

QListWidget::item:hover, QTreeWidget::item:hover {
    background-color: #1e2333;
}

QListWidget::item:selected, QTreeWidget::item:selected {
    background-color: #362869;
    color: #f5f2ff;
}

QHeaderView::section {
    background-color: #1a1e2a;
    color: #9aa2ba;
    border: none;
    border-bottom: 1px solid #252a3b;
    padding: 6px 8px;
    font-size: 12px;
    font-weight: 600;
}

QLineEdit, QSpinBox, QComboBox {
    background-color: #12151d;
    border: 1px solid #2e3449;
    border-radius: 7px;
    color: #f4f5f9;
    padding: 7px 10px;
    min-height: 18px;
}

QLineEdit:focus, QSpinBox:focus, QComboBox:focus {
    border: 1px solid #7c5cff;
}

QComboBox::drop-down {
    border: none;
    width: 24px;
}

QComboBox QAbstractItemView {
    background-color: #191d28;
    border: 1px solid #323850;
    color: #e6e8f0;
    selection-background-color: #3c2c73;
    outline: none;
    padding: 4px;
}

/* ===== Przyciski ===== */
QPushButton {
    background-color: #7c5cff;
    color: #ffffff;
    border: 1px solid #8b6fff;
    border-radius: 7px;
    padding: 7px 14px;
    font-weight: 600;
}

QPushButton:hover {
    background-color: #6c4af0;
}

QPushButton:pressed {
    background-color: #5b3ad6;
}

QPushButton:disabled {
    background-color: #262b3c;
    border-color: #30364a;
    color: #6b7288;
}

QPushButton.secondary {
    background-color: #212636;
    border: 1px solid #31384f;
    color: #dbe0ee;
    font-weight: 500;
}

QPushButton.secondary:hover {
    background-color: #2a3145;
    border-color: #414a66;
}

QPushButton.secondary:checked {
    background-color: #2f2556;
    border-color: #7c5cff;
    color: #e3dbff;
}

QPushButton.chip {
    background-color: #1d2230;
    border: 1px solid #2e354c;
    border-radius: 14px;
    padding: 5px 12px;
    color: #cbd2e6;
    font-size: 12px;
    font-weight: 500;
}

QPushButton.chip:hover {
    background-color: #272d40;
    border-color: #7c5cff;
    color: #ffffff;
}

QPushButton.enginePill {
    background-color: #1c202e;
    border: 1px solid #323952;
    border-radius: 15px;
    padding: 5px 13px;
    color: #e6e8f0;
    font-size: 12px;
    font-weight: 600;
}

QPushButton.enginePill:hover {
    border-color: #7c5cff;
    background-color: #24213b;
}

QPushButton.dangerChip {
    background-color: #2b1a20;
    border: 1px solid #592b39;
    border-radius: 14px;
    padding: 5px 12px;
    color: #fca5a5;
    font-size: 12px;
    font-weight: 500;
}

QPushButton.dangerChip:hover {
    background-color: #3a2029;
    border-color: #ef4444;
    color: #ffffff;
}

/* ===== Radio / Checkbox ===== */
QRadioButton, QCheckBox {
    spacing: 8px;
    color: #e6e8f0;
    font-weight: 500;
    background: transparent;
}

QRadioButton::indicator, QCheckBox::indicator {
    width: 16px;
    height: 16px;
}

/* ===== Zakładki ===== */
QTabWidget::pane {
    border: 1px solid #252a3b;
    border-radius: 8px;
    background-color: #161923;
    top: -1px;
}

QTabBar::tab {
    background-color: #131620;
    border: 1px solid #252a3b;
    border-bottom: none;
    border-top-left-radius: 7px;
    border-top-right-radius: 7px;
    padding: 8px 16px;
    margin-right: 4px;
    color: #9aa2ba;
    font-weight: 600;
}

QTabBar::tab:selected {
    background-color: #161923;
    color: #d8ccff;
    border-color: #5c46a6;
}

QTabBar::tab:hover:!selected {
    background-color: #1b202d;
    color: #e6e8f0;
}

/* ===== Pasek postępu ===== */
QProgressBar {
    background-color: #12151d;
    border: 1px solid #2b3146;
    border-radius: 6px;
    text-align: center;
    color: #f4f5f9;
    min-height: 20px;
}

QProgressBar::chunk {
    background-color: #7c5cff;
    border-radius: 5px;
}

/* ===== Splitter & Scrollbar ===== */
QSplitter::handle {
    background-color: #202536;
}

QSplitter::handle:horizontal {
    width: 3px;
}

QSplitter::handle:vertical {
    height: 3px;
}

QSplitter::handle:hover {
    background-color: #7c5cff;
}

QScrollBar:vertical {
    background: transparent;
    width: 8px;
    margin: 2px;
}

QScrollBar::handle:vertical {
    background: #2f354b;
    border-radius: 4px;
    min-height: 28px;
}

QScrollBar::handle:vertical:hover {
    background: #485272;
}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0px;
}

QScrollBar:horizontal {
    background: transparent;
    height: 8px;
    margin: 2px;
}

QScrollBar::handle:horizontal {
    background: #2f354b;
    border-radius: 4px;
    min-width: 28px;
}

QScrollBar::handle:horizontal:hover {
    background: #485272;
}

QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {
    width: 0px;
}

QScrollArea {
    background: transparent;
    border: none;
}

QScrollArea > QWidget > QWidget {
    background: transparent;
}
"""
