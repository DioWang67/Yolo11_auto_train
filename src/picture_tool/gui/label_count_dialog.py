"""Ask about one saved label whose boxes differ from the product's parts."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from PyQt5.QtCore import QPointF, QRectF, QSize, Qt
from PyQt5.QtGui import QColor, QFont, QPainter, QPen, QPixmap
from PyQt5.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from picture_tool.gui.theme import (
    ACTION_PRIMARY,
    FONT_SIZE_BODY,
    FONT_SIZE_LARGE,
    FONT_SIZE_SMALL,
    STATUS_WARN,
    TEXT_ON_ACCENT,
    muted_text,
    status_card,
)
from picture_tool.pending_annotations import LabelCountMismatch

PREVIEW_SIZE = QSize(960, 460)
# Neither QDialog.Accepted nor Rejected, so that leaving the question open is
# not mistaken for an answer.
GO_BACK = 2
# Room around the boxes, so that a wire nobody boxed is in the picture too.
PREVIEW_MARGIN = 0.35


class LabelCountDialog(QDialog):
    """Show the image with its boxes and ask whether the board looks like that.

    ``Accepted`` keeps the label and only the explicit button gives it, because
    a label kept by accident teaches the detector to overlook the part it
    leaves out. ``GO_BACK`` (also Enter) means correct it now. Esc and closing
    the window are ``Rejected``: no answer yet.
    """

    def __init__(
        self,
        mismatch: LabelCountMismatch,
        class_names: Sequence[str],
        position: int,
        total: int,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("核對框數")
        self.setWindowFlag(Qt.WindowType.WindowContextHelpButtonHint, False)
        # The training program runs without a window behind the inspection
        # program; an ordinary dialog of its own would open underneath.
        self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, True)

        heading = QLabel(f"框數和產品設定不同（第 {position}／{total} 張）")
        heading.setStyleSheet(f"font-size: {FONT_SIZE_LARGE}; font-weight: bold;")
        self.difference_label = QLabel(mismatch.summary)
        self.difference_label.setStyleSheet(
            f"{status_card(STATUS_WARN)} font-size: {FONT_SIZE_LARGE}; "
            "font-weight: bold; padding: 8px;"
        )
        question = QLabel(
            "請對照影像：是框漏了或類別標錯，還是板子真的少了或多了這個零件？"
        )
        question.setStyleSheet(f"font-size: {FONT_SIZE_BODY};")
        question.setWordWrap(True)

        self.preview_label = QLabel()
        self.preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview_label.setMinimumSize(480, 230)
        preview = render_label_preview(
            mismatch.image_path, mismatch.label_text, class_names
        )
        if preview is None:
            self.preview_label.setText(
                f"影像無法開啟，不能確認：{mismatch.image_path.name}"
            )
        else:
            self.preview_label.setPixmap(preview)

        self.correct_button = QPushButton("回去修正")
        self.correct_button.setObjectName("primaryAction")
        self.correct_button.setDefault(True)
        self.correct_button.clicked.connect(lambda: self.done(GO_BACK))
        self.keep_button = QPushButton("板子真的是這樣，照用")
        self.keep_button.setAutoDefault(False)
        self.keep_button.setEnabled(preview is not None)
        self.keep_button.clicked.connect(self.accept)

        self.later_label = QLabel(
            "現在無法決定就關閉這個視窗，這批先不加入訓練；"
            "之後在補訓進度按「開啟／繼續補標」接著做。"
        )
        self.later_label.setStyleSheet(muted_text(FONT_SIZE_SMALL))
        self.later_label.setWordWrap(True)

        buttons = QHBoxLayout()
        buttons.addStretch()
        buttons.addWidget(self.correct_button)
        buttons.addWidget(self.keep_button)
        layout = QVBoxLayout(self)
        layout.addWidget(heading)
        layout.addWidget(self.difference_label)
        layout.addWidget(self.preview_label, 1)
        layout.addWidget(question)
        layout.addLayout(buttons)
        layout.addWidget(self.later_label)
        self.correct_button.setFocus()


def render_label_preview(
    image_path: Path, label_text: str, class_names: Sequence[str]
) -> QPixmap | None:
    """Return the boxed part of the image, enlarged, with the class names on it."""
    image = QPixmap(str(image_path))
    if image.isNull():
        return None
    boxes: list[tuple[str, QRectF]] = []
    for line in label_text.splitlines():
        if not line.strip():
            continue
        class_id, x, y, width, height = line.split()[:5]
        size = QSize(image.width(), image.height())
        box = QRectF(0, 0, float(width) * size.width(), float(height) * size.height())
        box.moveCenter(QPointF(float(x) * size.width(), float(y) * size.height()))
        boxes.append((str(class_names[int(class_id)]), box))

    area = QRectF(image.rect())
    if boxes:
        outline = boxes[0][1]
        for _name, box in boxes[1:]:
            outline = outline.united(box)
        # The parts sit side by side, so one box alone needs far more room than
        # its own width before a neighbour without a box comes into view.
        side = max(outline.width(), outline.height(), image.width() * 0.25)
        area = area.intersected(
            outline.adjusted(
                -side * PREVIEW_MARGIN,
                -side * PREVIEW_MARGIN,
                side * PREVIEW_MARGIN,
                side * PREVIEW_MARGIN,
            )
        )
    crop = image.copy(area.toRect()).scaled(
        PREVIEW_SIZE,
        Qt.AspectRatioMode.KeepAspectRatio,
        Qt.TransformationMode.SmoothTransformation,
    )
    scale = crop.width() / area.width()
    painter = QPainter(crop)
    painter.setRenderHint(QPainter.Antialiasing)
    painter.setFont(QFont("Calibri", 11, QFont.Bold))
    for name, box in boxes:
        shown = QRectF(
            (box.x() - area.x()) * scale,
            (box.y() - area.y()) * scale,
            box.width() * scale,
            box.height() * scale,
        )
        # The light edge keeps the box visible on a dark board.
        for color, line_width in ((TEXT_ON_ACCENT, 5), (ACTION_PRIMARY, 3)):
            painter.setPen(QPen(QColor(color), line_width))
            painter.drawRect(shown)
        text = painter.fontMetrics().boundingRect(name)
        tag = QRectF(0, 0, text.width() + 10, text.height() + 4)
        tag.moveCenter(shown.center())
        tag.moveBottom(max(shown.top() - 3, tag.height()))
        painter.fillRect(tag, QColor(ACTION_PRIMARY))
        painter.setPen(QColor(TEXT_ON_ACCENT))
        painter.drawText(tag, Qt.AlignmentFlag.AlignCenter, name)
    painter.end()
    return crop
