#include "AgentTaskProgressWidget.h"

#include "IAppContext.h"

#include <QFontMetrics>
#include <QHBoxLayout>
#include <QMouseEvent>
#include <QPainter>
#include <QPainterPath>
#include <QScrollArea>
#include <QSizePolicy>
#include <functional>

namespace {

class StepStatusIcon : public QWidget {
public:
    StepStatusIcon(AgentTaskProgress::StepStatus status, QWidget *parent = nullptr)
        : QWidget(parent), m_status(status) {
        setFixedSize(16, 16);
        setAttribute(Qt::WA_TransparentForMouseEvents, true);
    }

    void setStatus(AgentTaskProgress::StepStatus status) {
        if (m_status == status) return;
        m_status = status;
        update();
    }

    void setPhase(int phase) {
        if (m_phase == phase) return;
        m_phase = phase;
        update();
    }

protected:
    void paintEvent(QPaintEvent *) override {
        QPainter p(this);
        p.setRenderHint(QPainter::Antialiasing, true);

        if (m_status == AgentTaskProgress::StepStatus::Completed) {
            const QColor muted(QStringLiteral("#8a919e"));
            QPen pen(muted, 1.3);
            pen.setCapStyle(Qt::RoundCap);
            pen.setJoinStyle(Qt::RoundJoin);
            p.setPen(pen);
            p.setBrush(Qt::NoBrush);
            p.drawEllipse(QRectF(1.8, 1.8, 12.4, 12.4));

            QPainterPath check;
            check.moveTo(5.0, 8.2);
            check.lineTo(7.1, 10.3);
            check.lineTo(11.1, 5.9);
            p.drawPath(check);
            return;
        }

        if (m_status == AgentTaskProgress::StepStatus::InProgress) {
            // 2x2 dot grid matching the live running indicator; one dot dims
            // smoothly each tick to convey activity without clutter.
            constexpr qreal positions[4][2] = {
                {5.2, 5.2},
                {10.8, 5.2},
                {10.8, 10.8},
                {5.2, 10.8},
            };
            const int active = m_phase % 4;
            p.setPen(Qt::NoPen);
            for (int i = 0; i < 4; ++i) {
                const int distance = (i - active + 4) % 4;
                QColor dotColor(QStringLiteral("#e5e7eb"));
                if (distance == 0) {
                    dotColor = QColor(QStringLiteral("#10a37f"));
                } else if (distance == 1) {
                    dotColor.setAlpha(210);
                } else if (distance == 2) {
                    dotColor.setAlpha(135);
                } else {
                    dotColor.setAlpha(75);
                }
                p.setBrush(dotColor);
                p.drawEllipse(QPointF(positions[i][0], positions[i][1]), 1.9, 1.9);
            }
            return;
        }

        // Pending: clean empty circle outline.
        QPen pen(QColor(QStringLiteral("#6b7280")), 1.3);
        p.setPen(pen);
        p.setBrush(Qt::NoBrush);
        p.drawEllipse(QRectF(1.8, 1.8, 12.4, 12.4));
    }

private:
    AgentTaskProgress::StepStatus m_status;
    int m_phase = 0;
};

class ClickableSummaryBar : public QWidget {
public:
    explicit ClickableSummaryBar(QWidget *parent = nullptr) : QWidget(parent) {
        setCursor(Qt::PointingHandCursor);
    }

    std::function<void()> onClicked;

protected:
    void mouseReleaseEvent(QMouseEvent *event) override {
        if (event->button() == Qt::LeftButton && rect().contains(event->pos()) && onClicked) {
            onClicked();
        }
        QWidget::mouseReleaseEvent(event);
    }
};

} // namespace

AgentTaskProgressWidget::AgentTaskProgressWidget(IAppContext *ctx, QWidget *parent)
    : QWidget(parent), m_ctx(ctx) {
    setObjectName(QStringLiteral("agentTaskProgressWidget"));
    setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Fixed);

    auto *rootLayout = new QVBoxLayout(this);
    rootLayout->setContentsMargins(10, 4, 10, 6);
    rootLayout->setSpacing(6);

    m_cardFrame = new QFrame(this);
    m_cardFrame->setObjectName(QStringLiteral("agentTaskProgressCard"));
    m_cardFrame->setStyleSheet(
        QStringLiteral(
            "#agentTaskProgressCard {"
            "  background-color: #202026;"
            "  border: 1px solid #343640;"
            "  border-radius: 10px;"
            "}"));

    auto *cardLayout = new QVBoxLayout(m_cardFrame);
    cardLayout->setContentsMargins(0, 0, 0, 0);
    cardLayout->setSpacing(0);

    auto *rowsContainer = new QWidget(m_cardFrame);
    rowsContainer->setStyleSheet(QStringLiteral("background: transparent; border: none;"));
    m_rowsLayout = new QVBoxLayout(rowsContainer);
    m_rowsLayout->setContentsMargins(12, 10, 12, 10);
    m_rowsLayout->setSpacing(6);

    auto *scrollArea = new QScrollArea(m_cardFrame);
    scrollArea->setWidgetResizable(true);
    scrollArea->setFrameShape(QFrame::NoFrame);
    scrollArea->setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
    scrollArea->setVerticalScrollBarPolicy(Qt::ScrollBarAsNeeded);
    scrollArea->setStyleSheet(
        QStringLiteral("QScrollArea { background: transparent; border: none; }"
                       "QScrollArea > QWidget > QWidget { background: transparent; }"));
    scrollArea->setMaximumHeight(180);
    scrollArea->setWidget(rowsContainer);
    cardLayout->addWidget(scrollArea);

    rootLayout->addWidget(m_cardFrame);

    auto *summaryBar = new ClickableSummaryBar(this);
    summaryBar->setObjectName(QStringLiteral("agentTaskSummaryBar"));
    summaryBar->onClicked = [this]() { onToggleExpanded(); };
    m_summaryBar = summaryBar;

    auto *summaryLayout = new QHBoxLayout(m_summaryBar);
    summaryLayout->setContentsMargins(4, 2, 4, 2);
    summaryLayout->setSpacing(8);

    m_summaryLabel = new QLabel(m_summaryBar);
    m_summaryLabel->setObjectName(QStringLiteral("agentTaskSummaryLabel"));
    m_summaryLabel->setStyleSheet(QStringLiteral("color: #9ca3af; font-size: 12px;"));
    m_summaryLabel->setSizePolicy(QSizePolicy::Ignored, QSizePolicy::Preferred);
    summaryLayout->addWidget(m_summaryLabel, 1);

    m_elapsedLabel = new QLabel(m_summaryBar);
    m_elapsedLabel->setObjectName(QStringLiteral("agentTaskElapsedLabel"));
    m_elapsedLabel->setStyleSheet(QStringLiteral("color: #8a919e; font-size: 12px;"));
    m_elapsedLabel->setAlignment(Qt::AlignRight | Qt::AlignVCenter);
    summaryLayout->addWidget(m_elapsedLabel, 0);

    m_chevronLabel = new QLabel(QStringLiteral("›"), m_summaryBar);
    m_chevronLabel->setObjectName(QStringLiteral("agentTaskChevronLabel"));
    m_chevronLabel->setStyleSheet(QStringLiteral("color: #8a919e; font-size: 13px;"));
    summaryLayout->addWidget(m_chevronLabel, 0);

    rootLayout->addWidget(m_summaryBar);

    m_spinnerTimer = new QTimer(this);
    m_spinnerTimer->setInterval(260);
    connect(m_spinnerTimer, &QTimer::timeout, this, &AgentTaskProgressWidget::onAnimationTick);

    hide();
}

QString AgentTaskProgressWidget::translateOrFallback(const char *key, const QString &fallback) const {
    if (!m_ctx) return fallback;
    const QString text = m_ctx->translate(QString::fromLatin1(key));
    if (text.isEmpty() || text == QLatin1String(key))
        return fallback;
    return text;
}

void AgentTaskProgressWidget::updateState(const AgentTaskProgress::State &state, qint64 elapsedMs) {
    bool rowsChanged = (m_state.items.size() != state.items.size());
    if (!rowsChanged) {
        for (int i = 0; i < state.items.size(); ++i) {
            if (m_state.items.at(i).title != state.items.at(i).title
                || m_state.items.at(i).status != state.items.at(i).status) {
                rowsChanged = true;
                break;
            }
        }
    }

    m_state = state;
    m_elapsedMs = elapsedMs;

    if (!m_state.hasPlan()) {
        clear();
        return;
    }

    if (rowsChanged)
        rebuildRows();
    refreshSummary();
    m_cardFrame->setVisible(m_expanded);
    m_chevronLabel->setText(m_expanded ? QStringLiteral("⌄") : QStringLiteral("›"));
    show();
    syncAnimationTimer();
}

void AgentTaskProgressWidget::clear() {
    m_state = AgentTaskProgress::State();
    m_elapsedMs = 0;
    m_spinnerIcons.clear();
    if (m_rowsLayout) {
        while (QLayoutItem *item = m_rowsLayout->takeAt(0)) {
            if (QWidget *w = item->widget())
                delete w;
            delete item;
        }
    }
    syncAnimationTimer();
    hide();
}

void AgentTaskProgressWidget::retranslateUi() {
    if (!m_state.hasPlan()) return;
    refreshSummary();
}

void AgentTaskProgressWidget::setExpanded(bool expanded) {
    if (m_expanded == expanded) return;
    m_expanded = expanded;
    if (m_cardFrame)
        m_cardFrame->setVisible(m_expanded && m_state.hasPlan());
    if (m_chevronLabel)
        m_chevronLabel->setText(m_expanded ? QStringLiteral("⌄") : QStringLiteral("›"));
}

void AgentTaskProgressWidget::onToggleExpanded() {
    setExpanded(!m_expanded);
}

void AgentTaskProgressWidget::onAnimationTick() {
    ++m_spinnerPhase;
    for (QWidget *w : m_spinnerIcons) {
        if (auto *icon = static_cast<StepStatusIcon *>(w))
            icon->setPhase(m_spinnerPhase);
    }
}

void AgentTaskProgressWidget::syncAnimationTimer() {
    if (!m_spinnerTimer) return;
    const bool needsAnim = isVisible() && m_state.isRunning && m_state.inProgressIndex >= 0;
    if (needsAnim) {
        if (!m_spinnerTimer->isActive())
            m_spinnerTimer->start();
    } else if (m_spinnerTimer->isActive()) {
        m_spinnerTimer->stop();
    }
}

void AgentTaskProgressWidget::rebuildRows() {
    m_spinnerIcons.clear();
    while (QLayoutItem *item = m_rowsLayout->takeAt(0)) {
        if (QWidget *w = item->widget())
            delete w;
        delete item;
    }

    for (const AgentTaskProgress::StepItem &step : m_state.items) {
        auto *row = new QWidget(m_cardFrame);
        row->setStyleSheet(QStringLiteral("background: transparent; border: none;"));
        auto *rowLayout = new QHBoxLayout(row);
        rowLayout->setContentsMargins(0, 1, 0, 1);
        rowLayout->setSpacing(9);

        auto *icon = new StepStatusIcon(step.status, row);
        if (step.status == AgentTaskProgress::StepStatus::InProgress) {
            icon->setPhase(m_spinnerPhase);
            m_spinnerIcons.append(icon);
        }
        rowLayout->addWidget(icon, 0, Qt::AlignVCenter);

        auto *label = new QLabel(step.title, row);
        label->setWordWrap(true);
        label->setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Preferred);
        if (step.status == AgentTaskProgress::StepStatus::Completed) {
            label->setStyleSheet(
                QStringLiteral("color: #8a919e; font-size: 13px; font-weight: 400;"));
        } else if (step.status == AgentTaskProgress::StepStatus::InProgress) {
            label->setStyleSheet(
                QStringLiteral("color: #f3f4f6; font-size: 13px; font-weight: 600;"));
        } else {
            label->setStyleSheet(
                QStringLiteral("color: #cbd5e1; font-size: 13px; font-weight: 400;"));
        }
        rowLayout->addWidget(label, 1, Qt::AlignVCenter);

        m_rowsLayout->addWidget(row);
    }
}

void AgentTaskProgressWidget::refreshSummary() {
    QString summary;
    if (!m_state.activeTitle().isEmpty()) {
        summary = m_state.activeTitle();
    } else if (m_state.allCompleted()) {
        summary = translateOrFallback("ai.tasks_completed", QStringLiteral("Completed %1/%2 tasks"))
                      .arg(m_state.completedCount)
                      .arg(m_state.items.size());
    } else if (m_state.isRunning && !m_state.streamStatus.isEmpty()) {
        summary = m_state.streamStatus;
    } else {
        summary = translateOrFallback("ai.tasks_progress", QStringLiteral("Tasks %1/%2"))
                      .arg(m_state.completedCount)
                      .arg(m_state.items.size());
    }
    m_summaryLabel->setText(summary);
    m_summaryLabel->setToolTip(summary);

    if (m_elapsedMs > 0 || m_state.isRunning) {
        m_elapsedLabel->setText(AgentTaskProgress::formatElapsed(m_elapsedMs));
        m_elapsedLabel->show();
    } else {
        m_elapsedLabel->hide();
    }
}
