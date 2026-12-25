#ifndef AGENT_TASK_PROGRESS_WIDGET_H
#define AGENT_TASK_PROGRESS_WIDGET_H

#include "AgentTaskProgress.h"

#include <QElapsedTimer>
#include <QFrame>
#include <QLabel>
#include <QPushButton>
#include <QTimer>
#include <QVBoxLayout>
#include <QWidget>

class IAppContext;

/**
 * @brief Pinned task checklist card displayed above the chat input row.
 *
 * Shows completed, currently running (animated 4-dot icon), and pending plan
 * steps inside a rounded card, plus a collapsible summary bar underneath
 * displaying the active task title, elapsed time, and chevron toggle.
 */
class AgentTaskProgressWidget : public QWidget {
    Q_OBJECT
public:
    explicit AgentTaskProgressWidget(IAppContext *ctx, QWidget *parent = nullptr);

    void updateState(const AgentTaskProgress::State &state, qint64 elapsedMs);
    void clear();
    void retranslateUi();

    bool isExpanded() const { return m_expanded; }
    void setExpanded(bool expanded);

    int stepCount() const { return m_state.items.size(); }
    int completedCount() const { return m_state.completedCount; }
    QString summaryText() const { return m_summaryLabel ? m_summaryLabel->text() : QString(); }
    QString elapsedText() const { return m_elapsedLabel ? m_elapsedLabel->text() : QString(); }

private slots:
    void onAnimationTick();
    void onToggleExpanded();

private:
    QString translateOrFallback(const char *key, const QString &fallback) const;
    void rebuildRows();
    void refreshSummary();
    void syncAnimationTimer();

    IAppContext *m_ctx = nullptr;
    AgentTaskProgress::State m_state;
    qint64 m_elapsedMs = 0;
    bool m_expanded = true;
    int m_spinnerPhase = 0;

    QFrame *m_cardFrame = nullptr;
    QVBoxLayout *m_rowsLayout = nullptr;
    QWidget *m_summaryBar = nullptr;
    QPushButton *m_toggleButton = nullptr;
    QLabel *m_summaryLabel = nullptr;
    QLabel *m_elapsedLabel = nullptr;
    QLabel *m_chevronLabel = nullptr;
    QTimer *m_spinnerTimer = nullptr;
    QVector<QWidget *> m_spinnerIcons;
};

#endif // AGENT_TASK_PROGRESS_WIDGET_H
