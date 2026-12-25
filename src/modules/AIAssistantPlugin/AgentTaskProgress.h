#ifndef AGENT_TASK_PROGRESS_H
#define AGENT_TASK_PROGRESS_H

#include "ChatMessage.h"

#include <QJsonArray>
#include <QJsonObject>
#include <QList>
#include <QSet>
#include <QString>
#include <QVector>

namespace AgentTaskProgress {

enum class StepStatus {
    Pending,
    InProgress,
    Completed,
};

struct StepItem {
    QString title;
    StepStatus status = StepStatus::Pending;
};

struct State {
    QVector<StepItem> items;
    QString streamStatus;
    QString envelopeStatus;
    bool isRunning = false;
    bool isPlanStreaming = false;
    bool hasError = false;
    bool hasPlanIncomplete = false;
    bool hasCommittedFinalAnswer = false;
    int completedCount = 0;
    int inProgressIndex = -1;

    bool hasPlan() const { return !items.isEmpty(); }
    bool allCompleted() const {
        return !items.isEmpty() && completedCount == items.size();
    }
    QString activeTitle() const {
        if (inProgressIndex >= 0 && inProgressIndex < items.size())
            return items.at(inProgressIndex).title;
        return QString();
    }
};

inline bool isSemanticReflectionTool(const QString &tool) {
    return tool == QLatin1String("run_command")
        || tool == QLatin1String("write_file")
        || tool == QLatin1String("patch_file")
        || tool == QLatin1String("replace_file_content")
        || tool == QLatin1String("multi_replace_file_content")
        || tool == QLatin1String("create_directory")
        || tool == QLatin1String("application_action")
        || tool == QLatin1String("step_answer");
}

/**
 * @brief Derive per-step checklist statuses from an AgentTrace JSON envelope.
 *
 * Mirrors ``AIAssistant/src/ai_assistant/orchestration/helpers.py``
 * (``completed_plan_steps``): only accepted ``reflection`` entries for
 * semantic tools / ``step_answer`` mark a step completed while the run is
 * active. Once the run completes without error, cancellation, or
 * ``plan_incomplete``, all plan items are marked completed.
 */
inline State fromEnvelope(const QJsonObject &envelope, bool sessionIsRunning = false) {
    State state;
    const QJsonArray steps = envelope.value(QStringLiteral("steps")).toArray();
    state.envelopeStatus = envelope.value(QStringLiteral("status")).toString();
    state.streamStatus = envelope.value(QStringLiteral("stream_status")).toString();
    state.isRunning = sessionIsRunning || state.envelopeStatus == QLatin1String("running");

    int lastPlanIndex = -1;
    for (int i = 0; i < steps.size(); ++i) {
        if (steps.at(i).toObject().value(QStringLiteral("type")).toString() == QLatin1String("plan")) {
            lastPlanIndex = i;
        }
    }
    if (lastPlanIndex < 0)
        return state;

    const QJsonObject planStep = steps.at(lastPlanIndex).toObject();
    const QJsonArray planTitles = planStep.value(QStringLiteral("steps")).toArray();
    state.isPlanStreaming = planStep.value(QStringLiteral("streaming")).toBool();
    const int planCount = planTitles.size();
    if (planCount <= 0)
        return state;

    state.items.reserve(planCount);
    for (int i = 0; i < planCount; ++i) {
        StepItem item;
        item.title = planTitles.at(i).toString();
        item.status = StepStatus::Pending;
        state.items.append(item);
    }

    QSet<int> acceptedIndices;
    int unindexedAcceptedCount = 0;
    int latestActiveIndex = -1;

    for (int i = lastPlanIndex + 1; i < steps.size(); ++i) {
        const QJsonObject step = steps.at(i).toObject();
        const QString type = step.value(QStringLiteral("type")).toString();
        const QString tool = step.value(QStringLiteral("tool")).toString();

        if (type == QLatin1String("error") || type == QLatin1String("cancelled")) {
            state.hasError = true;
        } else if (type == QLatin1String("plan_incomplete") || type == QLatin1String("coding_incomplete")) {
            state.hasPlanIncomplete = true;
        } else if (type == QLatin1String("final_answer") && !step.value(QStringLiteral("streaming")).toBool()) {
            state.hasCommittedFinalAnswer = true;
        }

        if (step.contains(QStringLiteral("plan_step_index")) && step.value(QStringLiteral("plan_step_index")).isDouble()) {
            const int idx = step.value(QStringLiteral("plan_step_index")).toInt(-1);
            if (idx >= 0 && idx < planCount) {
                if (type == QLatin1String("tool_call")
                    || type == QLatin1String("tool_result")
                    || type == QLatin1String("delegation")
                    || type == QLatin1String("verification")
                    || type == QLatin1String("step_answer")) {
                    latestActiveIndex = idx;
                }
            }
        }

        if (type == QLatin1String("reflection")) {
            const bool passed = step.value(QStringLiteral("result")).toObject().value(QStringLiteral("passed")).toBool();
            if (passed && isSemanticReflectionTool(tool)) {
                if (step.contains(QStringLiteral("plan_step_index")) && step.value(QStringLiteral("plan_step_index")).isDouble()) {
                    const int idx = step.value(QStringLiteral("plan_step_index")).toInt(-1);
                    if (idx >= 0 && idx < planCount)
                        acceptedIndices.insert(idx);
                } else {
                    ++unindexedAcceptedCount;
                }
            }
        }
    }

    const bool finishedCleanly =
        !state.isRunning
        && !state.hasError
        && !state.hasPlanIncomplete
        && !state.isPlanStreaming
        && (state.envelopeStatus == QLatin1String("completed") || state.hasCommittedFinalAnswer);

    if (finishedCleanly) {
        for (StepItem &item : state.items) {
            item.status = StepStatus::Completed;
        }
        state.completedCount = planCount;
        return state;
    }

    if (!acceptedIndices.isEmpty()) {
        for (int idx : acceptedIndices) {
            state.items[idx].status = StepStatus::Completed;
        }
    } else if (unindexedAcceptedCount > 0) {
        const int done = qMin(unindexedAcceptedCount, planCount);
        for (int i = 0; i < done; ++i) {
            state.items[i].status = StepStatus::Completed;
        }
    }

    int completed = 0;
    for (const StepItem &item : state.items) {
        if (item.status == StepStatus::Completed)
            ++completed;
    }
    state.completedCount = completed;

    const bool canShowInProgress =
        state.isRunning
        && !state.hasError
        && !state.isPlanStreaming
        && !state.hasCommittedFinalAnswer
        && state.envelopeStatus != QLatin1String("completed")
        && state.envelopeStatus != QLatin1String("failed")
        && state.envelopeStatus != QLatin1String("cancelled")
        && state.envelopeStatus != QLatin1String("incomplete");

    if (canShowInProgress) {
        int chosen = -1;
        if (latestActiveIndex >= 0 && latestActiveIndex < planCount
            && state.items.at(latestActiveIndex).status != StepStatus::Completed) {
            chosen = latestActiveIndex;
        } else {
            for (int i = 0; i < planCount; ++i) {
                if (state.items.at(i).status != StepStatus::Completed) {
                    chosen = i;
                    break;
                }
            }
        }
        if (chosen >= 0) {
            state.items[chosen].status = StepStatus::InProgress;
            state.inProgressIndex = chosen;
        }
    }

    return state;
}

/**
 * @brief Extract the task progress state for the latest interaction group.
 */
inline State fromHistory(const QList<ChatMessage> &history, bool sessionIsRunning = false) {
    // Walk backward across the trailing AgentTrace turn; stop once we reach a
    // User or plain Assistant message so an old turn's plan never stays pinned.
    for (int i = history.size() - 1; i >= 0; --i) {
        const ChatMessage &msg = history.at(i);
        if (msg.role == ChatRole::AgentTrace) {
            const State state = fromEnvelope(msg.agentTrace(), sessionIsRunning);
            if (state.hasPlan() || !state.streamStatus.isEmpty() || state.isRunning)
                return state;
            continue;
        }
        if (msg.role == ChatRole::User || msg.role == ChatRole::Assistant) {
            break;
        }
    }
    State empty;
    empty.isRunning = sessionIsRunning;
    return empty;
}

inline QString formatElapsed(qint64 elapsedMs) {
    if (elapsedMs < 0) elapsedMs = 0;
    const qint64 totalSeconds = elapsedMs / 1000;
    const qint64 hours = totalSeconds / 3600;
    const qint64 minutes = (totalSeconds % 3600) / 60;
    const qint64 seconds = totalSeconds % 60;
    if (hours > 0) {
        return QStringLiteral("%1h %2m %3s")
            .arg(hours)
            .arg(minutes, 2, 10, QLatin1Char('0'))
            .arg(seconds, 2, 10, QLatin1Char('0'));
    }
    if (minutes > 0) {
        return QStringLiteral("%1m %2s")
            .arg(minutes)
            .arg(seconds, 2, 10, QLatin1Char('0'));
    }
    return QStringLiteral("%1s").arg(seconds);
}

} // namespace AgentTaskProgress

#endif // AGENT_TASK_PROGRESS_H
