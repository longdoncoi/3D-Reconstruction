#include "ChatMessageRenderer.h"
#include "AgentTaskProgress.h"
#include <QScrollBar>
#include "ChatTemplates.h"
#include "FileUtilities.h"
#include <QRegularExpression>
#include <QTextTable>
#include <QTextBlock>
#include <QTextDocumentFragment>
#include <QHash>
#include <QTextBrowser>
#include <QUrl>
#include <QFileInfo>
#include <QStringList>

namespace {

QString actionLink(const QString &key, const QString &label) {
    return QStringLiteral("<a href='action:%1' style='color:#6de2bf;text-decoration:none'>%2</a>")
        .arg(key, label.toHtmlEscaped());
}

// Inline TeX subset for common scientific notation. Work with text runs,
// never generated URLs, tag attributes or code blocks.
void formatEquations(QTextDocument &doc) {
    static const QRegularExpression math(QStringLiteral(R"rx((\${1,2})([^$\n]{1,512})\1)rx"));
    static const QRegularExpression power(QStringLiteral(R"rx(([\^_])(?:\{([^{}]+)\}|([0-9a-zA-Z])))rx"));
    static const QRegularExpression fraction(QStringLiteral(R"rx(\\frac\{([^{}]*)\}\{([^{}]*)\})rx"));
    auto cursor = doc.find(math);
    while (!cursor.isNull()) {
        const auto fmt = cursor.charFormat();
        if (!fmt.isAnchor() && !fmt.fontFixedPitch()) {
            const auto text = cursor.selectedText();
            const int delimiter = text.startsWith("$$") ? 2 : 1;
            const auto source = text.sliced(delimiter, text.size() - 2 * delimiter);
            auto expr = source.toHtmlEscaped();
            static const QMap<QString, QString> symbols{{"\\alpha","α"}, {"\\beta","β"}, {"\\gamma","γ"},
                {"\\theta","θ"}, {"\\pi","π"}, {"\\sigma","σ"}, {"\\sum","∑"}, {"\\times","×"},
                {"\\cdot","·"}, {"\\infty","∞"}, {"\\leq","≤"}, {"\\geq","≥"}, {"\\pm","±"},
                {"\\delta","δ"}, {"\\Delta","Δ"}, {"\\epsilon","ε"}, {"\\lambda","λ"}, {"\\mu","μ"},
                {"\\omega","ω"}, {"\\rho","ρ"}, {"\\phi","φ"}, {"\\tau","τ"}, {"\\approx","≈"},
                {"\\neq","≠"}, {"\\partial","∂"}, {"\\nabla","∇"}, {"\\int","∫"}, {"\\rightarrow","→"}};
            for (auto it = symbols.cbegin(); it != symbols.cend(); ++it) expr.replace(it.key(), it.value());
            static const QRegularExpression radical(QStringLiteral(R"rx(\\sqrt\{([^{}]+)\})rx"));
            expr.replace(radical, "√(\\1)");
            expr.replace(fraction, "<sup>\\1</sup>⁄<sub>\\2</sub>");
            auto parts = power.globalMatch(expr);
            QString result;
            qsizetype pos = 0;
            while (parts.hasNext()) {
                const auto token = parts.next();
                const QString tag = token.captured(1) == "^" ? "sup" : "sub";
                result += expr.mid(pos, token.capturedStart() - pos) + "<" + tag + ">"
                        + token.captured(2) + token.captured(3) + "</" + tag + ">";
                pos = token.capturedEnd();
            }
            if (!expr.contains('\\') && (result.size() || expr != source || delimiter == 2))
                cursor.insertHtml("<i>" + result + expr.mid(pos) + "</i>");
        }
        cursor = doc.find(math, cursor.selectionEnd());
    }
}

QString tableCsv(QTextTable *table, QVariantList &bars) {
    QString csv;
    for (int row = 0; row < table->rows(); ++row) {
        QStringList fields;
        QStringList values;
        for (int col = 0; col < table->columns(); ++col) {
            const auto cell = table->cellAt(row, col);
            auto cursor = cell.firstCursorPosition();
            cursor.setPosition(cell.lastCursorPosition().position(), QTextCursor::KeepAnchor);
            QString value = cursor.selection().toPlainText();
            values << value;
            if (QStringLiteral("=+-@").contains(value.trimmed().left(1)) && !value.trimmed().isEmpty())
                value.prepend(QChar(39));
            fields << '"' + value.replace('"', "\"\"") + '"';
        }
        if (row > 0 && values.size() == 2 && table->rows() <= 31) {
            bool valid = false;
            const double value = values.last().toDouble(&valid);
            if (valid && qIsFinite(value) && value >= 0)
                bars.append(QVariantMap{{"label", values.first()}, {"value", value}});
        }
        csv += fields.join(',') + "\r\n";
    }
    return csv;
}

QString renderAnswer(const QString &text, int index, IAppContext *ctx, QVariantMap *actions) {
    // Keep response actions out of model-generated markup. Only HTTP(S) links
    // from Markdown are active. Never fetch remote images while rendering.
    QString html;
    int codeIndex = 0;
    int tableIndex = 0;
    const QString suffix = QString::number(index) + ":";
    auto addBlock = [&](const QString &kind, int number, const QString &value, const QString &label) {
        const auto key = kind + ":" + suffix + QString::number(number);
        if (actions) actions->insert(key, value);
        html += actionLink(key, label);
    };
    auto prose = [&](QString part) {
        if (part.trimmed().isEmpty()) return;
        QTextDocument doc;
        doc.setMarkdown(part, QTextDocument::MarkdownFeatures(QTextDocument::MarkdownDialectGitHub) | QTextDocument::MarkdownNoHTML);
        QList<QTextCursor> changes;
        for (auto block = doc.begin(); block.isValid(); block = block.next()) {
            for (auto it = block.begin(); !it.atEnd(); ++it) {
                const auto frag = it.fragment();
                const auto fmt = frag.charFormat();
                if (!fmt.isImageFormat() && !fmt.isAnchor()) continue;
                const auto url = QUrl(fmt.anchorHref());
                if (!fmt.isImageFormat() && (url.scheme() == "https" || url.scheme() == "http")
                        && !url.host().isEmpty()) continue;
                QTextCursor cursor(&doc);
                cursor.setPosition(frag.position());
                cursor.setPosition(frag.position() + frag.length(), QTextCursor::KeepAnchor);
                changes.prepend(cursor);
            }
        }
        for (auto &cursor : changes) cursor.setCharFormat(QTextCharFormat());
        formatEquations(doc);
        const auto body = doc.toHtml();
        const auto start = body.indexOf('>', body.indexOf("<body")) + 1;
        html += body.mid(start, body.lastIndexOf("</body>") - start);
        for (auto *frame : doc.rootFrame()->childFrames()) {
            if (auto *table = qobject_cast<QTextTable *>(frame)) {
                QVariantList bars;
                addBlock("csv", tableIndex, tableCsv(table, bars), ctx->translate("ai.activity_save") + " CSV");
                if (bars.size() >= 2 && bars.size() == table->rows() - 1) {
                    const auto key = "chart:" + suffix + QString::number(tableIndex);
                    if (actions) actions->insert(key, bars);
                    html += " &nbsp;·&nbsp; " + actionLink(key, ctx->translate("ai.activity_chart"));
                }
                ++tableIndex;
            }
        }
    };
    static const QRegularExpression fences(QStringLiteral(R"rx((?m)^```([^\n]*)\n([\s\S]*?)(?:^```[ \t]*$|\z))rx"));
    static const QRegularExpression tokens(QStringLiteral(R"rx((//[^\n]*|#[^\n]*|"(?:\\.|[^"\\])*"|\b(?:int|float|class|const|auto|void|return|if|else|for|while|def|import|from|let|function|true|false|bool|double|new|public|private|static|try|except)\b))rx"));
    qsizetype offset = 0;
    auto matches = fences.globalMatch(text);
    while (matches.hasNext()) {
        const auto match = matches.next();
        prose(text.mid(offset, match.capturedStart() - offset));
        QString code = match.captured(2);
        html += "<p style='color:#a5b1c0'>" + match.captured(1).left(32).toHtmlEscaped() + "　";
        addBlock("code", codeIndex++, code, ctx->translate("ai.activity_copy"));
        html += "</p><pre style='background:#0c1015;color:#d4dfec;font-family:Consolas;white-space:pre-wrap'>";
        qsizetype last = 0;
        auto parts = tokens.globalMatch(code);
        while (parts.hasNext()) {
            const auto token = parts.next();
            html += code.mid(last, token.capturedStart() - last).toHtmlEscaped();
            html += "<span style='color:#86c5ff'>" + token.captured().toHtmlEscaped() + "</span>";
            last = token.capturedEnd();
        }
        html += code.mid(last).toHtmlEscaped() + "</pre>";
        offset = match.capturedEnd();
    }
    prose(text.mid(offset));
    return html;
}

QString activityLabel(const AgentTaskProgress::State &state, IAppContext *ctx) {
    const QString status = state.envelopeStatus;
    if (status == "cancelled" || status == "interrupted")
        return ctx->translate("ai.activity_" + status);
    if (status == "pending_approval") return ctx->translate("ai.activity_approval");
    if (state.hasError || state.hasPlanIncomplete || status == "failed" || status == "incomplete")
        return ctx->translate(state.completedCount > 0 ? "ai.activity_partial" : "ai.activity_failed");
    if (status == "completed") return ctx->translate("ai.activity_completed");
    if (!state.isRunning) return {};
    const auto node = state.streamStatus.section(':', 0, 0).trimmed();
    if (node.contains("reflect") || node.contains("verif")) return ctx->translate("ai.activity_checking");
    if (node == "plan") return ctx->translate("ai.activity_planning");
    if (node.contains("rag") || node.contains("retriev")) return ctx->translate("ai.activity_retrieving");
    if (node.contains("search")) return ctx->translate("ai.activity_search");
    if (node == "reason" || node.contains("answer")) return ctx->translate("ai.activity_generating");
    return ctx->translate("ai.activity_working");
}


/// The chat history embeds the attachment image as a data: URL: the file on
/// disk is sealed, so the HTML renderer cannot read it from the file system
/// any more. The result is cached because the history is re-rendered on every
/// streamed answer.
QString attachmentImageDataUrl(const QString &path) {
    static QHash<QString, QString> cache;
    const auto cached = cache.constFind(path);
    if (cached != cache.constEnd()) return cached.value();

    QString thumbPath = path;
    thumbPath.replace(QStringLiteral("/Upload/"), QStringLiteral("/Thumbnails/"));
    QByteArray bytes = FileUtilities::readAttachment(thumbPath, QString::fromLatin1(FileUtilities::ThumbnailContext));
    if (bytes.isEmpty()) {
        bytes = FileUtilities::readAttachment(path, QString::fromLatin1(FileUtilities::AttachmentContext));
    }
    if (bytes.isEmpty()) return {};

    const bool isJpeg = path.endsWith(QStringLiteral(".jpg"), Qt::CaseInsensitive)
                        || path.endsWith(QStringLiteral(".jpeg"), Qt::CaseInsensitive);
    const QString mimeType = isJpeg ? QStringLiteral("image/jpeg") : QStringLiteral("image/png");
    const QString url = QStringLiteral("data:") + mimeType + QStringLiteral(";base64,")
                        + QString::fromLatin1(bytes.toBase64());
    if (cache.size() >= 24) cache.clear();
    cache.insert(path, url);
    return url;
}

bool containsCommittedAnswer(const QJsonArray &steps) {
    for (const auto &value : steps) {
        const auto step = value.toObject();
        if (step["type"] == "final_answer" && !step["streaming"].toBool())
            return true;
    }
    return false;
}

int commonStepPrefixLength(const QJsonArray& previous, const QJsonArray& current) {
    const int limit = qMin(previous.size(), current.size());
    int index = 0;
    for (; index < limit; ++index) {
        if (previous.at(index) != current.at(index)) {
            break;
        }
    }
    return index;
}

QString resultLine(const QString& label, const QString& value) {
    return QString("<div style='margin:2px 0;'><span style='color:#94a3b8;'>%1</span> <span style='color:#e2e8f0;'>%2</span></div>")
        .arg(label.toHtmlEscaped(), value.toHtmlEscaped());
}

QString formatToolResult(const QString& toolName, const QJsonObject& result, IAppContext* ctx) {
    if (!result.value("error").toString().isEmpty()) {
        return QString("<span style='color:#fca5a5;'>%1</span>").arg(result.value("error").toString().toHtmlEscaped());
    }
    if (toolName == "get_project_status") {
        const QJsonArray changed = result.value("changed_files").toArray();
        QString html = resultLine(ctx->translate("ai.agent_branch"), result.value("git_branch").toString());
        html += resultLine(ctx->translate("ai.agent_changed_files"), QString::number(changed.size()));
        const QJsonObject counts = result.value("source_file_counts").toObject();
        QStringList countItems;
        for (auto it = counts.constBegin(); it != counts.constEnd(); ++it)
            countItems.append(QString("%1: %2").arg(it.key(), QString::number(it.value().toInt())));
        if (!countItems.isEmpty()) html += resultLine(ctx->translate("ai.agent_source_files"), countItems.join(" · "));
        if (!changed.isEmpty()) {
            html += "<div style='color:#94a3b8; margin-top:6px;'>" + ctx->translate("ai.agent_changed_preview") + "</div><ul style='margin:3px 0 0 15px; padding:0;'>";
            const int limit = qMin(10, changed.size());
            for (int i = 0; i < limit; ++i)
                html += "<li style='margin:1px 0; color:#cbd5e1;'>" + changed[i].toString().toHtmlEscaped() + "</li>";
            if (changed.size() > limit)
                html += "<li style='color:#94a3b8;'>" + ctx->translate("ai.agent_more_items").arg(changed.size() - limit) + "</li>";
            html += "</ul>";
        }
        return html;
    }
    if (toolName == "list_directory") {
        return resultLine(ctx->translate("ai.agent_directory"), result.value("path").toString()) +
               resultLine(ctx->translate("ai.agent_items"), QString::number(result.value("count").toInt()));
    }
    if (toolName == "search_text") {
        return resultLine(ctx->translate("ai.agent_matches"), QString::number(result.value("count").toInt())) +
               resultLine(ctx->translate("ai.agent_query"), result.value("query").toString());
    }
    if (toolName == "read_file") {
        QString html = resultLine(ctx->translate("ai.agent_file"), result.value("path").toString()) +
                       resultLine(ctx->translate("ai.agent_lines"), result.value("showing").toString());
        if (result.value("presentation").toString() == "citation_source") {
            return html + "<div style='color:#94a3b8; margin-top:6px;'>Full source is rendered in the styled citation below.</div>";
        }
        QString preview = result.value("content").toString();
        if (!preview.isEmpty()) {
            // The server now returns a bounded, symbol/line-scoped source
            // range. Render the complete range; the previous 12-line preview
            // silently hid the remainder of functions such as onRunReconstruction.
            html += "<pre style='margin:6px 0 0; padding:6px; background:#111827; color:#cbd5e1; white-space:pre-wrap;'>" + preview.toHtmlEscaped() + "</pre>";
        }
        return html;
    }
    if (result.value("success").toBool()) {
        return "<span style='color:#a7f3d0;'>" + ctx->translate("ai.agent_success") + "</span>" +
               (result.contains("path") ? resultLine(ctx->translate("ai.agent_file"), result.value("path").toString()) : QString());
    }
    return ctx->translate("ai.agent_result");
}
}

bool ChatMessageRenderer::isViewerArtifact(const QString &id) {
    static const QSet<QString> types{"viewer.load_2d", "viewer.load_3d", "viewer.load_dicom"};
    return types.contains(id);
}

QString ChatMessageRenderer::responseText(const ChatMessage &message) {
    if (message.role != ChatRole::AgentTrace) return message.content;
    QStringList answers;
    const auto steps = message.agentTrace()["steps"].toArray();
    for (const auto &entry : steps) {
        const auto step = entry.toObject();
        const auto type = step["type"].toString();
        if (type == "final_answer") return step["content"].toString();
        if (type == "step_answer" || type == "error") answers << step["content"].toString();
    }
    return answers.join("\n\n");
}

void ChatMessageRenderer::renderChatHistory(QTextBrowser* browser, IAppContext* ctx, const QList<ChatMessage>& history, bool isThinking, int thinkingInsertIndex) {
    if (!browser) return;
    
    QString h = ChatTemplates::CSS;
    h += QString("<div class='chat-start'>%1</div>").arg(ctx->translate("ai.new_chat_start"));
    
    QSet<QString> resolvedActions;
    for (const ChatMessage& message : history) {
        if (message.role != ChatRole::AgentTrace) continue;
        const QJsonArray steps = message.agentTrace()["steps"].toArray();
        for (const QJsonValue& value : steps) {
            const QJsonObject step = value.toObject();
            if (step["type"].toString() == "tool_result" && !step["action_id"].toString().isEmpty()) {
                resolvedActions.insert(step["action_id"].toString());
            }
        }
    }

    QVariantMap actions;
    const auto artifacts = browser->property("viewerArtifacts").toMap();
    const auto ratings = browser->property("ratings").toMap();
    qsizetype tailOffset = -1;
    int userIndex = -1;
    const auto expanded = browser->property("expandedTrace");
    QJsonArray previousAgentSteps;
    // The current trace already renders its own activity, including while
    // waiting for a viewer action. Older turns must not hide a new reply.
    const bool showTyping = isThinking && (history.isEmpty() || history.last().role != ChatRole::AgentTrace);

    // While streaming, reuse fully rendered turns before the last user.
    // Include presentation state and message values so edits, language changes,
    // prior approvals and switching chats invalidate the cache immediately.
    int boundary = 0;
    if (isThinking) {
        for (int i = int(history.size()) - 1; i > 0; --i) {
            if (history.at(i).role == ChatRole::User) {
                boundary = i;
                break;
            }
        }
    }
    QVariantList keyParts{h, artifacts, ratings, expanded, showTyping, thinkingInsertIndex,
                          QStringList(resolvedActions.values())};
    for (int i = 0; i < boundary; ++i) {
        const auto &entry = history.at(i);
        keyParts << int(entry.role) << entry.content << entry.timestamp << QVariant(entry.attachments);
    }
    const bool reuse = boundary > 0 && browser->property("turnKey").toList() == keyParts;
    if (reuse) {
        h = browser->property("turnHtml").toString();
        actions = browser->property("turnActions").toMap();
    } else {
        browser->setProperty("turnKey", QVariant());
        browser->setProperty("turnHtml", QVariant());
        browser->setProperty("turnActions", QVariant());
    }
    bool groupHasFinalAnswer = false;
    for (int i = reuse ? boundary : 0; i < history.size(); ++i) {
        if (boundary > 0 && i == boundary && !reuse) {
            browser->setProperty("turnKey", keyParts);
            browser->setProperty("turnHtml", h);
            browser->setProperty("turnActions", actions);
        }
        const auto &m = history[i];
        int skipSteps = -1;
        if (m.role == ChatRole::AgentTrace) {
            // A committed answer suppresses drafts in the entire contiguous group,
            // including snapshots skipped when a later continuation supersedes them.
            if (i == 0 || history.at(i - 1).role != ChatRole::AgentTrace) {
                groupHasFinalAnswer = false;
                for (int j = i; j < history.size() && history.at(j).role == ChatRole::AgentTrace; ++j) {
                    if (containsCommittedAnswer(history.at(j).agentTrace()["steps"].toArray())) {
                        groupHasFinalAnswer = true;
                        break;
                    }
                }
            }
            const QJsonObject envelope = m.agentTrace();
            const QJsonArray currentSteps = envelope["steps"].toArray();
            // A continuation contains the entire earlier snapshot. Present the
            // newest version once, including its already resolved approvals.
            if (i + 1 < history.size() && history.at(i + 1).role == ChatRole::AgentTrace) {
                const auto next = history.at(i + 1).agentTrace();
                const auto nextSteps = next["steps"].toArray();
                const bool continuation = next["prior_step_count"].toInt() == currentSteps.size()
                    || (envelope["status"] == "pending_ui_action" && nextSteps.size() > currentSteps.size());
                if (!currentSteps.isEmpty() && continuation
                        && commonStepPrefixLength(currentSteps, nextSteps) == currentSteps.size())
                    continue;
            }
            // The server cursor may refer to a suppressed snapshot. Skip
            // only steps that actually reached the transcript.
            skipSteps = commonStepPrefixLength(previousAgentSteps, currentSteps);
            previousAgentSteps = currentSteps;
        } else {
            previousAgentSteps = QJsonArray();
        }
        QJsonArray attachments;
        for (const QString &attachment : m.attachments) attachments.append(attachment);
        if (i == history.size() - 1 && (m.role == ChatRole::AgentTrace || m.role == ChatRole::Assistant))
            tailOffset = h.size();
        h += buildMessageHtml(m.roleName(), m.content, attachments,
                              m.timestamp, i, ctx, resolvedActions, skipSteps, groupHasFinalAnswer,
                              expanded.isValid() && expanded.toInt() == i,
                              isThinking && i == history.size() - 1, &actions, artifacts);
        if (m.role == ChatRole::User) userIndex = i;
        if ((m.role == ChatRole::Assistant || m.role == ChatRole::AgentTrace)
                && (!isThinking || i + 1 < history.size()) && !responseText(m).isEmpty()) {
            const auto id = QString::number(i);
            QStringList links;
            for (const auto &kind : {"copy", "save", "helpful", "unhelpful"}) {
                const QString key = QString::fromLatin1(kind);
                const QString prefix = ratings.value(id).toString() == key ? "✓ " : "";
                links << actionLink(key + ":" + id, prefix + ctx->translate("ai.activity_" + key));
            }
            if (userIndex >= 0)
                links << actionLink("retry:" + QString::number(userIndex), ctx->translate("ai.activity_retry"));
            h += "<p style='font-size:12px;margin-bottom:20px'>" + links.join(" &nbsp;·&nbsp; ") + "</p>";
        }
        
        if (showTyping && thinkingInsertIndex == i) {
            h += QString("<div class='typing'>%1</div>").arg(ctx->translate("ai.thinking"));
        }
    }
    
    if (showTyping && (thinkingInsertIndex == -1 || thinkingInsertIndex >= history.size())) {
        h += QString("<div class='typing'>%1</div>").arg(ctx->translate("ai.thinking"));
    }
    
    browser->setProperty("responseActions", actions);
    auto *bar = browser->verticalScrollBar();
    const int position = bar->value();
    const bool following = bar->maximum() - position <= 8;
    if (!browser->document()->isEmpty() && browser->property("renderedHtml").toString() == h)
        return;
    browser->setProperty("renderedHtml", h);
    // Replace only the mutable response. Any earlier change (including a
    // resolved approval or language switch) invalidates the stable prefix.
    const auto prefix = tailOffset < 0 ? QString() : h.left(tailOffset);
    const int previous = browser->property("tailStart").toInt();
    if (prefix.isEmpty() || (!isThinking && browser->property("tailPrefix").toString() != prefix)) {
        browser->setProperty("tailPrefix", QString());
        browser->setHtml(h);
    } else {
        QTextCursor cursor(browser->document());
        if (prefix == browser->property("tailPrefix").toString() && previous > 0
                && previous < browser->document()->characterCount()) {
            cursor.setPosition(previous);
            cursor.movePosition(QTextCursor::End, QTextCursor::KeepAnchor);
            cursor.removeSelectedText();
        } else {
            browser->setHtml(prefix);
            cursor = QTextCursor(browser->document());
            cursor.movePosition(QTextCursor::End);
            cursor.insertBlock(QTextBlockFormat(), QTextCharFormat());
            browser->setProperty("tailStart", cursor.position());
            browser->setProperty("tailPrefix", prefix);
        }
        cursor.insertHtml(ChatTemplates::CSS + h.mid(tailOffset));
    }
    bar->setValue(following ? bar->maximum() : position);
}

QString ChatMessageRenderer::buildMessageHtml(const QString &role, const QString &content, const QJsonArray &attachments,
                                             const QString &timestamp, int index, IAppContext* ctx,
                                             const QSet<QString>& resolvedActions, int skipSteps,
                                             bool groupHasCommittedFinalAnswer, bool expanded, bool livePlan,
                                             QVariantMap *actions, const QVariantMap &artifacts) {
    if (role == "assistant") {
        return QStringLiteral("<p style='color:#6de2bf'><b>Agent</b></p>") + ChatTemplates::AI_MESSAGE_CONTAINER.arg(renderAnswer(content, index, ctx, actions));
    } else if (role == "assistant_agent") {
        QJsonDocument doc = QJsonDocument::fromJson(content.toUtf8());
        QJsonObject res = doc.object();
        QJsonArray steps = res["steps"].toArray();
        const int priorStepCount = skipSteps >= 0 ? skipSteps : res["prior_step_count"].toInt();
        QString html;
        QString cards;
        QStringList sources;
        const auto progress = AgentTaskProgress::fromEnvelope(res, livePlan);
        const auto activity = res["interrupted"].toBool() ? ctx->translate("ai.activity_interrupted")
                                                          : activityLabel(progress, ctx);
        const bool showProgress = progress.hasPlan() && !livePlan;
        QString count = showProgress ? QStringLiteral(" · %1/%2").arg(progress.completedCount).arg(progress.items.size()) : QString();
        const auto duration = res["elapsed_ms"].toInteger(-1);
        if (duration >= 0) count += " · " + AgentTaskProgress::formatElapsed(duration);
        if (priorStepCount == 0 || !activity.isEmpty()) {
            html += QStringLiteral("<p style='margin-top:18px;color:#6de2bf'><b>Agent</b>"
                                   " <span style='color:#a5b1c0;font-size:13px'>&nbsp; · &nbsp;%1%2</span></p>").arg(activity.toHtmlEscaped(), count);
        }
        bool transferredToChatbot = false;
        for (const QJsonValue& value : steps) {
            const QJsonObject step = value.toObject();
            if (step["type"].toString() == "tool_call" &&
                step["tool"].toString() == "transfer_to_chatbot_agent") {
                transferredToChatbot = true;
                break;
            }
        }
        if (transferredToChatbot) {
            // A chatbot handoff is conversational output, not an agent-work
            // transcript.  Keep planning, delegation, tool and verification
            // details out of the Qt chat; render only the final response.
            for (const QJsonValue& value : steps) {
                const QJsonObject step = value.toObject();
                if (step["type"].toString() == "final_answer") {
                    html += ChatTemplates::AI_MESSAGE_CONTAINER.arg(
                        renderAnswer(step["content"].toString(), index, ctx, actions));
                }
            }
            return html;
        }
        const auto model = res["model"].toString();
        const auto tokens = res["usage"].toObject()["total_tokens"].toInt(-1);
        bool hasDetails = showProgress || !model.isEmpty() || tokens >= 0;
        for (const auto &entry : steps) {
            const auto type = entry.toObject()["type"].toString();
            if (type == "tool_call" || type == "verification" || type == "delegation"
                    || entry.toObject()["tool"] == "rag_search" || entry.toObject()["tool"] == "web_search")
                hasDetails = true;
        }
        if (hasDetails) {
            html += QStringLiteral("<p><a style='color:#a5b1c0;text-decoration:none' href='action:details:%1'>%2 %3</a></p>")
                .arg(index).arg(expanded ? "−" : "+", ctx->translate("ai.activity_details"));
        }
        if (expanded) {
            if (!model.isEmpty()) html += resultLine(ctx->translate("ai.activity_model"), model);
            if (tokens >= 0) html += resultLine("Tokens", QString::number(tokens));
        }
        // The planner can regenerate its plan several times while the plan
        // critic rejects earlier drafts.  Only the last (verified) plan is
        // shown so the chat does not repeat the same block once per attempt.
        int lastPlanIndex = -1;
        for (int i = priorStepCount; i < steps.size(); ++i) {
            if (steps[i].toObject()["type"].toString() == "plan") lastPlanIndex = i;
        }
        // Only the final verification outcome is shown; intermediate failed
        // drafts are folded away together with their plan blocks.
        int lastReflectionIndex = -1;
        for (int i = priorStepCount; i < steps.size(); ++i) {
            if (steps[i].toObject()["type"].toString() == "plan_reflection") lastReflectionIndex = i;
        }
        // When a final_answer is present, it aggregates all completed step_answers;
        // while in-progress, we show each completed step_answer so the user sees results.
        const bool hasCommittedFinalAnswer = groupHasCommittedFinalAnswer || containsCommittedAnswer(steps);
        for (int i = priorStepCount; i < steps.size(); ++i) {
            QJsonObject step = steps[i].toObject();
            QString type = step["type"].toString();
            if (type == "thinking") continue;
            if (!expanded && (type == "verification" || type == "plan_reflection"
                              || type == "delegation" || type == "tool_call")) continue;
            if (type == "plan") {
                if (i != lastPlanIndex || !showProgress || !expanded) continue;
                const QJsonArray planSteps = step["steps"].toArray();
                const bool isStreaming = step.value("streaming").toBool();
                QString planHtml;
                for (int pi = 0; pi < planSteps.size(); ++pi) {
                    QString itemText = planSteps[pi].toString().toHtmlEscaped();
                    if (isStreaming && pi == planSteps.size() - 1) {
                        itemText += QStringLiteral(" <span style='color:#6de2bf; font-weight:bold;'>▌</span>");
                    }
                    AgentTaskProgress::StepStatus status = AgentTaskProgress::StepStatus::Pending;
                    if (pi < progress.items.size())
                        status = progress.items.at(pi).status;
                    if (status == AgentTaskProgress::StepStatus::Completed) {
                        planHtml += QString(
                            "<div style='margin:3px 0; color:#8a919e;'>"
                            "<span style='color:#8a919e; margin-right:6px;'>&#x2713;</span> %1</div>")
                            .arg(itemText);
                    } else if (status == AgentTaskProgress::StepStatus::Failed || status == AgentTaskProgress::StepStatus::Stopped) {
                        const auto key = status == AgentTaskProgress::StepStatus::Failed ? "ai.activity_failed" : "ai.activity_cancelled";
                        planHtml += QStringLiteral("<p style='color:#ffca82'>! %1 · %2</p>").arg(itemText, ctx->translate(key));
                    } else if (status == AgentTaskProgress::StepStatus::InProgress) {
                        planHtml += QString(
                            "<div style='margin:3px 0; color:#f3f4f6; font-weight:bold;'>"
                            "<span style='color:#10a37f; margin-right:6px;'>&#x283F;</span> %1</div>")
                            .arg(itemText);
                    } else {
                        planHtml += QString(
                            "<div style='margin:3px 0; color:#cbd5e1;'>"
                            "<span style='color:#6b7280; margin-right:6px;'>&#x25CB;</span> %1</div>")
                            .arg(itemText);
                    }
                }
                html += ChatTemplates::AGENT_THINKING.arg(ctx->translate("ai.plan"), planHtml);
            } else if (type == "plan_reflection") {
                if (i != lastReflectionIndex) continue; // superseded draft
                const QJsonObject review = step["result"].toObject();
                const bool passed = review.value("passed").toBool();
                const bool isStreaming = step.value("streaming").toBool();
                const QString status = ctx->translate(passed ? "ai.activity_passed" : "ai.activity_rejected");
                QString reason = review.value("reason").toString().toHtmlEscaped();
                if (isStreaming) {
                    reason += QStringLiteral(" <span style='color:#6de2bf; font-weight:bold;'>▌</span>");
                }
                html += ChatTemplates::AGENT_THINKING.arg(status, reason);
            } else if (type == "delegation") {
                const QString agent = step["agent"].toString().toHtmlEscaped();
                const QString tool = step["tool"].toString().toHtmlEscaped();
                if (tool == "rag_search") continue;
                html += ChatTemplates::AGENT_THINKING.arg("Multi-Agent",
                    QString("Supervisor -> <b>%1</b> (%2)").arg(agent, tool));
            } else if (type == "tool_call") {
                QString toolName = step["tool"].toString();
                if (toolName == "rag_search") continue;
                html += ChatTemplates::AGENT_TOOL_CALL.arg("→", toolName.toHtmlEscaped(), QString());
            } else if (type == "tool_result") {
                const QJsonObject result = step["result"].toObject();
                const bool docs = step["tool"] == "rag_search";
                if (docs || step["tool"] == "web_search") {
                    const auto hits = result[docs ? "hits" : "results"].toArray();
                    for (const auto &value : hits) {
                        const auto hit = value.toObject();
                        QString source;
                        if (docs) {
                            source = hit["source_path"].toString().toHtmlEscaped();
                            if (source.isEmpty()) continue;
                            if (hit["line_start"].toInt() > 0)
                                source += ":" + QString::number(hit["line_start"].toInt());
                        } else {
                            const QUrl url(hit["url"].toString());
                            if (!url.isValid() || url.host().isEmpty() ||
                                    (url.scheme() != "https" && url.scheme() != "http")) continue;
                            source = QStringLiteral("<a style='color:#86c5ff' href=\"%1\">%2</a> · %3")
                                .arg(url.toString(QUrl::FullyEncoded).toHtmlEscaped(),
                                     hit["title"].toString(url.host()).toHtmlEscaped(), url.host().toHtmlEscaped());
                        }
                        if (expanded)
                            source += "<br>" + hit[docs ? "text" : "snippet"].toString().left(240).toHtmlEscaped();
                        if (!sources.contains(source)) sources << source;
                    }
                    if (result["error"].toString().isEmpty()) continue;
                }
                const auto action = result["action"].toString();
                if (step["tool"] == "application_action" && isViewerArtifact(action)) {
                    const bool ok = result["success"].toBool();
                    const auto request = step["request_id"].toString();
                    const auto local = artifacts.value(request).toMap();
                    const auto key = QStringLiteral("open:%1:%2").arg(index).arg(i);
                    const auto label = ctx->translate(ok && action.endsWith("_3d") && !local.contains("points") ? QStringLiteral("ai.activity_model_sent") : action).toHtmlEscaped();
                    QString icon = ok ? "✓" : "!";
                    QString button;
                    QString detail = result["error"].toString().toHtmlEscaped();
                    if (local.value("action").toString() == action && !local.value("path").toString().isEmpty()) {
                        detail += " " + QFileInfo(local.value("path").toString()).fileName().toHtmlEscaped();
                        const auto dimensions = local.value("dimensions").toSize();
                        if (dimensions.isValid())
                            detail += QStringLiteral("<br>%1 × %2 px").arg(dimensions.width()).arg(dimensions.height());
                        for (const QString &metric : {"points", "slices"}) {
                            if (local.value(metric).toLongLong() > 0)
                                detail += "<br>" + local.value(metric).toString() + " " + ctx->translate("ai.activity_" + metric);
                        }
                        if (!local.value("png").toByteArray().isEmpty())
                            icon = QStringLiteral("<img width='44' src='data:image/png;base64,%1'>")
                                       .arg(QString::fromLatin1(local.value("png").toByteArray()));
                        if (actions) actions->insert(key, local);
                        button = actionLink(key, ctx->translate(ok ? "ai.activity_open" : "ai.activity_again") + " ↗");
                    }
                    cards += QStringLiteral("<table width='100%' cellpadding='9' cellspacing='2' bgcolor='#121821'>"
                                            "<tr bgcolor='#1b2430'><td width='24' align='center' valign='middle' style='color:%1'><b>%2</b></td>"
                                            "<td><b style='font-size:14px;color:#edf2f7'>%3</b><br>"
                                            "<span style='font-size:12px;color:#a5b1c0'>%4</span></td>"
                                            "<td width='68' align='center' valign='middle' style='font-size:13px'>%5</td></tr></table>")
                            .arg(ok ? "#6de2bf" : "#ffca82", icon, label, detail, button);
                    continue;
                }
                html += ChatTemplates::AGENT_TOOL_RESULT_LOCALIZED.arg(ctx->translate("ai.agent_result"),
                                                                         formatToolResult(step["tool"].toString(), result, ctx));
            } else if (type == "verification") {
                if (step["tool"].toString() == "rag_search") continue;
                const QJsonObject result = step["result"].toObject();
                const bool passed = result.value("passed").toBool();
                const bool isStreaming = step.value("streaming").toBool();
                const QString status = ctx->translate(passed ? "ai.activity_passed" : "ai.activity_rejected");
                QString reason = result.value("reason").toString().toHtmlEscaped();
                if (isStreaming) {
                    reason += QStringLiteral(" <span style='color:#6de2bf; font-weight:bold;'>▌</span>");
                }
                html += ChatTemplates::AGENT_THINKING.arg(status, reason);
            } else if (type == "pending_approval") {
                QString toolName = step["tool"].toString();
                QString actionId = step["action_id"].toString();
                QString desc = step["description"].toString();
                const QJsonObject params = step["params"].toObject();
                if (toolName == "write_file") {
                    desc = ctx->translate("ai.agent_write_file").arg(params.value("path").toString());
                } else if (toolName == "patch_file") {
                    desc = ctx->translate("ai.agent_patch_file").arg(params.value("path").toString());
                } else if (toolName == "create_directory") {
                    desc = ctx->translate("ai.agent_create_directory").arg(params.value("path").toString());
                } else if (toolName == "run_command") {
                    desc = ctx->translate("ai.agent_run_command").arg(params.value("command").toString());
                }
                const bool resolved = resolvedActions.contains(actionId);
                if (resolved) {
                    html += ChatTemplates::AGENT_ACTION_PROCESSED.arg(ctx->translate("ai.agent_action_processed"),
                                                                         desc.toHtmlEscaped());
                } else {
                    html += ChatTemplates::AGENT_APPROVAL_BLOCK.arg(ctx->translate("ai.agent_approval_required").arg(toolName.toHtmlEscaped()),
                                                                      desc.toHtmlEscaped(), actionId.toHtmlEscaped().replace('\'', "&#39;"),
                                                                      ctx->translate("ai.agent_approve"),
                                                                      ctx->translate("ai.agent_reject"));
                }
            } else if (type == "step_answer") {
                if (!hasCommittedFinalAnswer) {
                    QString answerHtml = renderAnswer(step["content"].toString(), index, ctx, actions);
                    if (step.value("streaming").toBool()) {
                        answerHtml += QStringLiteral(" <span style='color:#6de2bf; font-weight:bold;'>▌</span>");
                    }
                    html += ChatTemplates::AI_MESSAGE_CONTAINER.arg(answerHtml);
                }
            } else if (type == "final_answer") {
                QString answerHtml = renderAnswer(step["content"].toString(), index, ctx, actions);
                if (step.value("streaming").toBool()) {
                    answerHtml += QStringLiteral(" <span style='color:#6de2bf; font-weight:bold;'>▌</span>");
                }
                html += ChatTemplates::AI_MESSAGE_CONTAINER.arg(answerHtml);
            } else if (type == "error") {
                html += ChatTemplates::AI_MESSAGE_CONTAINER.arg("<span style='color:#ef4444;'>" + ctx->translate("ai.agent_error") + ": " + step["content"].toString().toHtmlEscaped() + "</span>");
            }
        }
        if (!cards.isEmpty() && progress.envelopeStatus == "completed") {
            const QString key = "suggest:" + QString::number(index);
            const auto prompt = ctx->translate("ai.activity_suggestion");
            if (actions) actions->insert(key, prompt);
            cards += "<p style='font-size:13px'>↳ " + actionLink(key, prompt) + "</p>";
        }
        if (!sources.isEmpty()) {
            cards += QStringLiteral("<p style='color:#a5b1c0;font-size:13px'><b>%1 (%2)</b><br>%3</p>")
                        .arg(ctx->translate("ai.activity_sources"), QString::number(sources.size()), sources.join("<br>"));
        }
        return html + cards;
    } else {
        QString attHtml;
        if (!attachments.isEmpty()) {
            QString innerAtt;
            for (const auto &v : attachments) {
                QString path = v.toString();
                if (path.endsWith(".png") || path.endsWith(".jpg") || path.endsWith(".jpeg")) {
                    const QString imageUrl = attachmentImageDataUrl(path);
                    if (imageUrl.isEmpty()) {
                        // The attachment could not be unsealed: show its name
                        // instead of a broken image.
                        innerAtt += ChatTemplates::FILE_ATTACHMENT
                                    .arg(QUrl::fromLocalFile(path).toString())
                                    .arg(QFileInfo(path).fileName());
                    } else {
                        innerAtt += ChatTemplates::IMAGE_ATTACHMENT.arg(path).arg(imageUrl);
                    }
                } else if (FileUtilities::isSealedAttachment(path)) {
                    // A sealed file is ciphertext on disk: a "file://" link
                    // would hand the OS handler garbage, so the name is shown
                    // without a link.
                    innerAtt += ChatTemplates::FILE_ATTACHMENT_SEALED.arg(QFileInfo(path).fileName());
                } else {
                    innerAtt += ChatTemplates::FILE_ATTACHMENT
                                .arg(QUrl::fromLocalFile(path).toString())
                                .arg(QFileInfo(path).fileName());
                }
            }
            attHtml = ChatTemplates::ATTACHMENT_CONTAINER.arg(innerAtt);
        }

        QString textHtml;
        if (!content.isEmpty()) {
            QString escaped = content.toHtmlEscaped();
            escaped.replace("\n", "<br>");
            textHtml = ChatTemplates::USER_TEXT_TABLE.arg(escaped);
        }
        
        QString footerHtml = ChatTemplates::USER_ACTION_FOOTER;
        QDateTime dt = QDateTime::fromString(timestamp, "yyyy-MM-dd HH:mm:ss"); // Default chat format
        QString dateStr;
        if (dt.isValid()) {
            dateStr = dt.toString("MMM d");
        } else {
            dateStr = timestamp;
        }
        footerHtml = footerHtml.arg(dateStr).arg(index);

        return ChatTemplates::USER_MESSAGE_CONTAINER.arg(attHtml).arg(textHtml).arg(footerHtml);
    }
}
