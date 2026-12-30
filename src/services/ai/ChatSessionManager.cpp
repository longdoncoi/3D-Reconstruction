#include "ChatSessionManager.h"

#include "ChatSessionStore.h"

#include <QDateTime>
#include <QFile>

ChatSession *ChatSessionManager::find(const QString &id)
{
    for (auto &session : m_sessions) {
        if (session.id == id) return &session;
    }
    return nullptr;
}

ChatSession *ChatSessionManager::current()
{
    return find(m_currentId);
}

QList<ChatMessage> ChatSessionManager::currentMessages() const
{
    for (const auto &session : m_sessions) {
        if (session.id == m_currentId) return session.messages;
    }
    return {};
}

ChatSession &ChatSessionManager::create(const QString &title)
{
    ChatSession session;
    session.id        = ChatSessionStore::generateSessionId();
    session.title     = title;
    session.createdAt = QDateTime::currentDateTime();
    m_sessions.append(session);
    m_currentId = session.id;
    return m_sessions.last();
}

bool ChatSessionManager::setCurrent(const QString &id)
{
    if (!find(id)) return false;
    m_currentId = id;
    return true;
}

bool ChatSessionManager::remove(const QString &id)
{
    for (int i = 0; i < m_sessions.size(); ++i) {
        if (m_sessions[i].id != id) continue;

        // Capture before removeAt(): `id` may alias the string inside the very
        // element that is about to be destroyed.
        const bool wasCurrent = (m_currentId == id);

        // Physical cleanup of the session's attachments (upload + thumbnail).
        for (const ChatMessage &message : m_sessions[i].messages) {
            for (const QString &path : message.attachments) {
                QFile::remove(path);
                QString thumbPath = path;
                thumbPath.replace("/Upload/", "/Thumbnails/");
                if (!path.endsWith(".png") && !path.endsWith(".jpg") && !path.endsWith(".jpeg")) {
                    thumbPath += ".png";
                }
                QFile::remove(thumbPath);
            }
        }

        m_sessions.removeAt(i);
        if (wasCurrent) selectLastAsCurrent();
        return true;
    }
    return false;
}

bool ChatSessionManager::rename(const QString &id, const QString &title)
{
    ChatSession *session = find(id);
    if (!session) return false;

    const QString trimmed = title.trimmed();
    if (trimmed.isEmpty()) return false;

    session->title = trimmed;
    session->titleIsDefault = false;
    return true;
}

void ChatSessionManager::replaceAll(QList<ChatSession> sessions)
{
    m_sessions = std::move(sessions);
    selectLastAsCurrent();
}

void ChatSessionManager::load(const QString &username, const QString &configFilePath)
{
    auto sessions = ChatSessionStore::load(username, configFilePath);
    m_saveEnabled = sessions.has_value();
    replaceAll(sessions ? std::move(*sessions) : QList<ChatSession>());
}

void ChatSessionManager::save(const QString &username, const QString &configFilePath) const
{
    if (m_saveEnabled) ChatSessionStore::save(m_sessions, username, configFilePath);
}

void ChatSessionManager::selectLastAsCurrent()
{
    m_currentId = m_sessions.isEmpty() ? QString() : m_sessions.last().id;
}
