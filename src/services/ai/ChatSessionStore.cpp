#include "ChatSessionStore.h"

#include "SecretVault.h"

#include <QDebug>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QJsonArray>
#include <QJsonDocument>
#include <QSaveFile>
#include <QSet>
#include <QUuid>

namespace ChatSessionStore {

void save(const QList<ChatSession> &sessions, const QString &username,
          const QString &configFilePath)
{
    QJsonArray sessionArray;
    for (const auto &session : sessions) {
        QJsonObject sessionObject;
        sessionObject["id"] = session.id;
        sessionObject["title"] = session.title;
        sessionObject["createdAt"] = session.createdAt.toString(Qt::ISODate);
        sessionObject["titleIsDefault"] = session.titleIsDefault;

        QJsonArray messages;
        for (const auto &message : session.messages) {
            messages.append(message.toJson());
        }
        sessionObject["messages"] = messages;
        sessionArray.append(sessionObject);
    }

    // The chat history is sealed with the OS vault (DPAPI on Windows) before
    // it reaches the disk: the file must never hold readable content.
    const QByteArray payload = QJsonDocument(sessionArray).toJson();
    const QString sealed = SecretVault::encrypt(QString::fromUtf8(payload));

    // Fail closed on the *write* as well: the vault returns an empty string
    // when the platform cannot protect the payload (no OS backend) and on
    // Windows when CryptProtectData fails. Writing that empty string would
    // truncate the existing history and lose it — the opposite of what the
    // vault's contract asks for. The previous file is kept instead.
    if (sealed.isEmpty()) {
        qWarning() << "ChatSessionStore: the vault could not seal the chat "
                      "history; the previous history was kept unchanged.";
        return;
    }

    const QByteArray blob = sealed.toUtf8();
    // QSaveFile writes to a temporary file next to the target and renames it
    // into place on commit(). That is the property this write needs: a crash,
    // a full disk or a short write leaves the *previous* history untouched
    // instead of a truncated one. Plain QFile + Truncate destroyed the old
    // file before the new payload was known to be intact.
    QSaveFile file(sessionsPath(username, configFilePath));
    const bool written = file.open(QIODevice::WriteOnly)
                         && file.write(blob) == blob.size()
                         && file.commit();
    if (!written) {
        // commit() already discarded the temporary file; the history on disk
        // is the one from the previous successful save.
        qWarning() << "ChatSessionStore: the chat history could not be written "
                      "in full; the previous history was kept unchanged.";
    }
}

std::optional<QList<ChatSession>> load(const QString &username, const QString &configFilePath)
{
    QList<ChatSession> sessions;
    QFile file(sessionsPath(username, configFilePath));
    if (!file.exists()) return sessions;
    if (!file.open(QIODevice::ReadOnly)) return std::nullopt;
    const QByteArray raw = file.readAll();
    if (file.error() != QFileDevice::NoError) return std::nullopt;
    const QString plain = SecretVault::decrypt(QString::fromUtf8(raw));
    const QJsonDocument document = QJsonDocument::fromJson(plain.toUtf8());
    if (!document.isArray()) {
        qWarning() << "ChatSessionStore: unreadable history, saving disabled until recovery.";
        return std::nullopt;
    }

    QSet<QString> ids;
    const QJsonArray sessionArray = document.array();
    for (const auto &value : sessionArray) {
        const QJsonObject sessionObject = value.toObject();
        ChatSession session;
        session.id = sessionObject["id"].toString();
        if (session.id.isEmpty() || ids.contains(session.id) || !sessionObject["messages"].isArray())
            return std::nullopt;
        ids.insert(session.id);
        session.title = sessionObject["title"].toString();
        session.createdAt = QDateTime::fromString(sessionObject["createdAt"].toString(), Qt::ISODate);
        session.titleIsDefault = sessionObject["titleIsDefault"].toBool();
        for (const auto &message : sessionObject["messages"].toArray()) {
            const auto object = message.toObject();
            const auto parsed = ChatMessage::fromJson(object);
            if (object["role"] != parsed.roleName() || !object["content"].isString()
                || (object.contains("attachments") && !object["attachments"].isArray()))
                return std::nullopt;
            for (const auto &item : object["attachments"].toArray())
                if (!item.isString()) return std::nullopt;
            session.messages.append(parsed);
        }
        sessions.append(session);
    }

    return sessions;
}

QString generateSessionId()
{
    return QUuid::createUuid().toString(QUuid::WithoutBraces);
}

QString sessionsPath(const QString &username, const QString &configFilePath)
{
    QString currentUser = username;
    if (currentUser.isEmpty()) currentUser = "default";

    const QString dir = QFileInfo(configFilePath).absolutePath() + "/";
    QDir().mkpath(dir);
    return dir + "chat_sessions_" + currentUser + ".json";
}

}
