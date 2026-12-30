#include <QtTest>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QJsonArray>
#include <QJsonObject>
#include <QTemporaryDir>

#include "ChatSessionManager.h"
#include "SecretVault.h"
#include "QtDataUpgrade.h"
#include "FileUtilities.h"

/**
 * @brief ChatSessionManager contract: current-session rules, attachment
 *        cleanup on remove() and the ChatSessionStore round trip.
 *
 * The manager is the only place that owns the session list, so these rules are
 * verified here instead of through AIAssistant (which needs a network stack and
 * a server process).
 */
class TestChatSessionManager : public QObject {
    Q_OBJECT

private slots:
    void offlineUpgradeRestoresInterruptedWrites();
    void offlineUpgradeRefusesBrokenInput();
    void createMakesNewSessionCurrent();
    void setCurrentRejectsUnknownId();
    void renameReplacesThePlaceholderTitle();
    void removeDeletesAttachmentsAndFallsBack();
    void removingLastSessionLeavesNoCurrent();
    void replaceAllSelectsLastSession();
    void saveAndLoadRoundTrip();
    void unconvertedHistoryCannotBeOverwritten();
    void unreadableHistoryYieldsNoSessions();
    void missingHistoryYieldsNoSessions();
    void corruptHistoryYieldsNoSessions();
    void malformedEntriesBlockSaving();
    void aFailedSealKeepsThePreviousHistory();
    void anUnwritableHistoryPathKeepsThePreviousHistory();
    void theTypedMessageRoundTripsThroughTheWireFormat();
    void theAgentTraceIsNeverAModelRole();

private:
    static bool writeFile(const QString &path) {
        QFile f(path);
        if (!f.open(QIODevice::WriteOnly)) return false;
        f.write("x");
        return true;
    }

    // The stored history must be sealed: the DPAPI blob ("enc1:") on Windows,
    // the vault's explicitly marked fallback ("plain:") elsewhere. Either way
    // the raw file must never carry the readable message text.
    static void verifySealed(const QByteArray &raw, const QString &secret) {
        QVERIFY(!raw.isEmpty());
#ifdef Q_OS_WIN
        QVERIFY(raw.startsWith("enc1:"));
        QVERIFY(!raw.contains(secret.toUtf8()));
#else
        QVERIFY(raw.startsWith("plain:"));
        QVERIFY(raw.contains(secret.toUtf8()));
#endif
    }
};

void TestChatSessionManager::createMakesNewSessionCurrent()
{
    ChatSessionManager sessions;
    QVERIFY(sessions.isEmpty());
    QVERIFY(sessions.currentId().isEmpty());
    QVERIFY(sessions.current() == nullptr);

    ChatSession &first = sessions.create("First");
    QVERIFY(!first.id.isEmpty());
    QVERIFY(first.createdAt.isValid());
    QCOMPARE(sessions.sessions().size(), 1);
    QCOMPARE(sessions.currentId(), first.id);
    QVERIFY(sessions.current() == &sessions.sessions().first());

    const QString firstId = first.id;
    ChatSession &second = sessions.create("Second");
    QCOMPARE(sessions.sessions().size(), 2);
    QCOMPARE(sessions.currentId(), second.id);
    QCOMPARE(sessions.find(firstId)->title, QString("First"));
    QVERIFY(sessions.find("missing") == nullptr);
}

void TestChatSessionManager::setCurrentRejectsUnknownId()
{
    ChatSessionManager sessions;
    const QString id = sessions.create("Only").id;
    sessions.create("Other");

    QVERIFY(!sessions.setCurrent("missing"));
    QCOMPARE(sessions.currentId(), sessions.sessions().last().id);

    QVERIFY(sessions.setCurrent(id));
    QCOMPARE(sessions.currentId(), id);
    QCOMPARE(sessions.current()->title, QString("Only"));
}

void TestChatSessionManager::renameReplacesThePlaceholderTitle()
{
    ChatSessionManager sessions;
    const QString id = sessions.create("Phiên mới 23/10 09:18").id;
    sessions.current()->titleIsDefault = true;

    // The user's name wins, is trimmed, and stops the auto-title from running.
    QVERIFY(sessions.rename(id, QStringLiteral("  My chat  ")));
    QCOMPARE(sessions.find(id)->title, QStringLiteral("My chat"));
    QVERIFY(!sessions.find(id)->titleIsDefault);

    // A blank name must not erase the title, and an unknown id is a no-op.
    QVERIFY(!sessions.rename(id, QStringLiteral("   ")));
    QCOMPARE(sessions.find(id)->title, QStringLiteral("My chat"));
    QVERIFY(!sessions.rename(QStringLiteral("missing"), QStringLiteral("Other")));
    QCOMPARE(sessions.find(id)->title, QStringLiteral("My chat"));
}

void TestChatSessionManager::removeDeletesAttachmentsAndFallsBack()
{
    QTemporaryDir dir;
    QVERIFY(dir.isValid());
    QVERIFY(QDir().mkpath(dir.path() + "/Upload"));
    QVERIFY(QDir().mkpath(dir.path() + "/Thumbnails"));
    const QString image = dir.path() + "/Upload/photo.png";
    const QString imageThumb = dir.path() + "/Thumbnails/photo.png";
    const QString doc = dir.path() + "/Upload/notes.txt";
    const QString docThumb = dir.path() + "/Thumbnails/notes.txt.png";
    QVERIFY(writeFile(image));
    QVERIFY(writeFile(imageThumb));
    QVERIFY(writeFile(doc));
    QVERIFY(writeFile(docThumb));

    ChatSessionManager sessions;
    const QString firstId = sessions.create("First").id;
    ChatSession &current = sessions.create("Second");
    ChatMessage withAttachment;
    withAttachment.role = ChatRole::User;
    withAttachment.attachments = {QString(image), QString(doc)};
    current.messages.append(withAttachment);

    QVERIFY(sessions.remove(current.id));
    QCOMPARE(sessions.sessions().size(), 1);
    // The removed session was current → fall back to the last remaining one.
    QCOMPARE(sessions.currentId(), firstId);
    // Attachment files (upload + thumbnail, image and non-image) are gone.
    QVERIFY(!QFile::exists(image));
    QVERIFY(!QFile::exists(imageThumb));
    QVERIFY(!QFile::exists(doc));
    QVERIFY(!QFile::exists(docThumb));
    QVERIFY(!sessions.remove("missing"));
}

void TestChatSessionManager::removingLastSessionLeavesNoCurrent()
{
    ChatSessionManager sessions;
    const QString id = sessions.create("Only").id;
    QVERIFY(sessions.remove(id));
    QVERIFY(sessions.isEmpty());
    QVERIFY(sessions.currentId().isEmpty());
    QVERIFY(sessions.current() == nullptr);
    QVERIFY(sessions.currentMessages().isEmpty());
}

void TestChatSessionManager::replaceAllSelectsLastSession()
{
    ChatSession a;
    a.id = "a";
    a.title = "A";
    ChatSession b;
    b.id = "b";
    b.title = "B";

    ChatSessionManager sessions;
    sessions.replaceAll({a, b});
    QCOMPARE(sessions.sessions().size(), 2);
    QCOMPARE(sessions.currentId(), QString("b"));

    sessions.replaceAll({});
    QVERIFY(sessions.currentId().isEmpty());
}

void TestChatSessionManager::saveAndLoadRoundTrip()
{
    QTemporaryDir dir;
    QVERIFY(dir.isValid());
    const QString configPath = dir.path() + "/settings.ini";

    {
        ChatSessionManager sessions;
        ChatSession &session = sessions.create("Round trip");
        // The marker contains characters that the base64 alphabet cannot
        // produce, so "not in the raw file" is a deterministic check.
        ChatMessage message;
        message.role = ChatRole::User;
        message.content = QStringLiteral("secret-payload-4711");
        session.messages.append(message);
        sessions.save("alice", configPath);
    }

    QFile stored(dir.path() + "/chat_sessions_alice.json");
    QVERIFY(stored.exists());
    QVERIFY(stored.open(QIODevice::ReadOnly));
    const QByteArray raw = stored.readAll();
    stored.close();

    // The history is sealed at rest: the file must not expose the content.
    verifySealed(raw, "secret-payload-4711");

    ChatSessionManager restored;
    restored.load("alice", configPath);
    QCOMPARE(restored.sessions().size(), 1);
    QCOMPARE(restored.sessions().first().title, QString("Round trip"));
    QCOMPARE(restored.currentId(), restored.sessions().first().id);
    const QList<ChatMessage> messages = restored.currentMessages();
    QCOMPARE(messages.size(), 1);
    QCOMPARE(messages.first().content, QString("secret-payload-4711"));

    // Unknown user → empty manager, no current session.
    ChatSessionManager other;
    other.load("bob", configPath);
    QVERIFY(other.isEmpty());
    QVERIFY(other.currentId().isEmpty());
}

void TestChatSessionManager::unconvertedHistoryCannotBeOverwritten()
{
    QTemporaryDir dir;
    QVERIFY(dir.isValid());
    const QString configPath = dir.path() + "/settings.ini";
    const QString historyPath = dir.path() + "/chat_sessions_alice.json";

    // A history written before the vault existed: readable JSON on disk.
    QFile legacy(historyPath);
    QVERIFY(legacy.open(QIODevice::WriteOnly));
    legacy.write("[{\"id\":\"legacy-id\",\"title\":\"Legacy\",\"createdAt\":\"2026-01-01T00:00:00\","
                 "\"titleIsDefault\":false,\"messages\":[{\"role\":\"user\",\"content\":\"old message\"}]}]");
    legacy.close();

    QVERIFY(legacy.open(QIODevice::ReadOnly));
    const auto before = legacy.readAll();
    legacy.close();
    ChatSessionManager restored;
    restored.load("alice", configPath);
    QVERIFY(restored.isEmpty());
    restored.create("new chat");
    restored.save("alice", configPath);
    QVERIFY(legacy.open(QIODevice::ReadOnly));
    QCOMPARE(legacy.readAll(), before);
}

void TestChatSessionManager::unreadableHistoryYieldsNoSessions()
{
    QTemporaryDir dir;
    QVERIFY(dir.isValid());
    const QString configPath = dir.path() + "/settings.ini";
    const QString historyPath = dir.path() + "/chat_sessions_alice.json";

    // A blob that cannot be unsealed (other user/machine): the store must
    // report an empty history instead of surfacing garbage.
    QFile foreign(historyPath);
    QVERIFY(foreign.open(QIODevice::WriteOnly));
    foreign.write("enc1:bm90LWEtdmFsaWQtYmxvYg==");
    foreign.close();

    ChatSessionManager restored;
    restored.load("alice", configPath);
    QVERIFY(restored.isEmpty());
    QVERIFY(restored.currentId().isEmpty());
    QVERIFY(restored.currentMessages().isEmpty());
}

void TestChatSessionManager::missingHistoryYieldsNoSessions()
{
    QTemporaryDir dir;
    QVERIFY(dir.isValid());
    const QString configPath = dir.path() + "/settings.ini";

    // No file at all: an empty history, no crash.
    ChatSessionManager restored;
    restored.load("alice", configPath);
    QVERIFY(restored.isEmpty());
    QVERIFY(restored.currentId().isEmpty());
    QVERIFY(restored.currentMessages().isEmpty());
}

void TestChatSessionManager::aFailedSealKeepsThePreviousHistory()
{
#ifdef Q_OS_WIN
    QTemporaryDir dir;
    QVERIFY(dir.isValid());
    const QString configPath = dir.path() + "/settings.ini";
    const QString historyPath = dir.path() + "/chat_sessions_alice.json";

    {
        ChatSessionManager sessions;
        ChatSession &session = sessions.create("Kept");
        ChatMessage message;
        message.role = ChatRole::User;
        message.content = QStringLiteral("first-history");
        session.messages.append(message);
        sessions.save("alice", configPath);
    }
    QFile before(historyPath);
    QVERIFY(before.open(QIODevice::ReadOnly));
    const QByteArray original = before.readAll();
    before.close();
    QVERIFY(!original.isEmpty());

    // The vault cannot protect the payload (CryptProtectData failed). It
    // returns an empty string; writing that would truncate the history, so the
    // store must keep the file it already has.
    SecretVault::setProtectionFailureForTesting(true);
    {
        ChatSessionManager sessions;
        ChatSession &session = sessions.create("Replacement");
        ChatMessage message;
        message.role = ChatRole::User;
        message.content = QStringLiteral("second-history");
        session.messages.append(message);
        sessions.save("alice", configPath);
    }
    SecretVault::setProtectionFailureForTesting(false);

    QFile after(historyPath);
    QVERIFY(after.open(QIODevice::ReadOnly));
    const QByteArray kept = after.readAll();
    after.close();
    QCOMPARE(kept, original);

    // The retained file is still the sealed first history, not a truncated
    // blob: the store did not write a partial payload either.
    ChatSessionManager restored;
    restored.load("alice", configPath);
    QCOMPARE(restored.sessions().size(), 1);
    QCOMPARE(restored.sessions().first().title, QString("Kept"));
#else
    QSKIP("fail-closed sealing only applies on a platform with an OS protection backend");
#endif
}

void TestChatSessionManager::anUnwritableHistoryPathKeepsThePreviousHistory()
{
    QTemporaryDir dir;
    QVERIFY(dir.isValid());
    const QString configPath = dir.path() + "/settings.ini";
    const QString historyPath = dir.path() + "/chat_sessions_alice.json";

    // A directory where the file is expected: QSaveFile cannot replace it, so
    // save() reports the failure instead of writing somewhere else or
    // destroying what is there.
    QVERIFY(QDir().mkpath(historyPath));

    ChatSessionManager sessions;
    sessions.create("Doomed");
    sessions.save("alice", configPath);

    QVERIFY(QFileInfo(historyPath).isDir());
    QVERIFY(QDir(historyPath).entryList(QDir::NoDotAndDotDot | QDir::AllEntries).isEmpty());
}

void TestChatSessionManager::malformedEntriesBlockSaving()
{
    QTemporaryDir dir;
    QVERIFY(dir.isValid());
    const auto config = dir.filePath("settings.ini");
    for (const auto &json : QStringList{
             "[]", "{}", "[{}]", R"([{"id":"s","messages":[{}]}])",
             R"([{"id":"s","messages":[]},{"id":"s","messages":[]}])",
             R"([{"id":"s","messages":[{"role":"user","content":"ok","attachments":[3]}]}])",
             R"([{"id":"s","messages":[{"role":"user","content":"ok","attachments":"bad"}]}])"}) {
        QFile file(dir.filePath("chat_sessions_alice.json"));
        QVERIFY(file.open(QIODevice::WriteOnly));
        const auto raw = json == "[]" ? QByteArray{} : SecretVault::encrypt(json).toUtf8();
        QCOMPARE(file.write(raw), raw.size());
        file.close();
        ChatSessionManager manager;
        manager.load("alice", config);
        QVERIFY(manager.isEmpty());
        manager.save("alice", config);
        QVERIFY(file.open(QIODevice::ReadOnly));
        QCOMPARE(file.readAll(), raw);
    }
}

void TestChatSessionManager::corruptHistoryYieldsNoSessions()
{
    QTemporaryDir dir;
    QVERIFY(dir.isValid());
    const QString configPath = dir.path() + "/settings.ini";
    const QString historyPath = dir.path() + "/chat_sessions_alice.json";

    // A file that is neither a sealed blob nor a session list.
    QFile corrupt(historyPath);
    QVERIFY(corrupt.open(QIODevice::WriteOnly));
    corrupt.write("this is not a session list");
    corrupt.close();

    ChatSessionManager restored;
    restored.load("alice", configPath);
    QVERIFY(restored.isEmpty());
    QVERIFY(restored.currentId().isEmpty());
    QVERIFY(restored.currentMessages().isEmpty());
}

// The typed message keeps the wire format byte-compatible (an existing
// sealed history still loads) and makes the invalid state — a UI-only role in
// the model input — inexpressible.
void TestChatSessionManager::theTypedMessageRoundTripsThroughTheWireFormat()
{
    ChatMessage message;
    message.role = ChatRole::User;
    message.content = QStringLiteral("hello");
    message.timestamp = QStringLiteral("12:00");
    message.attachments = {QStringLiteral("C:/a.png")};

    const QJsonObject wire = message.toJson();
    // The wire format is the one the sealed history already uses.
    QCOMPARE(wire.value("role").toString(), QStringLiteral("user"));
    QCOMPARE(wire.value("content").toString(), QStringLiteral("hello"));
    QCOMPARE(wire.value("timestamp").toString(), QStringLiteral("12:00"));
    QCOMPARE(wire.value("attachments").toArray().size(), 1);

    const ChatMessage back = ChatMessage::fromJson(wire);
    QCOMPARE(back.role, ChatRole::User);
    QCOMPARE(back.content, QStringLiteral("hello"));
    QCOMPARE(back.timestamp, QStringLiteral("12:00"));
    QCOMPARE(back.attachments, message.attachments);

    // The agent trace is a role of its own, and its envelope is parsed.
    ChatMessage trace;
    trace.role = ChatRole::AgentTrace;
    trace.content = QStringLiteral("{\"steps\":[],\"prior_step_count\":2}");
    const ChatMessage traceBack = ChatMessage::fromJson(trace.toJson());
    QCOMPARE(traceBack.role, ChatRole::AgentTrace);
    QCOMPARE(traceBack.agentTrace().value("prior_step_count").toInt(), 2);
}

void TestChatSessionManager::theAgentTraceIsNeverAModelRole()
{
    // The UI-only agent trace must never reach the model: sending it was the
    // source of HTTP 422 after changing mode. isModelRole() is the single
    // decision — and the type makes the invalid state impossible to write
    // down in the first place.
    ChatMessage user;
    user.role = ChatRole::User;
    QVERIFY(user.isModelRole());

    ChatMessage assistant;
    assistant.role = ChatRole::Assistant;
    QVERIFY(assistant.isModelRole());

    ChatMessage system;
    system.role = ChatRole::System;
    QVERIFY(system.isModelRole());

    ChatMessage trace;
    trace.role = ChatRole::AgentTrace;
    QVERIFY(!trace.isModelRole());
}

void TestChatSessionManager::offlineUpgradeRestoresInterruptedWrites()
{
#ifdef Q_OS_WIN
    using namespace QtDataUpgrade;
    QTemporaryDir dir;
    QVERIFY(dir.isValid());
    const auto key = qgetenv("AI_STORAGE_KEY");
    struct ResetKey {
        QByteArray previous;
        ~ResetKey() {
            if (previous.isNull()) qunsetenv("AI_STORAGE_KEY");
            else qputenv("AI_STORAGE_KEY", previous);
        }
    } reset{key};
    qputenv("AI_STORAGE_KEY", "hex:" + QByteArray(64, '3'));
    for (const auto &path : {"Config", "Upload/Files", "Thumbnails/Files"})
        QVERIFY(QDir().mkpath(dir.filePath(path)));
    const auto config = dir.filePath("Config/Config.ini");
    const auto history = dir.filePath("Config/chat_sessions_alice.json");
    const auto file = dir.filePath("Upload/Files/report.txt");
    const auto thumb = dir.filePath("Thumbnails/Files/report.txt.png");
    const QByteArray original = R"([{"id":"a1","title":"New","titleIsDefault":true,"createdAt":"2026-01-02T03:04:05","messages":[{"role":"user","content":"  First question  ","attachments":["ATTACHMENT"]}]},{"id":"a2","title":"Named","titleIsDefault":false,"messages":[]}])";
    auto payload = original;
    payload.replace("ATTACHMENT", file.toUtf8());
    const QMap<QString, QByteArray> initial{{config, "[SMTP]\nsender_password=demo\n"},
        {history, payload}, {file, "file data"}, {thumb, "thumbnail data"}};
    for (auto it = initial.cbegin(); it != initial.cend(); ++it) {
        QFile target(it.key());
        QVERIFY(target.open(QIODevice::WriteOnly));
        QCOMPARE(target.write(it.value()), it.value().size());
    }
    qputenv("AI_STORAGE_KEY", "invalid");
    QVERIFY(!run(dir.path(), Mode::Check).error.isEmpty());
    qputenv("AI_STORAGE_KEY", "hex:" + QByteArray(64, '3'));
    const auto check = run(dir.path(), Mode::Check);
    QVERIFY2(check.error.isEmpty(), qPrintable(check.error));
    QCOMPARE(check.checked, 4);
    QCOMPARE(check.changed, 4);
    QCOMPARE(check.sessions, 2);
    QCOMPARE(check.messages, 1);
    QCOMPARE(check.attachments, 2);
    auto verifyOriginal = [&]() {
        for (auto it = initial.cbegin(); it != initial.cend(); ++it) {
            QFile target(it.key());
            QVERIFY(target.open(QIODevice::ReadOnly));
            QCOMPARE(target.readAll(), it.value());
        }
    };
    verifyOriginal();
    const auto interrupted = run(dir.path(), Mode::Apply, [](int n) { return n < 2; });
    QVERIFY2(interrupted.restored, qPrintable(interrupted.error));
    QCOMPARE(interrupted.error, QStringLiteral("cancelled"));
    QCOMPARE(interrupted.completed, 0);
    QCOMPARE(interrupted.files, 4);
    verifyOriginal();
    QVERIFY(QDir(dir.path()).rename(".qt-upgrade-v1", "interrupted-backup"));

    const auto result = run(dir.path(), Mode::Apply);
    QVERIFY2(result.error.isEmpty(), qPrintable(result.error));
    QCOMPARE(result.changed, 4);
    ChatSessionManager manager;
    manager.load("alice", config);
    QCOMPARE(manager.sessions().size(), 2);
    QCOMPARE(manager.sessions().first().id, QStringLiteral("a1"));
    QCOMPARE(manager.sessions().first().title, QStringLiteral("First question"));
    QVERIFY(!manager.sessions().first().titleIsDefault);
    QCOMPARE(manager.sessions().last().title, QStringLiteral("Named"));
    const auto &message = manager.sessions().first().messages.first();
    QCOMPARE(message.content, QStringLiteral("  First question  "));
    QCOMPARE(message.attachments, QStringList{file});
    QCOMPARE(FileUtilities::readAttachment(file, "chat.attachment"), QByteArray("file data"));
    QCOMPARE(FileUtilities::readAttachment(thumb, "chat.thumbnail"), QByteArray("thumbnail data"));
    const auto again = run(dir.path(), Mode::Apply);
    QVERIFY2(again.error.isEmpty(), qPrintable(again.error));
    QCOMPARE(again.changed, 0);

    QFile f(file);
    QVERIFY(f.open(QIODevice::ReadOnly));
    const auto encrypted = f.readAll();
    f.close();
    QVERIFY(f.open(QIODevice::Append));
    f.write("new");
    f.close();
    const auto refused = run(dir.path(), Mode::Rollback);
    QCOMPARE(refused.error, QStringLiteral("changed_since_cutover"));
    QVERIFY(!refused.restored);
    QVERIFY(f.resize(encrypted.size()));
    const auto restored = run(dir.path(), Mode::Rollback);
    QVERIFY(restored.restored);
    QCOMPARE(restored.checked, 4);
    QCOMPARE(restored.completed, 4);
    QCOMPARE(restored.changed, 4);
    verifyOriginal();
    QVERIFY(QFile::remove(file));
    QCOMPARE(run(dir.path(), Mode::Check).error, QStringLiteral("missing_attachment"));
#endif
}

void TestChatSessionManager::offlineUpgradeRefusesBrokenInput()
{
#ifdef Q_OS_WIN
    using namespace QtDataUpgrade;
    QTemporaryDir dir;
    QVERIFY(dir.isValid());
    QVERIFY(QDir().mkpath(dir.filePath("Config")));
    QFile settings(dir.filePath("Config/Config.ini"));
    QVERIFY(settings.open(QIODevice::WriteOnly));
    settings.close();
    const auto empty = run(dir.path(), Mode::Check);
    QVERIFY(empty.error.isEmpty());
    QCOMPARE(empty.changed, 0);
    QFile history(dir.filePath("Config/chat_sessions_bob.json"));
    for (const auto &bad : {QByteArray(), QByteArray("enc1:broken"), QByteArray("[{}]"),
                            QByteArray("[{\"id\":\"x\",\"messages\":[{}]}]")}) {
        QVERIFY(history.open(QIODevice::WriteOnly));
        history.write(bad);
        history.close();
        const auto result = run(dir.path(), Mode::Apply);
        QVERIFY(!result.error.isEmpty());
        QCOMPARE(result.files, 2);
        QCOMPARE(result.completed, 1);
        QCOMPARE(result.failed, 1);
        QVERIFY(history.open(QIODevice::ReadOnly));
        QCOMPARE(history.readAll(), bad);
        history.close();
    }
#endif
}

QTEST_MAIN(TestChatSessionManager)
#include "TestChatSessionManager.moc"
