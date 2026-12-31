#include "QtDataUpgrade.h"

#include "AIConstants.h"
#include "AtRestCipher.h"
#include "ChatMessage.h"
#include "CryptoUtils.h"
#include "FileUtilities.h"
#include "SecretVault.h"
#include "UserSettingsStore.h"

#include <QCryptographicHash>
#include <QDir>
#include <QDirIterator>
#include <QFile>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QLockFile>
#include <QSaveFile>
#include <QSettings>
#include <QTemporaryDir>
#include <QSet>

namespace QtDataUpgrade {
namespace {

void require(bool ok, const char *reason)
{
    if (!ok) throw QString::fromLatin1(reason);
}

QByteArray readFile(const QString &path)
{
    QFile file(path);
    require(file.open(QIODevice::ReadOnly), "read");
    const auto data = file.readAll();
    require(file.error() == QFileDevice::NoError && data.size() == file.size(), "incomplete_read");
    return data;
}

void writeFile(const QString &path, const QByteArray &data)
{
    QSaveFile file(path);
    require(file.open(QIODevice::WriteOnly) && file.write(data) == data.size() && file.commit(), "write");
    require(readFile(path) == data, "verification");
}

QString digest(const QByteArray &data)
{
    return QString::fromLatin1(QCryptographicHash::hash(data, QCryptographicHash::Sha256).toHex());
}

QString seal(const QString &text)
{
    const QString value = SecretVault::encrypt(text);
    require(!value.isEmpty() && SecretVault::protectionOf(value) == SecretVault::Protection::Protected
            && SecretVault::decrypt(value) == text, "vault");
    return value;
}

QString unseal(const QString &value)
{
    const auto plain = SecretVault::decrypt(value);
    require(!plain.isEmpty(), "unreadable_envelope");
    return plain;
}

QString convertSecret(QString value)
{
    if (value.isEmpty()) return {};
    if (value.startsWith("enc1:")) {
        unseal(value);
        return value;
    }
    if (value.startsWith("plain:")) value.remove(0, 6);
    return value.isEmpty() ? QString() : seal(value);
}

using Settings = QMap<QString, QVariant>;

Settings readSettings(const QString &path)
{
    QSettings source(path, QSettings::IniFormat);
    source.setFallbacksEnabled(false);
    Settings values;
    for (const auto &name : source.allKeys()) values.insert(name, source.value(name));
    require(source.status() == QSettings::NoError, "invalid_settings");
    return values;
}

QByteArray configuration(const QString &path, const QByteArray &original, Result &result)
{
    const auto input = readSettings(path);
    // A missing key never appears in allKeys(), but the login store loads
    // every name in this list, including accounts with no password field.
    for (const auto &user : input.value("Users/usernames").toStringList()) {
        const auto hash = input.value("User_" + user + "/password_hash").toString();
        require(CryptoUtils::isModernPasswordHash(hash), "password_reset_required");
    }
    auto next = input;
    for (auto it = input.cbegin(); it != input.cend(); ++it) {
        const auto name = it.key();
        const auto field = name.section('/', -1);
        const bool user = name.startsWith("User_") && name.count('/') == 1;
        if (user && field == "password_hash")
            require(CryptoUtils::isModernPasswordHash(it.value().toString()), "password_reset_required");
        if (user && field.startsWith("pref_") && UserSettingsStore::isSecretKey(field.mid(5))) {
            const auto dest = name.section('/', 0, 0) + "/secret_" + field.mid(5);
            const auto plain = it.value().toString();
            if (!plain.isEmpty()) {
                const auto current = next.value(dest).toString();
                if (current.isEmpty()) next[dest] = seal(plain);
                else require(unseal(current) == plain, "conflicting_secret");
                if (current.isEmpty()) ++result.secrets;
            }
            next.remove(name);
        } else if (name == "SMTP/sender_password" || (user && (field.startsWith("secret_") || field == "license_key"))) {
            const auto value = next.value(name).toString();
            if (!value.isEmpty()) {
                next[name] = convertSecret(value);
                ++result.secrets;
            }
        }
    }
    const QString inventory = "LicenseKeys/keys";
    QStringList keys;
    for (const auto &entry : input.value(inventory).toStringList()) {
        const auto protectedKey = convertSecret(entry);
        const auto key = unseal(protectedKey);
        require(!key.contains('/') && !key.contains('\\'), "invalid_license");
        const auto bucket = CryptoUtils::sha256Hex(key);
        for (const QString &suffix : {QStringLiteral("_used"), QStringLiteral("_user")}) {
            const auto old = "LicenseKeys/" + key + suffix;
            const auto dest = "LicenseKeys/" + bucket + suffix;
            if (!input.contains(old)) continue;
            require(!input.contains(dest) || input[old] == input[dest], "license_conflict");
            next[dest] = input[old];
            next.remove(old);
        }
        keys.append(protectedKey);
        ++result.licenses;
    }
    if (input.contains(inventory)) next[inventory] = keys;
    if (input == next) return original;
    QTemporaryDir staging;
    require(staging.isValid(), "settings_staging");
    const auto target = staging.filePath("converted.ini");
    {
        QSettings output(target, QSettings::IniFormat);
        for (auto it = next.cbegin(); it != next.cend(); ++it) output.setValue(it.key(), it.value());
        output.sync();
        require(output.status() == QSettings::NoError, "settings_write");
    }
    require(readSettings(target) == next, "settings_mismatch");
    return readFile(target);
}

QByteArray history(const QDir &root, const QByteArray &raw, Result &result, const QSet<QString> &files)
{
    auto text = QString::fromUtf8(raw);
    require(text.toUtf8() == raw, "history_encoding");
    const bool protectedFile = text.startsWith("enc1:");
    if (protectedFile) text = unseal(text);
    else if (text.startsWith("plain:")) text.remove(0, 6);
    const auto doc = QJsonDocument::fromJson(text.toUtf8());
    require(doc.isArray(), "invalid_history");
    auto sessions = doc.array();
    QSet<QString> ids;
    bool changed = !protectedFile;
    for (qsizetype i = 0; i < sessions.size(); ++i) {
        auto session = sessions.at(i).toObject();
        const auto id = session["id"].toString();
        require(!id.isEmpty() && !ids.contains(id) && session["messages"].isArray(), "invalid_session");
        ids.insert(id);
        ++result.sessions;
        for (const auto &value : session["messages"].toArray()) {
            const auto object = value.toObject();
            const auto message = ChatMessage::fromJson(object);
            require(object["role"] == message.roleName() && object["content"].isString()
                    && (!object.contains("attachments") || object["attachments"].isArray()), "invalid_message");
            for (const auto &file : object["attachments"].toArray()) {
                const auto relative = root.relativeFilePath(QDir::fromNativeSeparators(file.toString()));
                require(relative.startsWith("Upload/") && files.contains(relative), "missing_attachment");
            }
            ++result.messages;
            if (!session["titleIsDefault"].toBool() || message.role != ChatRole::User) continue;
            const auto prompt = message.content.trimmed();
            if (prompt.isEmpty()) continue;
            constexpr auto limit = AppConstants::Chat::SESSION_TITLE_MAX_LENGTH;
            session["title"] = prompt.left(limit) + (prompt.size() > limit ? "..." : "");
            session["titleIsDefault"] = false;
            sessions[i] = session;
            changed = true;
        }
    }
    if (!changed) return raw;
    return seal(QString::fromUtf8(QJsonDocument(sessions).toJson(QJsonDocument::Compact))).toUtf8();
}

QByteArray attachment(const QByteArray &raw, bool thumbnail)
{
    require(!raw.isEmpty(), "empty_attachment");
    const auto context = QString::fromLatin1(thumbnail ? FileUtilities::ThumbnailContext : FileUtilities::AttachmentContext);
    if (AtRestCipher::isSealed(raw)) {
        require(!AtRestCipher::open(raw, context).isEmpty(), "unreadable_attachment");
        return raw;
    }
    const auto result = AtRestCipher::seal(raw, context);
    require(AtRestCipher::isSealed(result) && AtRestCipher::open(result, context) == raw, "attachment_mismatch");
    return result;
}

// Never follow a shortcut out of the frozen profile or restore a different root.
QString checkedPath(const QDir &root, const QString &relative)
{
    const auto path = root.filePath(relative);
    QFileInfo info(path);
    require(!relative.isEmpty() && !relative.split('/').contains("..") && !relative.contains(':')
            && !relative.contains('\\') && !QDir::isAbsolutePath(relative)
            && !info.isSymLink() && !info.isJunction() && info.isFile()
            && info.canonicalFilePath() == QDir::cleanPath(path), "unsafe_path");
    return path;
}

QSet<QString> inventory(const QDir &root)
{
    QSet<QString> files;
    // The avatar editor reads plain image files. Only chat uploads and
    // previews under the FileUtilities directories use the at-rest cipher.
    for (const auto &name : {"Config", "Upload/Files", "Upload/Images",
                             "Thumbnails/Files", "Thumbnails/Images"}) {
        QDir dir(root.filePath(name));
        if (!dir.exists() && dir.dirName() != "Config") continue;
        require(dir.isReadable() && dir.canonicalPath() == dir.absolutePath(), "unsafe_directory");
        QDirIterator it(dir.path(), QDir::AllEntries | QDir::Hidden | QDir::System | QDir::NoDotAndDotDot,
                        dir.dirName() == "Config" ? QDirIterator::NoIteratorFlags : QDirIterator::Subdirectories);
        while (it.hasNext()) {
            const auto entry = it.nextFileInfo();
            const auto rel = root.relativeFilePath(entry.filePath());
            if (dir.dirName() == "Config" && rel != "Config/Config.ini" && rel != "Config/Config_User.ini"
                && !(rel.startsWith("Config/chat_sessions_") && rel.endsWith(".json"))) continue;
            require(!entry.isSymLink() && !entry.isJunction() && entry.isReadable(), "unsafe_entry");
            if (entry.isDir() && dir.dirName() != "Config") continue;
            checkedPath(root, rel);
            files.insert(rel);
        }
    }
    require(files.contains("Config/Config.ini") || files.contains("Config/Config_User.ini"), "missing_config");
    return files;
}

void restore(const QDir &root, const QDir &backup, Result &r)
{
    const auto sealed = readFile(checkedPath(root, ".qt-upgrade-v1/index"));
    const auto plan = QJsonDocument::fromJson(unseal(QString::fromUtf8(sealed)).toUtf8()).object();
    require(plan["root"].toString() == root.path() && plan["items"].isArray(), "wrong_backup");
    const auto items = plan["items"].toArray();
    r.files = static_cast<int>(items.size());
    // Validate every target and backup before replacing the first one.
    for (bool commit : {false, true}) {
        for (const auto &value : items) {
            const auto item = value.toObject();
            const auto relative = item["path"].toString();
            const auto target = checkedPath(root, relative);
            const auto current = digest(readFile(target));
            if (current == item["before"].toString()) {
                if (commit) ++r.completed;
                else ++r.checked;
                continue;
            }
            require(current == item["after"].toString(), "changed_since_cutover");
            const auto saved = checkedPath(backup, item["before"].toString());
            const auto original = QByteArray::fromBase64(unseal(QString::fromUtf8(readFile(saved))).toLatin1(),
                                                        QByteArray::AbortOnBase64DecodingErrors);
            require(digest(original) == item["before"].toString(), "invalid_backup");
            if (commit) {
                writeFile(target, original);
                ++r.completed;
            } else {
                ++r.checked;
                ++r.changed;
            }
        }
    }
}

} // namespace

Result run(const QString &path, Mode mode, const std::function<bool(int)> &progress)
{
    Result r;
    const QDir root(QDir(path).canonicalPath());
    const QDir backup(root.filePath(".qt-upgrade-v1"));
    QLockFile lock(root.filePath(".qt-data-upgrade.lock"));
    bool started = false;
    try {
        require(!path.isEmpty() && !QDir(path).canonicalPath().isEmpty() && !root.isRoot(), "invalid_root");
        require(AtRestCipher::hasAeadBackend(), "unsupported_platform");
        if (mode != Mode::Check) require(lock.tryLock(), "upgrade_locked");
        if (mode == Mode::Rollback) {
            restore(root, backup, r);
            r.restored = true;
            return r;
        }
        const auto files = inventory(root);
        r.files = static_cast<int>(files.size());
        auto ordered = files.values();
        ordered.sort();
        QJsonArray items;
        QTemporaryDir staging;
        require(staging.isValid(), "staging");
        for (const auto &rel : ordered) {
            const auto source = checkedPath(root, rel);
            const auto raw = readFile(source);
            QByteArray converted;
            if (rel == "Config/Config.ini" || rel == "Config/Config_User.ini") {
                converted = configuration(source, raw, r);
            } else if (rel.startsWith("Config/")) {
                converted = history(root, raw, r, files);
            } else {
                require(!qEnvironmentVariableIsEmpty("AI_STORAGE_KEY")
                        || !qEnvironmentVariableIsEmpty("AI_STORAGE_KEY_FILE")
                        || QFileInfo::exists(QDir(qEnvironmentVariable("LOCALAPPDATA")).filePath(
                                "3d-reconstruction/ai_assistant.key")), "prepare_storage_key_first");
                converted = attachment(raw, rel.startsWith("Thumbnails/"));
                ++r.attachments;
            }
            if (converted != raw) {
                ++r.changed;
                if (mode == Mode::Apply) {
                    const auto before = digest(raw), after = digest(converted);
                    writeFile(staging.filePath(before), seal(QString::fromLatin1(raw.toBase64())).toUtf8());
                    writeFile(staging.filePath(after + ".new"), converted);
                    items.append(QJsonObject{{"path", rel}, {"before", before}, {"after", after}});
                }
            }
            ++r.checked;
            if (mode == Mode::Check || converted == raw) ++r.completed;
        }
        if (items.isEmpty()) return r;
        require(root.mkdir(".qt-upgrade-v1"), "backup_already_exists");
        for (const auto &entry : items) {
            const auto name = entry.toObject()["before"].toString();
            writeFile(backup.filePath(name), readFile(staging.filePath(name)));
        }
        const auto plan = QJsonDocument(QJsonObject{{"root", root.path()}, {"items", items}});
        writeFile(backup.filePath("index"), seal(QString::fromUtf8(plan.toJson(QJsonDocument::Compact))).toUtf8());
        started = true;
        int written = 0;
        for (const auto &entry : items) {
            const auto item = entry.toObject();
            const auto target = checkedPath(root, item["path"].toString());
            require(digest(readFile(target)) == item["before"].toString(), "changed_during_upgrade");
            const auto data = readFile(staging.filePath(item["after"].toString() + ".new"));
            require(digest(data) == item["after"].toString(), "invalid_staging");
            writeFile(target, data);
            ++r.completed;
            if (progress) require(progress(++written), "cancelled");
        }
    } catch (const QString &reason) {
        r.error = reason;
        if (r.completed < r.files && reason != "cancelled") r.failed = 1;
        if (started) {
            try {
                Result rollback;
                restore(root, backup, rollback);
                r.completed = r.files - r.changed;
                r.restored = true;
            } catch (const QString &failure) {
                r.error += " / rollback: " + failure;
            }
        }
    }
    return r;
}

} // namespace QtDataUpgrade
