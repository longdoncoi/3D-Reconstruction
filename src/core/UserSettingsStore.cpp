#include "UserSettingsStore.h"

#include "SecretVault.h"

#include <QDebug>
#include <QSettings>

const QStringList &UserSettingsStore::secretKeys()
{
    // Every key whose value must never be readable in the INI file. Keep this
    // list in sync with the callers that read the value back.
    static const QStringList keys = {
        QStringLiteral("mail_password"),
        QStringLiteral("ai_api_key"),
    };
    return keys;
}

bool UserSettingsStore::isSecretKey(const QString &key)
{
    return secretKeys().contains(key);
}

QString UserSettingsStore::smtpSenderEmail() const
{
    return m_settings ? m_settings->value("SMTP/sender_email").toString() : QString();
}

QString UserSettingsStore::smtpSenderPassword() const
{
    if (!m_settings) return {};
    return SecretVault::decrypt(m_settings->value("SMTP/sender_password").toString());
}

void UserSettingsStore::setSmtpCredentials(const QString &email, const QString &password)
{
    if (!m_settings) return;
    m_settings->setValue("SMTP/sender_email", email);
    if (password.isEmpty()) {
        m_settings->remove("SMTP/sender_password");
        m_settings->sync();
        return;
    }
    const QString sealed = SecretVault::encrypt(password);
    if (sealed.isEmpty()) {
        // The OS refused to protect the value. Fail closed: keep whatever is
        // stored instead of writing the password in the clear.
        qWarning() << "UserSettingsStore: the SMTP password could not be protected; "
                      "the stored value was left untouched.";
        m_settings->sync();
        return;
    }
    m_settings->setValue("SMTP/sender_password", sealed);
    m_settings->sync();
}

QString UserSettingsStore::getUserSecret(const QString &username, const QString &key,
                                         const QString &defaultVal) const
{
    if (!m_settings || username.isEmpty() || key.isEmpty()) return defaultVal;
    const QString value = m_settings->value("User_" + username + "/secret_" + key).toString();
    const QString secret = SecretVault::decrypt(value);
    return secret.isEmpty() ? defaultVal : secret;
}

void UserSettingsStore::setUserSecret(const QString &username, const QString &key,
                                      const QString &value)
{
    if (!m_settings || username.isEmpty() || key.isEmpty()) return;
    if (value.isEmpty()) {
        m_settings->remove("User_" + username + "/secret_" + key);
        m_settings->remove("User_" + username + "/pref_" + key);
        m_settings->sync();
        return;
    }
    const QString sealed = SecretVault::encrypt(value);
    if (sealed.isEmpty()) {
        // Fail closed: the previous value stays on disk untouched. Writing
        // the new one in the clear would be a silent downgrade.
        qWarning() << "UserSettingsStore: the secret '" << key
                   << "' could not be protected; the stored value was left untouched.";
        return;
    }
    m_settings->setValue("User_" + username + "/secret_" + key, sealed);
    // Retire any legacy plaintext copy of the same secret.
    m_settings->remove("User_" + username + "/pref_" + key);
    m_settings->sync();
}

QString UserSettingsStore::getUserPref(const QString &username, const QString &key,
                                       const QString &defaultVal) const
{
    if (!m_settings || username.isEmpty()) return defaultVal;
    // A secret key never lives in the preference namespace: read it from the
    // protected one so a caller that uses the "pref" API for a secret still
    // gets the value back.
    if (isSecretKey(key)) return getUserSecret(username, key, defaultVal);
    return m_settings->value("User_" + username + "/pref_" + key, defaultVal).toString();
}

void UserSettingsStore::setUserPref(const QString &username, const QString &key,
                                    const QString &value)
{
    if (!m_settings || username.isEmpty()) return;
    // A secret key must be encrypted, whatever the caller asked for: route it
    // to the protected namespace instead of the plaintext preference one.
    if (isSecretKey(key)) {
        setUserSecret(username, key, value);
        return;
    }
    m_settings->setValue("User_" + username + "/pref_" + key, value);
    m_settings->sync();
}
