#include <QtTest>
#include <QTemporaryDir>
#include <QSettings>
#include <QCryptographicHash>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QRegularExpression>

#include "UserManager.h"
#include "UserAccountStore.h"
#include "SecretVault.h"
#include "IOutgoingMail.h"
#include "CryptoUtils.h"
#include "OtpStore.h"

/**
 * @brief Regression tests for UserManager password hashing and SecretVault.
 *
 * Covers the P0 security contract:
 *  - fresh hashes are salted PBKDF2 (never bare SHA-256),
 *  - old credentials are not accepted at login,
 *  - wrong passwords are rejected for both formats,
 *  - SecretVault round-trips and never stores unprotected secrets verbatim.
 */
class FakeOutgoingMail : public IOutgoingMail {
public:
    bool send(const QString &from, const QString &to, const QString &subject,
              const QString &htmlBody, QString &errorMsg) override
    {
        Q_UNUSED(errorMsg)
        lastFrom = from;
        lastTo = to;
        lastSubject = subject;
        lastBody = htmlBody;
        return success;
    }

    bool success = true;
    QString lastFrom;
    QString lastTo;
    QString lastSubject;
    QString lastBody;
};

class TestUserManagerCrypto : public QObject {
    Q_OBJECT
    UserManager m_manager;
    IUserManager &users = m_manager;

private slots:
    void initTestCase();
    void init();
    void freshAdminHashUsesPbkdf2();
    void generatedAdminPasswordIsWrittenAndUsable();
    void unwritablePasswordFileRefusesKnownFallback();
    void oldCredentialRequiresResetBeforeCutover();
    void changePasswordFlowRejectsWrongOldPassword();
    void rememberMeProfileAndPasswordReset();
    void userCrudPreferencesAndSecrets();
    void accountStoreOwnsCredentialMap();
    void otpLifecycleUsesInjectedMail();
    void passwordResetNeedsAnExistingAccount();
    void licenseLifecycleAndKeyLedger();
    void loginErrorCodesAndUnknownUsers();
    void cryptoUtilsHandlesLongKeys();
    void otpStoreExpiryAndClear();
    void secretVaultRoundtrip();
    void unmarkedSecretsAreRejected();
    void licenseKeysStoredEncrypted();
    void failedActivationPreservesAccountAndLedger();
    void administrationRequiresTheAdminRole();

private:
    /// Sign in as the bootstrap administrator. Every administration operation
    /// is authorised in the core, so a test that exercises one has to hold
    /// the role — exactly like the application does.
    bool loginAsAdmin(QString &error) {
        return users.login("admin", "1", error);
    }

    static QString legacySha256Hex(const QString &password) {
        return QString::fromLatin1(
            QCryptographicHash::hash(password.toUtf8(), QCryptographicHash::Sha256).toHex());
    }
};

void TestUserManagerCrypto::initTestCase()
{
    // Production generates a random credential unless the installer provides
    // one; pin the test fixture explicitly instead of relying on a default.
    qputenv("APP_ADMIN_INITIAL_PASSWORD", "1");
}

void TestUserManagerCrypto::init()
{
    // Reset before every test: the bootstrap tests below deliberately unset
    // the variable to exercise the generated-credential path.
    qputenv("APP_ADMIN_INITIAL_PASSWORD", "1");
}

void TestUserManagerCrypto::freshAdminHashUsesPbkdf2()
{
    QTemporaryDir dir;
    QVERIFY(dir.isValid());
    QString ini = dir.path() + "/users.ini";

    QString err;
    QVERIFY(users.loadConfig(ini));
    QVERIFY(users.login("admin", "1", err));
    QVERIFY(err.isEmpty());

    err.clear();
    // Read the persisted credential: UserManager no longer exposes hashes via
    // UserInfo, so the INI is the observable storage boundary.
    QSettings stored(ini, QSettings::IniFormat);
    const QString hash = stored.value("User_admin/password_hash").toString();
    QVERIFY(hash.startsWith("pbkdf2$100000$"));
    QVERIFY(!users.login("admin", "wrong-password", err));
    QVERIFY(!err.isEmpty());
    users.logout();
}


void TestUserManagerCrypto::generatedAdminPasswordIsWrittenAndUsable()
{
    qunsetenv("APP_ADMIN_INITIAL_PASSWORD");
    QTemporaryDir dir;
    QVERIFY(dir.isValid());
    const QString ini = dir.path() + "/users.ini";

    QString err;
    QVERIFY(users.loadConfig(ini));

    const QString passwordFile = dir.path() + "/admin_initial_password.txt";
    QVERIFY(QFileInfo::exists(passwordFile));

    QFile file(passwordFile);
    QVERIFY(file.open(QIODevice::ReadOnly | QIODevice::Text));
    const QString content = QString::fromUtf8(file.readAll());
    file.close();

    static const QRegularExpression re(
        QStringLiteral("Initial admin password: (\\S+)"));
    const QRegularExpressionMatch match = re.match(content);
    QVERIFY2(match.hasMatch(), qPrintable(content));

    const QString password = match.captured(1);
    QVERIFY(password.size() >= 20);
    QVERIFY(users.login("admin", password, err));
    QVERIFY(err.isEmpty());
    QVERIFY(users.isLoggedIn());
    QVERIFY(users.allUsernames().contains("admin"));
    QCOMPARE(users.userInfo("admin").role, UserRole::Admin);
    users.logout();
    QVERIFY(!users.isLoggedIn());
}

void TestUserManagerCrypto::unwritablePasswordFileRefusesKnownFallback()
{
    qunsetenv("APP_ADMIN_INITIAL_PASSWORD");
    QTemporaryDir dir;
    QVERIFY(dir.isValid());
    // A directory at the credential-file path makes QFile::open() fail. The
    // manager must invent an unusable random credential instead of falling
    // back to the historical well-known "1".
    QVERIFY(QDir(dir.path()).mkdir(QStringLiteral("admin_initial_password.txt")));

    const QString ini = dir.path() + "/users.ini";
    QString err;
    QVERIFY(users.loadConfig(ini));
    users.logout();
    QVERIFY(!users.login("admin", "1", err));
    QVERIFY(!err.isEmpty());
}

void TestUserManagerCrypto::oldCredentialRequiresResetBeforeCutover()
{
    QTemporaryDir dir;
    QVERIFY(dir.isValid());
    QString ini = dir.path() + "/users.ini";
    {
        QSettings seed(ini, QSettings::IniFormat);
        seed.setValue("Users/usernames", QStringList{"legacy"});
        seed.setValue("User_legacy/password_hash", legacySha256Hex("LegacyPass1!"));
        seed.sync();
    }

    QString err;
    QVERIFY(users.loadConfig(ini));
    QVERIFY(!users.login("legacy", "wrong1", err));
    QVERIFY(!err.isEmpty());

    err.clear();
    QVERIFY(!users.login("legacy", "LegacyPass1!", err));
    QSettings stored(ini, QSettings::IniFormat);
    QCOMPARE(stored.value("User_legacy/password_hash").toString(), legacySha256Hex("LegacyPass1!"));
}

void TestUserManagerCrypto::changePasswordFlowRejectsWrongOldPassword()
{
    QTemporaryDir dir;
    QVERIFY(dir.isValid());
    QString ini = dir.path() + "/users.ini";
    QString err;
    QVERIFY(users.loadConfig(ini));
    QVERIFY(loginAsAdmin(err));

    UserInfo info;
    info.username = "p1";
    info.email    = "p1@example.com";
    info.role     = UserRole::User;
    QVERIFY(users.addUser(info, "Secret1!", err));

    err.clear();
    QVERIFY(!users.changePassword("p1", "not-the-old", "NewPass1!", err));
    QVERIFY(!err.isEmpty());

    err.clear();
    QVERIFY(users.changePassword("p1", "Secret1!", "NewPass1!", err));
    QVERIFY(err.isEmpty());

    err.clear();
    QVERIFY(!users.login("p1", "Secret1!", err));
    err.clear();
    QVERIFY(users.login("p1", "NewPass1!", err));
}

void TestUserManagerCrypto::rememberMeProfileAndPasswordReset()
{
    QTemporaryDir dir;
    QVERIFY(dir.isValid());
    const QString ini = dir.path() + "/users.ini";

    QString err;
    QVERIFY(users.loadConfig(ini));
    QVERIFY(users.login("admin", "1", err));
    QCOMPARE(users.currentUsername(), QStringLiteral("admin"));
    QCOMPARE(users.currentUser().username, QStringLiteral("admin"));

    users.setRememberMe(true, "admin");
    QVERIFY(users.isRememberMeEnabled());
    QCOMPARE(users.savedUsername(), QStringLiteral("admin"));
    users.setRememberMe(false, "admin");
    QVERIFY(!users.isRememberMeEnabled());
    QVERIFY(users.savedUsername().isEmpty());

    // The avatar is a self-service field: updateProfile() writes it, and the
    // core refuses to write it for somebody else's account.
    QString profileError;
    AuthError profileCode = AuthError::None;
    QVERIFY(users.updateProfile(
        "admin", QString(), QStringLiteral("/tmp/avatar.png"), profileError, &profileCode));
    QVERIFY(profileError.isEmpty());
    QCOMPARE(users.userInfo("admin").avatarPath,
             QStringLiteral("/tmp/avatar.png"));
    QVERIFY(!users.updateProfile(
        "missing", QString(), QStringLiteral("/tmp/none.png"), profileError, &profileCode));
    QCOMPARE(profileCode, AuthError::UserNotFound);

    // A reset needs a proof of ownership: verifyOtp() grants it, the reset
    // consumes it. Without the proof the service refuses — nobody may reset a
    // password just because they hold the service.
    QString resetError;
    AuthError resetCode = AuthError::None;
    QVERIFY(!users.resetPassword("admin@example.com", "NewPass1!",
                                                    resetError, &resetCode));
    QCOMPARE(resetCode, AuthError::ResetNotAuthorized);
    QVERIFY(!resetError.isEmpty());

    // The proof is granted by a verified OTP (see otpLifecycleUsesInjectedMail
    // for the full flow) and is single-use.
    QVERIFY(!users.verifyOtp("admin@example.com", "no-such-code"));
    users.logout();
    QVERIFY(!users.isLoggedIn());

    // The refused reset did not change the password.
    err.clear();
    QVERIFY(users.login("admin", "1", err));
    QVERIFY(err.isEmpty());
}

void TestUserManagerCrypto::userCrudPreferencesAndSecrets()
{
    QTemporaryDir dir;
    QVERIFY(dir.isValid());
    const QString ini = dir.path() + "/users.ini";
    QString err;
    QVERIFY(users.loadConfig(ini));
    // Administration is authorised in the core: the session must hold the
    // administrator role before any of it is allowed.
    QVERIFY(loginAsAdmin(err));

    UserInfo user;
    user.username = "p1";
    user.email = "p1@example.com";
    user.role = UserRole::User;

    AuthError code = AuthError::None;
    QVERIFY(!users.addUser(user, "123", err, &code));
    QVERIFY(code == AuthError::WeakPassword);
    err.clear();
    code = AuthError::None;
    QVERIFY(users.addUser(user, "Secret1!", err, &code));
    QVERIFY(code == AuthError::None);
    QVERIFY(users.allUsernames().contains("p1"));
    QCOMPARE(users.userInfo("p1").email, QStringLiteral("p1@example.com"));

    err.clear();
    code = AuthError::None;
    QVERIFY(!users.addUser(user, "Secret1!", err, &code));
    QVERIFY(code == AuthError::UserExists);

    UserInfo missing;
    missing.username = "missing";
    QVERIFY(!users.updateUser(missing, err));
    user.email = "p1-new@example.com";
    QVERIFY(users.updateUser(user, err));
    QCOMPARE(users.userInfo("p1").email, QStringLiteral("p1-new@example.com"));

    // An administrator cannot delete the account it is signed in as.
    err.clear();
    QVERIFY(!users.deleteUser("admin", err));
    QVERIFY(!err.isEmpty());

    err.clear();
    QVERIFY(loginAsAdmin(err));
    QVERIFY(!users.deleteUser("missing", err));
    QVERIFY(users.deleteUser("p1", err));
    QVERIFY(!users.allUsernames().contains("p1"));

    users.setUserPref("admin", "theme", "dark");
    QCOMPARE(users.getUserPref("admin", "theme", "light"),
             QStringLiteral("dark"));
    users.setUserPref("", "theme", "dark");
    QCOMPARE(users.getUserPref("", "theme", "fallback"),
             QStringLiteral("fallback"));
    QCOMPARE(users.getUserPref("admin", "missing", "fallback"),
             QStringLiteral("fallback"));

    users.setUserSecret("admin", "mail_password", "s3cret");
    QCOMPARE(users.getUserSecret("admin", "mail_password", ""),
             QStringLiteral("s3cret"));
    QCOMPARE(users.getUserSecret("admin", "missing", "fallback"),
             QStringLiteral("fallback"));
    users.setUserSecret("", "mail_password", "ignored");
    QCOMPARE(users.getUserSecret("", "mail_password", "fallback"),
             QStringLiteral("fallback"));
}

void TestUserManagerCrypto::accountStoreOwnsCredentialMap()
{
    // UserManager is a facade; the store is the persistence boundary that
    // keeps credentials out of UserInfo. Exercise it directly so the
    // credential map can never be removed or bypassed silently.
    QTemporaryDir dir;
    QVERIFY(dir.isValid());
    QSettings settings(dir.path() + "/store.ini", QSettings::IniFormat);
    UserAccountStore store;
    QVERIFY(!store.saveLicense(UserInfo{}));
    store.attachSettings(&settings);

    UserInfo info;
    info.username = QStringLiteral("store-user");
    info.email = QStringLiteral("store@example.com");
    info.role = UserRole::User;
    store.insert(info, QStringLiteral("hash-1"));

    QVERIFY(store.contains(QStringLiteral("store-user")));
    QCOMPARE(store.info(QStringLiteral("store-user")).email,
             QStringLiteral("store@example.com"));
    QCOMPARE(store.usernames(), QStringList{QStringLiteral("store-user")});
    QCOMPARE(store.passwordHash(QStringLiteral("store-user")),
             QStringLiteral("hash-1"));

    store.setPasswordHash(QStringLiteral("store-user"), QStringLiteral("hash-2"));
    QCOMPARE(store.passwordHash(QStringLiteral("store-user")),
             QStringLiteral("hash-2"));

    info.email = QStringLiteral("new@example.com");
    store.update(info);
    QCOMPARE(store.info(QStringLiteral("store-user")).email,
             QStringLiteral("new@example.com"));

    QCOMPARE(store.findLoginUsername(QStringLiteral("STORE-USER")),
             QStringLiteral("store-user"));
    QCOMPARE(store.findLoginUsername(QStringLiteral("NEW@EXAMPLE.COM")),
             QStringLiteral("store-user"));
    QCOMPARE(store.findUsernameByEmail(QStringLiteral("new@example.com")),
             QStringLiteral("store-user"));

    store.remove(QStringLiteral("store-user"));
    QVERIFY(!store.contains(QStringLiteral("store-user")));
    QVERIFY(store.passwordHash(QStringLiteral("store-user")).isEmpty());
}

void TestUserManagerCrypto::otpLifecycleUsesInjectedMail()
{
    QTemporaryDir dir;
    QVERIFY(dir.isValid());
    const QString ini = dir.path() + "/users.ini";
    QString err;
    m_manager.setOutgoingMail(nullptr);
    QVERIFY(users.loadConfig(ini));

    QCOMPARE(users.findUsernameByEmail("ADMIN@EXAMPLE.COM"),
             QStringLiteral("admin"));
    QVERIFY(users.findUsernameByEmail("missing@example.com").isEmpty());
    QVERIFY(!users.sendPasswordResetOtp("missing@example.com", err));
    QVERIFY(!err.isEmpty());
    err.clear();
    QVERIFY(!users.sendPasswordResetOtp("admin@example.com", err));
    QVERIFY(!err.isEmpty());

    FakeOutgoingMail mail;
    m_manager.setOutgoingMail(&mail);
    err.clear();
    QVERIFY(!users.sendPasswordResetOtp("admin@example.com", err));
    QVERIFY(err.contains(QStringLiteral("Chưa cấu hình")));

    users.setSmtpCredentials("sender@example.com", "smtp-secret");
    QCOMPARE(users.smtpSenderEmail(), QStringLiteral("sender@example.com"));
    QCOMPARE(users.smtpSenderPassword(), QStringLiteral("smtp-secret"));

    err.clear();
    QVERIFY(users.sendPasswordResetOtp("admin@example.com", err));
    QVERIFY(err.isEmpty());
    QCOMPARE(mail.lastFrom, QStringLiteral("sender@example.com"));
    QCOMPARE(mail.lastTo, QStringLiteral("admin@example.com"));
    QVERIFY(mail.lastBody.contains(QStringLiteral("Mã xác nhận")));

    const QRegularExpressionMatch match =
        QRegularExpression(QStringLiteral("<b>(\\d{6})</b>")).match(mail.lastBody);
    QVERIFY2(match.hasMatch(), qPrintable(mail.lastBody));
    const QString otp = match.captured(1);

    QVERIFY(!users.verifyOtp("admin@example.com", "000000"));
    QVERIFY(users.verifyOtp("admin@example.com", otp));
    QVERIFY(!users.verifyOtp("admin@example.com", otp)); // one-shot
    QVERIFY(!users.verifyOtp("missing@example.com", otp));

    // The verified code granted a proof of ownership: the reset that follows
    // changes the password of the account owning the e-mail — the caller does
    // not decide who may reset what.
    QString resetError;
    AuthError resetCode = AuthError::None;
    QVERIFY(users.resetPassword("admin@example.com", "NewPass1!",
                                                    resetError, &resetCode));
    QVERIFY(resetError.isEmpty());
    QCOMPARE(resetCode, AuthError::None);

    // The proof is single-use: a second reset is refused.
    resetError.clear();
    QVERIFY(!users.resetPassword("admin@example.com", "NewPass2!",
                                                    resetError, &resetCode));
    QCOMPARE(resetCode, AuthError::ResetNotAuthorized);

    // The new password is in force, the old one is not.
    QString loginError;
    QVERIFY(!users.login("admin", "1", loginError));
    QVERIFY(users.login("admin", "NewPass1!", loginError));

    // The policy is the same as for changePassword().
    users.setSmtpCredentials("sender@example.com", "smtp-secret");
    QVERIFY(users.sendPasswordResetOtp("admin@example.com", err));
    const QRegularExpressionMatch second =
        QRegularExpression(QStringLiteral("<b>(\\d{6})</b>")).match(mail.lastBody);
    QVERIFY2(second.hasMatch(), qPrintable(mail.lastBody));
    QVERIFY(users.verifyOtp("admin@example.com", second.captured(1)));
    resetError.clear();
    QVERIFY(!users.resetPassword("admin@example.com", "123",
                                                    resetError, &resetCode));
    QCOMPARE(resetCode, AuthError::WeakPassword);

    m_manager.setOutgoingMail(nullptr);
}

void TestUserManagerCrypto::passwordResetNeedsAnExistingAccount()
{
    // The proof of ownership is not enough: the account it belongs to must
    // still exist. An account that is deleted between the OTP verification
    // and the reset must not be resurrected.
    QTemporaryDir dir;
    QVERIFY(dir.isValid());
    QString err;
    m_manager.setOutgoingMail(nullptr);
    QVERIFY(users.loadConfig(dir.path() + "/users.ini"));
    QVERIFY(loginAsAdmin(err));

    UserInfo user;
    user.username = "goner";
    user.email = "goner@example.com";
    user.role = UserRole::User;
    QVERIFY(users.addUser(user, "Secret1!", err));

    FakeOutgoingMail mail;
    m_manager.setOutgoingMail(&mail);
    users.setSmtpCredentials("sender@example.com", "smtp-secret");
    QVERIFY(users.sendPasswordResetOtp("goner@example.com", err));
    const QRegularExpressionMatch match =
        QRegularExpression(QStringLiteral("<b>(\\d{6})</b>")).match(mail.lastBody);
    QVERIFY2(match.hasMatch(), qPrintable(mail.lastBody));
    QVERIFY(users.verifyOtp("goner@example.com", match.captured(1)));

    // The account disappears between the proof and the reset.
    QVERIFY(users.deleteUser("goner", err));

    QString resetError;
    AuthError resetCode = AuthError::None;
    QVERIFY(!users.resetPassword("goner@example.com", "NewPass1!",
                                                    resetError, &resetCode));
    QCOMPARE(resetCode, AuthError::UserNotFound);
    QVERIFY(!resetError.isEmpty());
    m_manager.setOutgoingMail(nullptr);
}

void TestUserManagerCrypto::licenseLifecycleAndKeyLedger(){
    QTemporaryDir dir;
    QVERIFY(dir.isValid());
    const QString ini = dir.path() + "/users.ini";
    QString err;
    QVERIFY(users.loadConfig(ini));
    QVERIFY(loginAsAdmin(err));

    UserInfo user;
    user.username = "licensed";
    user.email = "licensed@example.com";
    QVERIFY(users.addUser(user, "Secret1!", err));

    AuthError code = AuthError::None;
    QVERIFY(!users.activateTrial("missing", err, &code));
    QVERIFY(code == AuthError::UserNotFound);
    QVERIFY(users.needsActivation("licensed"));
    QCOMPARE(users.licenseStatusStr("licensed"), QStringLiteral("None"));
    QVERIFY(users.isLicenseExpired("licensed"));
    QCOMPARE(users.daysRemaining("licensed"), 0);
    QVERIFY(!users.needsActivation("missing"));
    QVERIFY(users.isLicenseExpired("missing"));
    QCOMPARE(users.daysRemaining("missing"), 0);

    err.clear();
    QVERIFY(users.activateTrial("licensed", err, &code));
    QVERIFY(!users.needsActivation("licensed"));
    QVERIFY(!users.isLicenseExpired("licensed"));
    QVERIFY(users.daysRemaining("licensed") > 0);
    QCOMPARE(users.licenseStatusStr("licensed"), QStringLiteral("Trial"));
    QVERIFY(!users.activateTrial("licensed", err, &code));
    QVERIFY(code == AuthError::AlreadyActivated);

    const QString key = users.generateLicenseKey();
    QVERIFY(!key.isEmpty());
    QVERIFY(users.availableLicenseKeys().contains(key));
    users.saveConfig();

    // Persisted key inventory survives a reload.
    QVERIFY(users.loadConfig(ini));
    QVERIFY(loginAsAdmin(err));
    QVERIFY(users.availableLicenseKeys().contains(key));

    QVERIFY(!users.activateLicenseKey("missing", key, err, &code));
    QVERIFY(code == AuthError::UserNotFound);
    QVERIFY(!users.activateLicenseKey("licensed", "bad-key", err, &code));
    QVERIFY(code == AuthError::InvalidKey);
#ifdef Q_OS_WIN
    const QDate trialExpiry = users.userInfo("licensed").licenseExpiry;
    SecretVault::setProtectionFailureForTesting(true);
    const bool activated = users.activateLicenseKey("licensed", key, err, &code);
    SecretVault::setProtectionFailureForTesting(false);
    QVERIFY(!activated);
    QCOMPARE(users.licenseStatusStr("licensed"), QStringLiteral("Trial"));
    QCOMPARE(users.userInfo("licensed").licenseExpiry, trialExpiry);
    QVERIFY(users.userInfo("licensed").licenseKey.isEmpty());
#endif
    QVERIFY(users.activateLicenseKey("licensed", key, err, &code));
    QCOMPARE(users.licenseStatusStr("licensed"), QStringLiteral("Activated"));

    UserInfo second;
    second.username = "second";
    second.email = "second@example.com";
    QVERIFY(users.addUser(second, "Secret1!", err));
    QVERIFY(!users.activateLicenseKey("second", key, err, &code));
    QVERIFY(code == AuthError::KeyAlreadyUsed);

    QVERIFY(!users.revokeLicenseKey("missing-key", err));
    QVERIFY(users.revokeLicenseKey(key, err));
    QCOMPARE(users.licenseStatusStr("licensed"), QStringLiteral("None"));
    QVERIFY(!users.availableLicenseKeys().contains(key));
    QVERIFY(!users.revokeLicenseKey(key, err));
}

void TestUserManagerCrypto::loginErrorCodesAndUnknownUsers()
{
    QTemporaryDir dir;
    QVERIFY(dir.isValid());
    const QString ini = dir.path() + "/users.ini";
    QString err;
    QVERIFY(users.loadConfig(ini));

    AuthError code = AuthError::None;
    QVERIFY(!users.login("missing", "whatever", err, &code));
    QVERIFY(code == AuthError::UserNotFound);
    QCOMPARE(authErrorKey(code), QStringLiteral("auth.no_user"));

    err.clear();
    code = AuthError::None;
    QVERIFY(!users.login("admin", "wrong", err, &code));
    QVERIFY(code == AuthError::WrongPassword);

    err.clear();
    code = AuthError::None;
    // An administrator session may act on any account, so the account-level
    // errors (unknown user, wrong old password, weak password) are still
    // reachable. A session without the role is refused before any of them.
    QVERIFY(loginAsAdmin(err));
    QVERIFY(!users.changePassword("missing", "1", "NewPass1!", err, &code));
    QVERIFY(code == AuthError::UserNotFound);
    QVERIFY(!users.changePassword("admin", "wrong", "NewPass1!", err, &code));
    QVERIFY(code == AuthError::WrongPassword);
    QVERIFY(!users.changePassword("admin", "1", "123", err, &code));
    QVERIFY(code == AuthError::WeakPassword);
    QVERIFY(users.changePassword("admin", "1", "NewPass1!", err, &code));

    err.clear();
    QVERIFY(!users.login("admin", "1", err));
    err.clear();
    QVERIFY(users.login("admin@example.com", "NewPass1!", err));
}

void TestUserManagerCrypto::cryptoUtilsHandlesLongKeys()
{
    // A password longer than SHA-256's 64-byte block exercises the HMAC key
    // pre-hash path (the usual short-password tests never reach it).
    const QString password = QString(80, QLatin1Char('a'));
    const QString hash = CryptoUtils::hashPassword(password);
    QVERIFY(CryptoUtils::isModernPasswordHash(hash));
    QVERIFY(CryptoUtils::verifyPassword(password, hash));
    QVERIFY(!CryptoUtils::verifyPassword(password + QStringLiteral("x"), hash));
    QVERIFY(!CryptoUtils::verifyPassword(password, QStringLiteral("pbkdf2$broken")));
    QVERIFY(!CryptoUtils::isModernPasswordHash(hash.chopped(2)));
    QVERIFY(!CryptoUtils::verifyPassword(password, hash + "x"));
    QVERIFY(!CryptoUtils::isModernPasswordHash(QString(hash).replace("100000$", "0$")));
    QVERIFY(!CryptoUtils::isModernPasswordHash(QString(hash).replace("100000$", "1000001$")));
    QVERIFY(!CryptoUtils::isModernPasswordHash(QString(hash).replace("100000$", "99999999999$")));
    QVERIFY(!CryptoUtils::verifyPassword(password, QStringLiteral("pbkdf2$1$00$00")));
    QVERIFY(CryptoUtils::constantTimeEquals(QByteArray("same"), QByteArray("same")));
    QVERIFY(!CryptoUtils::constantTimeEquals(QByteArray("short"), QByteArray("longer")));
    QCOMPARE(CryptoUtils::sha256Hex(QStringLiteral("abc")),
             legacySha256Hex(QStringLiteral("abc")));
}

void TestUserManagerCrypto::otpStoreExpiryAndClear()
{
    OtpStore store;
    const QString expired = store.issue(QStringLiteral("USER@Example.com"), -1);
    QVERIFY(!store.verify(QStringLiteral("user@example.com"), expired));

    const QString live = store.issue(QStringLiteral("USER@Example.com"));
    QVERIFY(store.verify(QStringLiteral("user@example.com"), live));
    QVERIFY(!store.verify(QStringLiteral("user@example.com"), live));

    const QString cleared = store.issue(QStringLiteral("x@example.com"));
    store.clear();
    QVERIFY(!store.verify(QStringLiteral("x@example.com"), cleared));
}

void TestUserManagerCrypto::secretVaultRoundtrip()
{
    const QString secret = "app-password-示例-🔐";
    const QString stored = SecretVault::encrypt(secret);
    // Never store the raw secret verbatim.
    QVERIFY(!stored.contains(secret));
    QVERIFY(stored.startsWith("enc1:") || stored.startsWith("plain:"));
    QCOMPARE(SecretVault::decrypt(stored), secret);
    QVERIFY(SecretVault::decrypt("").isEmpty());
    // Empty stays empty: an "encrypted" blob for "" would later decrypt into
    // a non-empty string (or worse, a CryptProtectData round-trip of nothing).
    QVERIFY(SecretVault::encrypt(QString()).isEmpty());
    // A blob that is not DPAPI-protected (foreign user/machine, corrupted
    // base64 payload) must decrypt to empty, never surface garbage as a
    // plaintext secret.
    QVERIFY(SecretVault::decrypt(QStringLiteral("enc1:bm90LWEtdmFsaWQtYmxvYg==")).isEmpty());
}

void TestUserManagerCrypto::unmarkedSecretsAreRejected()
{
    QVERIFY(SecretVault::decrypt("old-plaintext").isEmpty());
#ifdef Q_OS_WIN
    QVERIFY(SecretVault::decrypt("plain:abc").isEmpty());
#endif
    QVERIFY(SecretVault::decrypt("").isEmpty());
}

void TestUserManagerCrypto::failedActivationPreservesAccountAndLedger()
{
#ifdef Q_OS_WIN
    QTemporaryDir dir;
    QVERIFY(dir.isValid());
    const QString ini = dir.filePath("users.ini");
    QString error;
    QVERIFY(users.loadConfig(ini));
    QVERIFY(loginAsAdmin(error));
    const QString first = users.generateLicenseKey();
    const QString next = users.generateLicenseKey();
    QVERIFY(users.activateLicenseKey("admin", first, error));
    const UserInfo before = users.currentUser();
    QFile file(ini);
    QVERIFY(file.open(QIODevice::ReadOnly));
    const auto original = file.readAll();
    file.close();

    AuthError code = AuthError::None;
    SecretVault::setProtectionFailureForTesting(true);
    const bool activated = users.activateLicenseKey("admin", next, error, &code);
    SecretVault::setProtectionFailureForTesting(false);
    QVERIFY(!activated);
    QCOMPARE(code, AuthError::Unknown);
    QVERIFY(!error.isEmpty());
    QCOMPARE(users.currentUser().licenseKey, first);
    QCOMPARE(users.currentUser().licenseStatus, before.licenseStatus);
    QCOMPARE(users.currentUser().licenseExpiry, before.licenseExpiry);
    QVERIFY(file.open(QIODevice::ReadOnly));
    QCOMPARE(file.readAll(), original);
    file.close();
    QVERIFY(users.loadConfig(ini));
    QVERIFY(loginAsAdmin(error));
    QCOMPARE(users.currentUser().licenseKey, first);
    QVERIFY(users.activateLicenseKey("admin", next, error, &code));
    QVERIFY(users.loadConfig(ini));
    QVERIFY(loginAsAdmin(error));
    QCOMPARE(users.currentUser().licenseKey, next);
#endif
}

void TestUserManagerCrypto::licenseKeysStoredEncrypted()
{
    QTemporaryDir dir;
    QVERIFY(dir.isValid());
    const QString ini = dir.path() + "/users.ini";

    QVERIFY(users.loadConfig(ini));
    QString err;
    QVERIFY(loginAsAdmin(err));
    const QString fresh = users.generateLicenseKey();
    QVERIFY(!fresh.isEmpty());
    QVERIFY(users.availableLicenseKeys().contains(fresh));
    QVERIFY(users.activateLicenseKey("admin", fresh, err));
    users.saveConfig();
    QVERIFY(users.loadConfig(ini));
    QVERIFY(loginAsAdmin(err));
    QCOMPARE(users.currentUser().licenseKey, fresh);

    // The persisted INI must contain no plaintext keys — values are DPAPI
    // blobs and paths are hashed.
    QFile f(ini);
    QVERIFY(f.open(QIODevice::ReadOnly));
    const QString content = QString::fromUtf8(f.readAll());
    f.close();
    QVERIFY(!content.contains(fresh));
    QVERIFY(content.contains("enc1:"));
}

void TestUserManagerCrypto::administrationRequiresTheAdminRole()
{
    // The administrator decision lives in the core, not in the UI: every
    // holder of IUserManager — including any plugin — is subject to it. A
    // presentation-layer gate can never be the only one.
    QTemporaryDir dir;
    QVERIFY(dir.isValid());
    QString err;
    QVERIFY(users.loadConfig(dir.path() + "/users.ini"));

    UserInfo plain;
    plain.username = "member";
    plain.email = "member@example.com";
    plain.role = UserRole::User;

    AuthError code = AuthError::None;

    // ── No session at all: every administration operation is refused ────────
    QVERIFY(!users.addUser(plain, "Secret1!", err, &code));
    QCOMPARE(code, AuthError::NotAuthorized);
    QVERIFY(users.allUsernames(&code).isEmpty());
    QCOMPARE(code, AuthError::NotAuthorized);
    QVERIFY(!users.updateUser(plain, err, &code));
    QCOMPARE(code, AuthError::NotAuthorized);
    QVERIFY(!users.deleteUser("admin", err, &code));
    QCOMPARE(code, AuthError::NotAuthorized);
    QVERIFY(users.generateLicenseKey(&code).isEmpty());
    QCOMPARE(code, AuthError::NotAuthorized);
    QVERIFY(users.availableLicenseKeys(&code).isEmpty());
    QCOMPARE(code, AuthError::NotAuthorized);
    QVERIFY(!users.revokeLicenseKey("ANY-KEY", err, &code));
    QCOMPARE(code, AuthError::NotAuthorized);
    QVERIFY(!users.isAdmin());

    // A non-admin session changes nothing: the account list stays empty, so
    // a plugin cannot even learn which accounts exist.
    QVERIFY(loginAsAdmin(err));
    QVERIFY(users.addUser(plain, "Secret1!", err, &code));
    QCOMPARE(code, AuthError::None);
    users.logout();

    QVERIFY(users.login("member", "Secret1!", err));
    QVERIFY(users.isLoggedIn());
    QVERIFY(!users.isAdmin());

    // A plain account cannot administer, cannot enumerate the accounts, and
    // cannot read another account's record.
    QVERIFY(users.allUsernames().isEmpty());
    QVERIFY(users.userInfo("admin").username.isEmpty());
    QVERIFY(!users.updateUser(plain, err, &code));
    QCOMPARE(code, AuthError::NotAuthorized);
    QVERIFY(!users.deleteUser("member", err, &code));
    QCOMPARE(code, AuthError::NotAuthorized);

    // Every other operation that can touch a *different* account is scoped by
    // the same rule. These are the branches a plugin would reach by calling
    // the interface directly, so each one is pinned:
    //   changePassword      — an account may only change its own password
    //   updateProfile       — an account may only edit its own profile
    //   activateTrial       — activation spends a licence, so it is privileged
    //   activateLicenseKey  — same
    AuthError scoped = AuthError::None;
    QVERIFY(!users.changePassword(
        "admin", QStringLiteral("Old1!"), QStringLiteral("New1!"), err, &scoped));
    QCOMPARE(scoped, AuthError::NotAuthorized);
    QVERIFY(!users.updateProfile(
        "admin", QStringLiteral("hijack@example.com"), QString(), err, &scoped));
    QCOMPARE(scoped, AuthError::NotAuthorized);
    QVERIFY(!users.activateTrial("admin", err, &scoped));
    QCOMPARE(scoped, AuthError::NotAuthorized);
    QVERIFY(!users.activateLicenseKey(
        "admin", QStringLiteral("ANY-KEY"), err, &scoped));
    QCOMPARE(scoped, AuthError::NotAuthorized);

    // ── The escalation path that made this a hole: a plain account writing
    //    the privileged fields of its own record. updateProfile() is the only
    //    self-service write, and it never touches role/licence state.
    UserInfo escalated = users.currentUser();
    escalated.role = UserRole::Admin;
    escalated.licenseStatus = "Activated";
    escalated.licenseKey = "STOLEN-KEY";
    escalated.licenseExpiry = QDate::currentDate().addYears(5);
    QVERIFY(!users.updateUser(escalated, err, &code));
    QCOMPARE(code, AuthError::NotAuthorized);
    QCOMPARE(users.currentUser().role, UserRole::User);

    // The self-service path works and carries no privilege field.
    QString profileError;
    AuthError profileCode = AuthError::None;
    QVERIFY(users.updateProfile(
        "member", QStringLiteral("member-new@example.com"), QString(), profileError, &profileCode));
    QVERIFY(profileError.isEmpty());
    const UserInfo after = users.currentUser();
    QCOMPARE(after.email, QStringLiteral("member-new@example.com"));
    QCOMPARE(after.role, UserRole::User);
    QCOMPARE(after.licenseStatus, QStringLiteral("None"));
    QVERIFY(after.licenseKey.isEmpty());

    // ── The administrator keeps the full surface ─────────────────────────────
    users.logout();
    QVERIFY(loginAsAdmin(err));
    QVERIFY(users.isAdmin());
    QVERIFY(users.allUsernames().contains("member"));
    QCOMPARE(users.userInfo("member").email,
             QStringLiteral("member-new@example.com"));

    // The administrator may promote an account — that is the privileged path,
    // and it is the only one.
    UserInfo promoted = users.userInfo("member");
    promoted.role = UserRole::Admin;
    QVERIFY(users.updateUser(promoted, err, &code));
    QCOMPARE(code, AuthError::None);
    QCOMPARE(users.userInfo("member").role, UserRole::Admin);
}

QTEST_MAIN(TestUserManagerCrypto)
#include "TestUserManagerCrypto.moc"
