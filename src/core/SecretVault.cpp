#include "SecretVault.h"

#include <QByteArray>
#include <QDebug>

#ifdef Q_OS_WIN
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <wincrypt.h>
#endif

namespace {
constexpr const char *kEncodedPrefix = "enc1:";
constexpr const char *kPlainPrefix = "plain:";

/// Test seam: makes the protection call fail. Thread-local, so a test never
/// changes the behaviour of another thread.
thread_local bool g_protectionFails = false;

#ifdef Q_OS_WIN
constexpr char kStoragePrefix[] = "dpapi:v1:";
constexpr char kStorageDomain[] = "3d-reconstruction.ai-assistant.storage-key.v1";

QByteArray transformBlob(QByteArrayView data, bool protect, QByteArrayView domain = {})
{
    if (data.isEmpty() || (protect && g_protectionFails)) return {};
    auto blob = [](QByteArrayView value) {
        return DATA_BLOB{static_cast<DWORD>(value.size()),
                         reinterpret_cast<BYTE *>(const_cast<char *>(value.data()))};
    };
    DATA_BLOB input = blob(data), entropy = blob(domain), output{};
    auto *extra = domain.isEmpty() ? nullptr : &entropy;
    const BOOL ok = protect
        ? CryptProtectData(&input, nullptr, extra, nullptr, nullptr, CRYPTPROTECT_UI_FORBIDDEN, &output)
        : CryptUnprotectData(&input, nullptr, extra, nullptr, nullptr, CRYPTPROTECT_UI_FORBIDDEN, &output);
    if (!ok || !output.pbData) return {};
    const QByteArray result(reinterpret_cast<const char *>(output.pbData), output.cbData);
    SecureZeroMemory(output.pbData, output.cbData);
    LocalFree(output.pbData);
    return result;
}
#endif

} // namespace

void SecretVault::setProtectionFailureForTesting(bool fail)
{
    g_protectionFails = fail;
}

bool SecretVault::protectionFailsForTesting()
{
    return g_protectionFails;
}

QString SecretVault::encrypt(const QString &plainValue)
{
    if (plainValue.isEmpty()) return {};

#ifdef Q_OS_WIN
    const auto raw = QByteArrayView(reinterpret_cast<const char *>(plainValue.utf16()),
                                    plainValue.size() * sizeof(char16_t));
    const QByteArray blob = transformBlob(raw, true);
    if (!blob.isEmpty()) return QString::fromLatin1(kEncodedPrefix) + blob.toBase64();
#else
    qWarning() << "SecretVault: no OS protection available on this platform; "
                  "storing value marked as unencrypted plaintext.";
#endif
    // The value could not be protected: fail closed (see the class contract)
    // — never downgrade to cleartext just because DPAPI hiccuped.
    return protectionFailureFallback(plainValue);
}

QString SecretVault::protectionFailureFallback(const QString &plainValue)
{
    if (plainValue.isEmpty()) return {};
#ifdef Q_OS_WIN
    // Fail closed: this platform HAS an OS backend, so a protection failure
    // must not turn into a plaintext write. An empty result tells the caller
    // "do not write anything — keep the value that is already stored".
    return {};
#else
    // Documented platform limit: there is no OS backend at all on POSIX, so
    // the value is stored marked as explicitly unprotected.
    return QString::fromLatin1(kPlainPrefix) + plainValue;
#endif
}

SecretVault::Protection SecretVault::protectionOf(const QString &storedValue)
{
    if (storedValue.isEmpty()) return Protection::Empty;
    if (storedValue.startsWith(QString::fromLatin1(kEncodedPrefix))) return Protection::Protected;
    if (storedValue.startsWith(QString::fromLatin1(kPlainPrefix))) return Protection::PlaintextMarked;
    return Protection::Invalid;
}

QString SecretVault::decrypt(const QString &storedValue)
{
#ifdef Q_OS_WIN
    if (protectionOf(storedValue) != Protection::Protected) return {};
    const QByteArray blob = QByteArray::fromBase64(
        storedValue.mid(QString::fromLatin1(kEncodedPrefix).size()).toLatin1(),
        QByteArray::AbortOnBase64DecodingErrors);
    const auto bytes = transformBlob(blob, false);
    if (bytes.size() % sizeof(char16_t) != 0) return {};
    return QString::fromUtf16(reinterpret_cast<const char16_t *>(bytes.constData()),
                              bytes.size() / sizeof(char16_t));
#else
    return protectionOf(storedValue) == Protection::PlaintextMarked
        ? storedValue.mid(QString::fromLatin1(kPlainPrefix).size()) : QString();
#endif
}

#ifdef Q_OS_WIN
QByteArray SecretVault::protectStorageKey(const QByteArray &key)
{
    if (key.size() != 32) return {};
    const auto blob = transformBlob(key, true, kStorageDomain);
    return blob.isEmpty() ? QByteArray() : kStoragePrefix + blob.toBase64(QByteArray::Base64UrlEncoding);
}

QByteArray SecretVault::openStorageKey(const QByteArray &envelope)
{
    if (!envelope.startsWith(kStoragePrefix)) return {};
    const auto blob = QByteArray::fromBase64(envelope.mid(sizeof(kStoragePrefix) - 1),
                                             QByteArray::Base64UrlEncoding | QByteArray::AbortOnBase64DecodingErrors);
    const auto key = transformBlob(blob, false, kStorageDomain);
    return key.size() == 32 ? key : QByteArray();
}
#endif
