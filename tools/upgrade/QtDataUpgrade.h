#pragma once

#include <QString>
#include <functional>

namespace QtDataUpgrade {

enum class Mode { Check, Apply, Rollback };

struct Result {
    QString error;
    int files = 0;
    int checked = 0;
    int changed = 0;
    int completed = 0;
    int failed = 0;
    int sessions = 0;
    int messages = 0;
    int attachments = 0;
    int secrets = 0;
    int licenses = 0;
    bool restored = false;
};

// Only the standalone maintenance executable and its tests link this code.
Result run(const QString &root, Mode mode, const std::function<bool(int)> &progress = {});

}
