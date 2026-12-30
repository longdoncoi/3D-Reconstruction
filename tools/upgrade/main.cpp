#include "QtDataUpgrade.h"

#include <QCoreApplication>
#include <QElapsedTimer>
#include <QJsonDocument>
#include <QJsonObject>
#include <QTextStream>

int main(int argc, char **argv)
{
    QCoreApplication app(argc, argv);
    const auto args = app.arguments();
    using namespace QtDataUpgrade;
    const QMap<QString, Mode> modes{{"--check", Mode::Check}, {"--apply", Mode::Apply},
                                    {"--rollback", Mode::Rollback}};
    if (args.size() != 3 || !modes.contains(args.at(1))) {
        QTextStream(stderr) << "Usage: QtDataUpgrade --check|--apply|--rollback DATA_ROOT\n";
        return 2;
    }
    QElapsedTimer timer;
    timer.start();
    const Result r = run(args.at(2), modes.value(args.at(1)));
    const QJsonObject summary{{"files", r.files}, {"verified", r.checked}, {"changes", r.changed},
                              {"completed", r.completed}, {"failed", r.failed},
                              {"pending", r.files - r.completed - r.failed}, {"sessions", r.sessions}, {"messages", r.messages},
                              {"attachmentFiles", r.attachments}, {"secrets", r.secrets},
                              {"licenses", r.licenses}, {"error", r.error},
                              {"restored", r.restored}, {"elapsedMs", timer.elapsed()}};
    QTextStream(stdout) << QJsonDocument(summary).toJson(QJsonDocument::Compact) << '\n';
    return r.error.isEmpty() ? 0 : 1;
}
