#include "exec/apex.hpp"

#include <cstdlib>
#include <iostream>
#include <string>
#include <string_view>

namespace {
constexpr std::string_view kDbArchive = "./DB_DATA_ARCHIVE/";
constexpr std::string_view kHelpInfo =
    "Usage: apex [COMMAND] [OPTIONS]\n"
    "\n"
    "Commands:\n"
    "  build      Build an RDF database.\n"
    "  query      Query an RDF database.\n"
    "  server     Start APEX HTTP server.\n"
    "  train      Train on an database.\n"
    "  test       Test on an database.\n"
    "\n"
    "Options:\n"
    "  -h, --help  Show this help message and exit.\n"
    "\n"
    "Commands:\n"
    "\n"
    "  build\n"
    "    Build an RDF database.\n"
    "\n"
    "    Usage: apex build [OPTIONS]\n"
    "\n"
    "    Options:\n"
    "      -d, --database <PATH>   Specify the name or path of the database.\n"
    "      -f, --file <FILE>       Specify the input N-Triples file to build the database.\n"
    "\n"
    "  query\n"
    "    Query an RDF database.\n"
    "\n"
    "    Usage: apex query [OPTIONS]\n"
    "\n"
    "    Options:\n"
    "      -d, --database <PATH>   Specify the name or path of the database.\n"
    "      -f, --file <FILE>       Specify the file containing the queries.\n"
    "      -t, --threads <NUM>     Specify the number of threads (default: 32).\n"
    "      -p, --print             Print query results (default: on for query).\n"
    "      --no-print              Do not print query results.\n"
    "\n"
    "  server\n"
    "    Start APEX HTTP server.\n"
    "\n"
    "    Usage: apex server [OPTIONS]\n"
    "\n"
    "    Options:\n"
    "      --host <HOST>           Bind host (default: 0.0.0.0).\n"
    "      --port <PORT>           Bind port (default: 8080).\n"
    "      -t, --threads <NUM>     Query threads for API requests (default: 32).\n"
    "      --data-dir <DIR>        Database archive directory (default: ./DB_DATA_ARCHIVE).\n"
    "      -d, --database <NAME>   Optional database to load at startup.\n"
    "      --max-upload-mb <NUM>   Max upload payload in MB (default: 20480).\n"
    "\n"
    "  train\n"
    "    Train variable order generator.\n"
    "\n"
    "    Usage: apex train [OPTIONS]\n"
    "\n"
    "    Options:\n"
    "      -d, --database <PATH>   Specify the name or path of the database.\n"
    "      -f, --file <FILE>       Specify the file containing the queries to train.\n"
    "      -t, --threads <NUM>     Specify the number of threads (default: 32).\n"
    "\n"
    "  test\n"
    "    Test an RDF database.\n"
    "\n"
    "    Usage: apex test [OPTIONS]\n"
    "\n"
    "    Options:\n"
    "      -d, --database <PATH>   Specify the name or path of the database.\n"
    "      -f, --file <FILE>       Specify the file containing the queries to test.\n"
    "      -t, --threads <NUM>     Specify the number of threads (default: 32).\n"
    "      -p, --print             Print query results (default: off for test).\n"
    "      --no-print              Do not print query results.\n";

[[noreturn]] void PrintHelpAndExit(int code) {
    std::cout << kHelpInfo << std::endl;
    std::exit(code);
}

bool ParsePositiveUInt(const std::string& raw, unsigned int& out) {
    if (raw.empty() || raw[0] == '-')
        return false;
    try {
        size_t pos = 0;
        unsigned long value = std::stoul(raw, &pos, 10);
        if (pos != raw.size() || value == 0 || value > 65535)
            return false;
        out = static_cast<unsigned int>(value);
        return true;
    } catch (...) {
        return false;
    }
}

std::string NormalizeDbPath(const std::string& db_path_raw) {
    if (db_path_raw.empty())
        return {};
    if (db_path_raw.find('/') != std::string::npos)
        return db_path_raw;
    return std::string(kDbArchive) + db_path_raw;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc == 1) {
        std::cout << kHelpInfo << std::endl;
        std::cerr << "error: the following arguments are required: command" << std::endl;
        return 1;
    }

    const std::string command = argv[1];
    if (command == "-h" || command == "--help") {
        PrintHelpAndExit(0);
    }
    if (command != "build" && command != "query" && command != "server" && command != "train" &&
        command != "test") {
        std::cout << kHelpInfo << std::endl;
        std::cerr << "error: unrecognized command: " << command << std::endl;
        return 1;
    }

    if (command == "server")
        return apex::Server(argc - 1, argv + 1);

    std::string db_path;
    std::string file_path;
    unsigned int max_threads = 32;
    bool print_results = (command == "query");
    auto consume_value = [&](int& i, const std::string& flag) -> std::string {
        if (i + 1 >= argc || argv[i + 1][0] == '-') {
            std::cerr << "error: argument " << flag << ": expected one argument" << std::endl;
            std::exit(1);
        }
        return argv[++i];
    };

    for (int i = 2; i < argc; ++i) {
        const std::string flag = argv[i];
        if (flag == "-h" || flag == "--help") {
            PrintHelpAndExit(0);
        }
        if (flag == "-d" || flag == "--database") {
            db_path = consume_value(i, flag);
            continue;
        }
        if (flag == "-f" || flag == "--file") {
            file_path = consume_value(i, flag);
            continue;
        }
        if (command != "build" && (flag == "-t" || flag == "--threads")) {
            const std::string raw = consume_value(i, flag);
            if (!ParsePositiveUInt(raw, max_threads)) {
                std::cerr << "error: invalid thread count: " << raw << std::endl;
                return 1;
            }
            continue;
        }
        if ((command == "query" || command == "test") && (flag == "-p" || flag == "--print")) {
            print_results = true;
            continue;
        }
        if ((command == "query" || command == "test") && flag == "--no-print") {
            print_results = false;
            continue;
        }

        std::cerr << "error: unrecognized arguments: " << flag << std::endl;
        return 1;
    }

    if (db_path.empty() || file_path.empty()) {
        std::cerr << "usage: apex " << command << " -d <DATABASE> -f <FILE>"
                  << (command == "build" ? "" : " [-t THREADS]") << std::endl;
        std::cerr << "apex: error: the following arguments are required: -d/--database and -f/--file" << std::endl;
        return 1;
    }

    if (command == "build") {
        apex::Create(db_path, file_path);
    } else if (command == "query") {
        apex::Query(NormalizeDbPath(db_path), file_path, max_threads, print_results);
    } else if (command == "train") {
        apex::Train(NormalizeDbPath(db_path), file_path, max_threads);
    } else if (command == "test") {
        apex::Test(NormalizeDbPath(db_path), file_path, max_threads, print_results);
    }
    return 0;
}
