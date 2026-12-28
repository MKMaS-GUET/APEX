#include <chrono>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "exec/apex.hpp"
#include "index/index_builder.hpp"
#include "index/index_retriever.hpp"
#include "query/query_executor.hpp"
#include "query/sub_query_executor.hpp"
#include "utils/uds_service.hpp"

namespace apex {

namespace {
constexpr char kCppSocketPath[] = "/tmp/apex_cpp.sock";
constexpr char kPySocketPath[] = "/tmp/apex_py.sock";

std::vector<std::string> LoadQueries(const std::string& query_path) {
    std::vector<std::string> sparqls;
    std::ifstream in(query_path, std::ifstream::in);
    if (in.is_open()) {
        std::string sparql;
        while (std::getline(in, sparql)) {
            if (!sparql.empty() && sparql.back() == '\r')
                sparql.pop_back();
            if (sparql.find_first_not_of(" \t\r\n\f") == std::string::npos)
                continue;
            sparqls.push_back(std::move(sparql));
        }
        in.close();
    }
    return sparqls;
}
}  // namespace

void Create(const std::string& db_name, const std::string& data_file) {
    auto beg = std::chrono::high_resolution_clock::now();

    IndexBuilder builder(db_name, data_file);
    if (!builder.Build()) {
        std::cerr << "Building index data failed, terminal the process." << std::endl;
        exit(1);
    }

    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> diff = end - beg;
    std::cout << "create " << db_name << " takes " << diff.count() << " ms." << std::endl;
}

void Query(const std::string& db_path, const std::string& query_path, unsigned int max_threads) {
    if (db_path != "" and query_path != "") {
        double total_time = 0;
        double execute_time = 0;
        double traverse_time = 0;
        double gen_result_time = 0;
        bool print = false;
        std::shared_ptr<IndexRetriever> index = std::make_shared<IndexRetriever>(db_path, print);
        std::vector<std::string> sparqls = LoadQueries(query_path);
        if (sparqls.empty())
            return;
        std::ios::sync_with_stdio(false);
        for (long unsigned int i = 0; i < sparqls.size(); i++) {
            const std::string& sparql = sparqls[i];
            SPARQLParser parser = SPARQLParser(sparql);
            QueryExecutor executor = QueryExecutor(index, parser, max_threads);
            executor.Query();
            uint64_t result_count = executor.PrintResult(print);

            double exec_ms = executor.execute_cost();
            double traverse_ms = executor.build_group_cost();
            double gen_res_ms = executor.gen_result_cost();
            double query_time = exec_ms + gen_res_ms;
            std::cout << "[" << i + 1 << "/" << sparqls.size() << "] " << result_count << " result(s), execute "
                      << exec_ms << " ms, traverse " << traverse_ms << " ms, gen_result " << gen_res_ms
                      << " ms, total " << query_time << " ms." << std::endl;
            execute_time += exec_ms;
            traverse_time += traverse_ms;
            gen_result_time += gen_res_ms;
            total_time += query_time;
        }
        std::cout << "avg execute time: " << execute_time / sparqls.size() << " ms." << std::endl;
        std::cout << "avg traverse time: " << traverse_time / sparqls.size() << " ms." << std::endl;
        std::cout << "avg gen result time: " << gen_result_time / sparqls.size() << " ms." << std::endl;
        std::cout << "avg query time: " << total_time / sparqls.size() << " ms." << std::endl;
        return;
    }
}

void Train(const std::string& db_path, const std::string& query_path, unsigned int max_threads) {
    if (db_path != "" and query_path != "") {
        auto beg = std::chrono::high_resolution_clock::now();
        bool print = false;
        std::shared_ptr<IndexRetriever> index = std::make_shared<IndexRetriever>(db_path, print);
        std::vector<std::string> sparqls = LoadQueries(query_path);
        UDSService service = UDSService(kCppSocketPath, kPySocketPath);
        service.sendMessage(std::to_string(index->predicate_cnt()));

        std::ios::sync_with_stdio(false);
        for (long unsigned int i = 0; i < sparqls.size(); i++) {
            SPARQLParser parser = SPARQLParser(sparqls[i]);
            QueryExecutor executor = QueryExecutor(index, parser, max_threads);
            executor.Train(service);
        }
        service.sendMessage("train end");
        auto end = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double, std::milli> diff = end - beg;
        std::cout << "train " << sparqls.size() << " queries takes " << diff.count() << " ms." << std::endl;
        return;
    }
}

void Test(const std::string& db_path, const std::string& query_path, unsigned int max_threads) {
    if (db_path != "" and query_path != "") {
        double total_time = 0;
        double gen_plan_time = 0;
        double execute_time = 0;
        double traverse_time = 0;
        double gen_result_time = 0;
        bool print = false;
        std::shared_ptr<IndexRetriever> index = std::make_shared<IndexRetriever>(db_path, print);
        std::vector<std::string> sparqls = LoadQueries(query_path);
        if (sparqls.empty())
            return;

        UDSService service = UDSService(kCppSocketPath, kPySocketPath);

        std::ios::sync_with_stdio(false);
        for (long unsigned int i = 0; i < sparqls.size(); i++) {
            const std::string& sparql = sparqls[i];
            SPARQLParser parser = SPARQLParser(sparql);
            QueryExecutor executor = QueryExecutor(index, parser, max_threads);
            executor.Test(service);
            uint64_t result_count = executor.PrintResult(false);

            double plan_ms = executor.gen_plan_cost();
            double exec_ms = executor.execute_cost();
            double traverse_ms = executor.build_group_cost();
            double gen_res_ms = executor.gen_result_cost();
            double query_time = exec_ms + gen_res_ms;
            std::cout << "[" << i + 1 << "/" << sparqls.size() << "] " << result_count << " result(s), plan "
                      << plan_ms << " ms, execute " << exec_ms << " ms, traverse " << traverse_ms
                      << " ms, gen_result " << gen_res_ms << " ms, total " << query_time << " ms." << std::endl;

            gen_plan_time += plan_ms;
            execute_time += exec_ms;
            traverse_time += traverse_ms;
            gen_result_time += gen_res_ms;
            total_time += query_time;
        }
        std::cout << "avg gen plan time: " << gen_plan_time / sparqls.size() << " ms." << std::endl;
        std::cout << "avg execute time: " << execute_time / sparqls.size() << " ms." << std::endl;
        std::cout << "avg traverse time: " << traverse_time / sparqls.size() << " ms." << std::endl;
        std::cout << "avg gen result time: " << gen_result_time / sparqls.size() << " ms." << std::endl;
        std::cout << "avg query time: " << total_time / sparqls.size() << " ms." << std::endl;
        return;
    }
}

}  // namespace apex
