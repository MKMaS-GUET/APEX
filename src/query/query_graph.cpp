#include <iostream>

#include "query/query_graph.hpp"

QueryGraph::Edge::Edge(uint id, Position pos, uint dst) : id(id), pos(pos), dst(dst) {}

void QueryGraph::AddVertex(std::pair<std::string, uint> vertex) {
    vertexes_.try_emplace(vertex.first, vertexes_.size());
    uint vartex_id = vertexes_[vertex.first];
    vertex_status_.try_emplace(vartex_id, 0);

    auto [it, inserted] = vertex_degree_.try_emplace(vartex_id, 1);
    if (!inserted)
        it->second += 1;
    if (est_size_[vartex_id] == 0 || vertex.second < est_size_[vartex_id])
        est_size_[vartex_id] = vertex.second;
}

void QueryGraph::AddEdge(std::pair<std::string, uint> src,
                         std::pair<std::string, uint> dst,
                         std::pair<uint, Position> edge) {
    AddVertex(src);
    AddVertex(dst);
    uint src_id = vertexes_[src.first];
    uint dst_id = vertexes_[dst.first];
    adjacency_list_[src_id].push_back({edge.first, edge.second, dst_id});
}

void QueryGraph::Init() {
    neighbors_.resize(vertexes_.size());
    for (const auto& [src, edges] : adjacency_list_) {
        for (const auto& edge : edges) {
            neighbors_[src].push_back(edge.dst);
            neighbors_[edge.dst].push_back(src);
        }
    }
    // Section V-A. If no vertex has degree > 1, the selector can choose
    // any unvisited vertex.
    bool any = false;
    for (auto& [id, state] : vertex_status_) {
        state = vertex_degree_[id] > 1;
        any |= state != 0;
    }
    if (!any)
        for (auto& [id, state] : vertex_status_)
            state = 1;
    is_first_variable_ = true;
}

void QueryGraph::Reset() {
    if (is_first_variable_)
        return;
    est_size_ = init_status.est_size;
    est_size_updated_ = init_status.est_size_updated;
    vertex_status_ = init_status.vertex_status;
}

void QueryGraph::UpdateQueryGraph(std::string variable, uint64_t cur_est_size) {
    auto it = vertexes_.find(variable);
    if (it == vertexes_.end())
        return;
    uint vertex_id = it->second;

    est_size_[vertex_id] = cur_est_size;
    // Once a vertex touches the processed prefix it remains selectable
    // until visited. Only the new vertex's neighbors need refreshing.
    if (is_first_variable_)
        for (auto& [id, state] : vertex_status_)
            state = 0;
    vertex_status_[vertex_id] = -1;
    if (vertex_id < neighbors_.size()) {
        for (uint neighbor : neighbors_[vertex_id]) {
            if (vertex_status_[neighbor] == -1)
                continue;
            vertex_status_[neighbor] = 1;
            if (!est_size_updated_[neighbor] || cur_est_size < est_size_[neighbor]) {
                est_size_[neighbor] = cur_est_size;
                est_size_updated_[neighbor] = 1;
            }
        }
    }

    if (is_first_variable_) {
        init_status.est_size = est_size_;
        init_status.est_size_updated = est_size_updated_;
        init_status.vertex_status = vertex_status_;
        is_first_variable_ = false;
    }
}

uint64_t QueryGraph::est_size(std::string var) {
    auto it = vertexes_.find(var);
    if (it == vertexes_.end())
        return 0;
    return est_size_[it->second];
}

std::string QueryGraph::ToString() {
    std::ostringstream json;
    json << "{\n";

    // 第一部分：vertex 按照 map 中的 value 排序输出
    json << "  \"vertices\": [\n";
    std::vector<std::pair<uint, std::string>> sorted_vertices;
    for (const auto& [var_name, vertex_id] : vertexes_)
        sorted_vertices.emplace_back(vertex_id, var_name);
    std::sort(sorted_vertices.begin(), sorted_vertices.end());

    for (size_t i = 0; i < sorted_vertices.size(); ++i) {
        json << "    \"" << sorted_vertices[i].second << "\"";
        if (i < sorted_vertices.size() - 1)
            json << ",";
        json << "\n";
    }
    json << "  ],\n";

    // 第二部分：边信息列表 (src, dst)
    json << "  \"edges\": [\n";
    bool first_edge = true;
    for (const auto& [src_id, edges] : adjacency_list_) {
        for (const auto& edge : edges) {
            if (!first_edge)
                json << ",\n";
            json << "    [" << src_id << ", " << edge.dst << "]";
            first_edge = false;
        }
    }
    json << "\n  ],\n";

    json << "  \"edge_features\": [\n";
    bool first_feature = true;
    for (const auto& [src_id, edges] : adjacency_list_) {
        for (const auto& edge : edges) {
            if (!first_feature)
                json << ",\n";
            json << "    [" << edge.id << ", " << static_cast<uint>(edge.pos) << "]";
            first_feature = false;
        }
    }
    json << "\n  ],\n";

    // 第三部分：vertex status
    json << "  \"status\": [\n";
    for (size_t i = 0; i < sorted_vertices.size(); ++i) {
        uint vertex_id = sorted_vertices[i].first;
        auto status_it = vertex_status_.find(vertex_id);
        int status = (status_it != vertex_status_.end()) ? status_it->second : 0;
        json << "    " << status;
        if (i < sorted_vertices.size() - 1)
            json << ",";
        json << "\n";
    }
    json << "  ],\n";

    json << "  \"degree\": [\n";
    for (size_t i = 0; i < sorted_vertices.size(); ++i) {
        uint vertex_id = sorted_vertices[i].first;
        auto size_it = vertex_degree_.find(vertex_id);
        uint64_t size = (size_it != vertex_degree_.end()) ? size_it->second : UINT_MAX;
        json << "    " << size;
        if (i < sorted_vertices.size() - 1)
            json << ",";
        json << "\n";
    }
    json << "  ],\n";

    // 第四部分：estimated size
    json << "  \"est_size\": [\n";
    for (size_t i = 0; i < sorted_vertices.size(); ++i) {
        uint vertex_id = sorted_vertices[i].first;
        auto size_it = est_size_.find(vertex_id);
        uint64_t size = (size_it != est_size_.end()) ? size_it->second : UINT_MAX;
        json << "    " << size;
        if (i < sorted_vertices.size() - 1)
            json << ",";
        json << "\n";
    }
    json << "  ]\n";

    json << "}";
    return json.str();
}