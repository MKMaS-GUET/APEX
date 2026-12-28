set(this apex_lib)

file(GLOB_RECURSE srcs CONFIGURE_DEPENDS
        dictionary/*.cpp
        index/*.cpp
        parser/*.cpp
        query/*.cpp
        utils/*.cpp)

add_library(${this} STATIC ${srcs})
# phmap is header-only and required by public headers (e.g., index_builder.hpp),
# so expose it transitively to dependents.
target_link_libraries(${this} PUBLIC phmap PRIVATE streamvbyte TBB::tbb)
set_target_properties(${this} PROPERTIES LINKER_LANGUAGE CXX)

find_package(Threads REQUIRED)
add_executable(apex exec/main.cpp exec/apex.cpp exec/server.cpp)
target_link_libraries(
        apex
        PRIVATE
        apex_lib
        httplib::httplib
        Threads::Threads
        ${SYSTEM_STDCXX_LIBRARY}
        ${SYSTEM_GCC_S_LIBRARY})

# The optional local benchmarks may be absent in a source-only checkout.
foreach(test_name IN ITEMS case_study index_roundtrip query_regression)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../tests/${test_name}.cpp")
        add_executable(apex_${test_name} EXCLUDE_FROM_ALL ../tests/${test_name}.cpp)
        target_link_libraries(apex_${test_name} PRIVATE apex_lib Threads::Threads)
    endif()
endforeach()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../benchmarks/query_benchmark.cpp")
    add_executable(apex_query_benchmark EXCLUDE_FROM_ALL ../benchmarks/query_benchmark.cpp)
    target_link_libraries(apex_query_benchmark PRIVATE apex_lib Threads::Threads)
endif()
