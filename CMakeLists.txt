# katric branch: HavoqGT as a header-only library for katric's competitor adapter (no executables, no tests, no
# KaGen / Metall / UMap / HDF5 / CGAL). The triangle count needs only MPI, Boost (headers) and threads.
cmake_minimum_required(VERSION 3.15)
project(havoqgt LANGUAGES CXX)

find_package(MPI REQUIRED)
find_package(Boost REQUIRED CONFIG)
set(THREADS_PREFER_PTHREAD_FLAG ON)
find_package(Threads REQUIRED)

add_library(havoqgt INTERFACE)
add_library(havoqgt::havoqgt ALIAS havoqgt)
target_include_directories(havoqgt INTERFACE ${CMAKE_CURRENT_LIST_DIR}/include)
target_link_libraries(havoqgt INTERFACE MPI::MPI_CXX Boost::headers Threads::Threads)
# as upstream's include_link_boost: the headers use boost::bind's global placeholders
target_compile_definitions(havoqgt INTERFACE BOOST_BIND_GLOBAL_PLACEHOLDERS=1)
target_compile_features(havoqgt INTERFACE cxx_std_17)
