cmake_minimum_required(VERSION 3.27)
project(omlx_ingress_json LANGUAGES C CXX)

set(CMAKE_C_STANDARD 99)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Python 3.11 REQUIRED COMPONENTS Interpreter Development.Module)
execute_process(
  COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
  OUTPUT_STRIP_TRAILING_WHITESPACE
  OUTPUT_VARIABLE NB_DIR
)
list(APPEND CMAKE_PREFIX_PATH "${NB_DIR}")
find_package(nanobind CONFIG REQUIRED)

add_library(yyjson_vendor STATIC vendor/yyjson.c)
set_target_properties(yyjson_vendor PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(yyjson_vendor PUBLIC vendor)

nanobind_add_module(_omlx_ingress_json NB_STATIC ingress_json_nb.cpp)
target_link_libraries(_omlx_ingress_json PRIVATE yyjson_vendor)
target_compile_options(_omlx_ingress_json PRIVATE -O3 -Wall -Wextra -Werror)
