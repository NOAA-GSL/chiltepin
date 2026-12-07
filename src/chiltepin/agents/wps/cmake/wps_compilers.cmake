# SPDX-License-Identifier: Apache-2.0
#
# Compiler settings for WPS's CMake build, given as CMAKE_PROJECT_INCLUDE so
# CMake runs this at the end of WPS's project(). WPS enables its languages
# before project(), so the compilers have been found by then.
#
# WPS's configure_new takes these settings from a stanza of
# arch/configure.defaults, chosen by its description. Here they are chosen
# by the Fortran compiler CMake found, from FC, or as it searches PATH. Each
# supported compiler has a file in compilers/, named by its compiler ID, with
# the settings of its WPS 4.7.0 stanza:
#
#   WPS_DEFINITIONS          the C preprocessor definitions WPS reads
#   CHILTEPIN_WPS_FFLAGS     the Fortran flags, which make the intermediate
#                            files big-endian, as WPS reads and writes them
#   CHILTEPIN_WPS_CFLAGS     the stanza's C flags, if it has any
#
# The source form, free or fixed, is set by WPS for each target.

set(_chiltepin_wps_compiler
    "${CMAKE_CURRENT_LIST_DIR}/compilers/${CMAKE_Fortran_COMPILER_ID}.cmake")
if(NOT CMAKE_Fortran_COMPILER_ID OR NOT EXISTS "${_chiltepin_wps_compiler}")
  file(GLOB _chiltepin_wps_supported RELATIVE
       "${CMAKE_CURRENT_LIST_DIR}/compilers" "${CMAKE_CURRENT_LIST_DIR}/compilers/*.cmake")
  list(TRANSFORM _chiltepin_wps_supported REPLACE "\\.cmake$" "")
  list(SORT _chiltepin_wps_supported)
  list(JOIN _chiltepin_wps_supported ", " _chiltepin_wps_supported)
  message(FATAL_ERROR
    "Chiltepin has no WPS settings for the Fortran compiler "
    "${CMAKE_Fortran_COMPILER} (compiler ID '${CMAKE_Fortran_COMPILER_ID}'). "
    "Supported compiler IDs: ${_chiltepin_wps_supported}. Set FC to a "
    "supported Fortran compiler.")
endif()
include("${_chiltepin_wps_compiler}")
string(APPEND CMAKE_Fortran_FLAGS " ${CHILTEPIN_WPS_FFLAGS}")
string(APPEND CMAKE_C_FLAGS " ${CHILTEPIN_WPS_CFLAGS}")
message(STATUS "Chiltepin WPS settings for ${CMAKE_Fortran_COMPILER_ID}: "
               "Fortran ${CHILTEPIN_WPS_FFLAGS}, C ${CHILTEPIN_WPS_CFLAGS}, "
               "definitions ${WPS_DEFINITIONS}")

# WPS 4.7.0's g2 library includes jasper/jasper.h and png.h, but does not link
# JasPer or libpng, so it gets neither's include directory. The libraries WPS
# builds itself are installed in grib2/, whose headers are put first here.
if(BUILD_EXTERNALS)
  include_directories(BEFORE "${CMAKE_INSTALL_PREFIX}/grib2/include")
endif()

# What built WPS, for the install's record
file(WRITE "${CMAKE_BINARY_DIR}/chiltepin-compilers.txt"
  "fortran ${CMAKE_Fortran_COMPILER_ID} ${CMAKE_Fortran_COMPILER_VERSION} ${CMAKE_Fortran_COMPILER}\n"
  "c ${CMAKE_C_COMPILER_ID} ${CMAKE_C_COMPILER_VERSION} ${CMAKE_C_COMPILER}\n")
