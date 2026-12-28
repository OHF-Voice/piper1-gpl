# Builds Python module for Piper using espeak-ng and cmake.
#
# This is called automatically by scikit-build from setup.py.
cmake_minimum_required(VERSION 3.26)
project(piper LANGUAGES C CXX)

# Set the C++ standard to 17 for all projects which is required for the SfCompiler package.
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_C_STANDARD 17)

# When using this directory as the root for a C++ project only.
# It includes libpiper only when it is fetched with the 'FetchContent' cmake module
# which in that case the 'PROJECT_IS_TOP_LEVEL' variable is 'OFF'.
# This makes setting the 'SOURCE_SUBDIR' variable to 'libpiper' unnecessary.
# For using the this directory as a C++ root project set the variable to 'ON'.
option(PIPER_LIB_ONLY "Force root project to build C++ libpiper only" OFF)

if(NOT PROJECT_IS_TOP_LEVEL OR PIPER_LIB_ONLY)
    # Set variable to propagate the toplevel to the libpiper subproject.
    set(PIPER_IS_TOP_LEVEL "${PROJECT_IS_TOP_LEVEL}")
    # Testing must be enabled at the top-level project otherwise CTest will not work.
    if (PIPER_IS_TOP_LEVEL AND PIPER_BUILD_TESTS)
        enable_testing()
    endif()
    add_subdirectory(libpiper)
    return()
endif()

include(ExternalProject)

# scikit-build-core will forward Python_* variables
find_package(Python COMPONENTS Development.Module Development.SABIModule REQUIRED)

# Install location for espeak-ng
set(ESPEAKNG_BUILD_DIR ${CMAKE_BINARY_DIR}/espeak_ng)
set(ESPEAKNG_INSTALL_DIR ${CMAKE_BINARY_DIR}/espeak_ng-install)

# ucd-tools is built, not installed. Multi-config generators place its static
# library in a configuration subdirectory; single-config generators do not.
get_property(IS_MULTI_CONFIG GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
if(IS_MULTI_CONFIG)
    set(UCD_CONFIG_SUBDIR "$<CONFIG>/")
else()
    set(UCD_CONFIG_SUBDIR "")
endif()

set(UCD_TOOLS_DIR ${ESPEAKNG_BUILD_DIR}/src/espeak_ng_external-build/src/ucd-tools)

if(WIN32)
    # Special handling for Windows
    set(ESPEAKNG_STATIC_LIB ${ESPEAKNG_INSTALL_DIR}/lib/espeak-ng.lib)
    set(UCD_STATIC_LIB ${UCD_TOOLS_DIR}/${UCD_CONFIG_SUBDIR}ucd.lib)
else()
    set(ESPEAKNG_STATIC_LIB ${ESPEAKNG_INSTALL_DIR}/lib/libespeak-ng.a)
    set(UCD_STATIC_LIB ${UCD_TOOLS_DIR}/${UCD_CONFIG_SUBDIR}libucd.a)
endif()

# espeak-ng's compat shims (unistd.h, endian.h, getopt.h) test
# `#if __has_include_next(...)`, which MSVC 14.52 (Visual Studio 2026) rejects
# with C7780 because MSVC has no __has_include_next. Backport of espeak-ng
# 021e465, which defines it as 0 when the compiler lacks it. Drop this once the
# pinned commit includes that fix.
set(ESPEAKNG_PATCH_SCRIPT ${CMAKE_CURRENT_BINARY_DIR}/espeak_ng_patch.cmake)
file(WRITE ${ESPEAKNG_PATCH_SCRIPT} [=[
foreach(header unistd endian getopt)
    set(path "${ESPEAKNG_SOURCE_DIR}/src/include/compat/${header}.h")
    file(READ "${path}" content)
    string(FIND "${content}" "#ifndef __has_include_next" guarded)
    if(guarded EQUAL -1)
        set(anchor "#if __has_include_next(<${header}.h>)")
        string(FIND "${content}" "${anchor}" anchor_pos)
        if(anchor_pos EQUAL -1)
            message(FATAL_ERROR "${path}: '${anchor}' not found")
        endif()
        string(REPLACE "${anchor}" "#ifndef __has_include_next // MSVC has no __has_include_next\n#define __has_include_next(header) 0\n#endif\n\n${anchor}" content "${content}")
        file(WRITE "${path}" "${content}")
    endif()
endforeach()

# espeak-ng's Kyrgyz phoneme table gives five consonants an `ipa` line that
# repeats the ASCII mnemonic (tS dZ S N X), so they come out as literal letters
# instead of IPA. Uzbek imports ky/tS for "ch", so uz emitted `tS`; Piper's
# phoneme map has no `S`, so "ch" reached training as a bare `t`. Without those
# lines espeak-ng derives tʃ dʒ ʃ ŋ χ from the mnemonic, as it does for every
# other language. Upstream fix: espeak-ng/espeak-ng#2727. Drop this once the
# pinned commit includes it.
set(path "${ESPEAKNG_SOURCE_DIR}/phsource/ph_kyrgyz")
file(READ "${path}" content)
foreach(mnemonic tS dZ S N X)
    string(REPLACE "\n  ipa ${mnemonic}\n" "\n" content "${content}")
endforeach()
file(WRITE "${path}" "${content}")

# On Windows, espeak-ng lists voice files with FindFirstFileA, which reads a
# path in the ANSI code page, but opens them with fopen and stat, which read it
# in the code page of the C locale (UTF-8 once espeak_ng_Initialize has set it).
# No non-ASCII path is right for both, so voices under a directory such as
# C:\Users\José were not found. List them with FindFirstFileW instead,
# converting in the C runtime's code page, so every file function reads a path
# the same way. Not upstream yet.
set(path "${ESPEAKNG_SOURCE_DIR}/src/libespeak-ng/voices.c")
file(READ "${path}" content)
string(FIND "${content}" "piper_crt_code_page" patched)
if(patched EQUAL -1)
    # Arguments, not a list: the C code has semicolons
    function(replace_in_content match replacement)
        string(FIND "${content}" "${match}" match_pos)
        if(match_pos EQUAL -1)
            message(FATAL_ERROR "${path}: '${match}' not found")
        endif()
        string(REPLACE "${match}" "${replacement}" content "${content}")
        set(content "${content}" PARENT_SCOPE)
    endfunction()

    replace_in_content(
        "static void GetVoices(const char *path, int len_path_voices, int is_language_file)"
        "#if PLATFORM_WINDOWS\n#include <locale.h>\n\n// Code page of the file names that fopen and stat read (Piper patch)\nstatic UINT piper_crt_code_page(void)\n{\n\tif (___lc_codepage_func() == CP_UTF8)\n\t\treturn CP_UTF8;\n\treturn AreFileApisANSI() ? CP_ACP : CP_OEMCP;\n}\n#endif\n\nstatic void GetVoices(const char *path, int len_path_voices, int is_language_file)")
    replace_in_content(
        "WIN32_FIND_DATAA FindFileData;"
        "WIN32_FIND_DATAW FindFileData;\n\twchar_t wide_fname[sizeof(path_home)+100];\n\tchar found_name[MAX_PATH*4];\n\tUINT fname_code_page = piper_crt_code_page();")
    replace_in_content(
        "hFind = FindFirstFileA(fname, &FindFileData);"
        "if (MultiByteToWideChar(fname_code_page, 0, fname, -1, wide_fname, sizeof(wide_fname)/sizeof(wide_fname[0])) != 0)\n\t\thFind = FindFirstFileW(wide_fname, &FindFileData);")
    replace_in_content(
        "sprintf(fname, \"%s%c%s\", path, PATHSEP, FindFileData.cFileName);"
        "if (WideCharToMultiByte(fname_code_page, 0, FindFileData.cFileName, -1, found_name, sizeof(found_name), NULL, NULL) == 0)\n\t\t\t\tcontinue;\n\t\t\tsprintf(fname, \"%s%c%s\", path, PATHSEP, found_name);")
    replace_in_content(
        "FindNextFileA(hFind, &FindFileData)"
        "FindNextFileW(hFind, &FindFileData)")
    replace_in_content(
        "#undef UNICODE // we need FindFirstFileA() which takes an 8-bit c-string"
        "// Piper patch: list with the wide functions, see piper_crt_code_page()")
    file(WRITE "${path}" "${content}")
endif()

# espeak-ng's Assamese rules spell out, letter by letter, any word that has
# - ড় or ঢ়: their rules are filed under two-letter group names (ড or ঢ plus
#   the nukta U+09BC), which never match. File them under the one-letter
#   forms U+09DC and U+09DD instead.
# - ড়, ঢ় or য় typed as letter + nukta. That is the NFC form, because the
#   one-letter forms are composition exclusions, so it is what most text has.
#   Replace it with the one-letter form.
# - the Bengali র (U+09B0) where Assamese writes ৰ (U+09F0). Read it as ৰ.
# Odia ୱ (U+0B71, wa) has no rule at all, so words with it are spelled out
# too; read it as ଵ (U+0B35), which has one. The letters are built from their
# UTF-8 bytes because an editor that normalizes text would silently change
# them. Not upstream yet.
string(ASCII 224 166 161 dda)          # U+09A1
string(ASCII 224 166 162 ddha)         # U+09A2
string(ASCII 224 166 175 ya)           # U+09AF
string(ASCII 224 166 176 bengali_ra)   # U+09B0
string(ASCII 224 166 188 nukta)        # U+09BC
string(ASCII 224 167 156 rra)          # U+09DC
string(ASCII 224 167 157 rha)          # U+09DD
string(ASCII 224 167 159 yya)          # U+09DF
string(ASCII 224 167 176 assamese_ra)  # U+09F0
string(ASCII 224 172 181 odia_va)      # U+0B35
string(ASCII 224 173 177 odia_wa)      # U+0B71
foreach(lang as or)
    set(path "${ESPEAKNG_SOURCE_DIR}/dictsource/${lang}_rules")
    file(READ "${path}" content)
    if(lang STREQUAL "as")
        set(marker "\n${bengali_ra}\t")
        set(replacements "${ya}${nukta}\t${yya}\n${dda}${nukta}\t${rra}\n${ddha}${nukta}\t${rha}\n${bengali_ra}\t${assamese_ra}\n")
    else()
        set(marker "\n${odia_wa}\t")
        set(replacements "${odia_wa}\t${odia_va}\n")
    endif()
    string(FIND "${content}" "${marker}" patched)
    if(patched EQUAL -1)
        if(lang STREQUAL "as")
            foreach(letter "${dda}" "${ddha}")
                string(FIND "${content}" "\n.group ${letter}${nukta}\n" group_pos)
                if(group_pos EQUAL -1)
                    message(FATAL_ERROR "${path}: group for letter + nukta not found")
                endif()
            endforeach()
            string(REPLACE "${dda}${nukta}" "${rra}" content "${content}")
            string(REPLACE "${ddha}${nukta}" "${rha}" content "${content}")
        endif()
        set(anchor "\n.replace\n")
        string(FIND "${content}" "${anchor}" anchor_pos)
        if(anchor_pos EQUAL -1)
            message(FATAL_ERROR "${path}: '.replace' section not found")
        endif()
        string(REPLACE "${anchor}" "${anchor}${replacements}" content "${content}")
        file(WRITE "${path}" "${content}")
    endif()
endforeach()

# espeak-ng's Bengali rules handle ড়, ঢ় and য় typed as letter + nukta (the NFC
# form), but they then drop the vowel sign after the letter: the vowel-sign
# rules look for a consonant before them and find the nukta, so দিয়ে came out
# as "di" and বাড়ি as "bar.". Replace them with the one-letter forms, which
# read the vowel. The one-letter য় at the end of a word read "jo" (হয় as
# "hɔjo"), where letter + nukta read "j"; read it as "j" too, so text that was
# already NFC reads the same as before apart from the restored vowels.
set(path "${ESPEAKNG_SOURCE_DIR}/dictsource/bn_rules")
file(READ "${path}" content)
string(FIND "${content}" "\n${ya}${nukta}\t" patched)
if(patched EQUAL -1)
    set(final_ya "        ${yya} (_    jo")
    string(FIND "${content}" "${final_ya}" final_pos)
    if(final_pos EQUAL -1)
        message(FATAL_ERROR "${path}: word-final ya rule not found")
    endif()
    string(REPLACE "${final_ya}" "        ${yya} (_    j" content "${content}")
    set(anchor "\n.replace\n")
    string(FIND "${content}" "${anchor}" anchor_pos)
    if(anchor_pos EQUAL -1)
        message(FATAL_ERROR "${path}: '.replace' section not found")
    endif()
    string(REPLACE "${anchor}" "${anchor}${ya}${nukta}\t${yya}\n${dda}${nukta}\t${rra}\n${ddha}${nukta}\t${rha}\n" content "${content}")
    file(WRITE "${path}" "${content}")
endif()
]=])

ExternalProject_Add(espeak_ng_external
    GIT_REPOSITORY https://github.com/espeak-ng/espeak-ng.git
    GIT_TAG 724808c5a83f9ef95fdd0db886ba7ba537ff224a  # 2026-Apr-06
    PREFIX ${ESPEAKNG_BUILD_DIR}
    PATCH_COMMAND ${CMAKE_COMMAND} -DESPEAKNG_SOURCE_DIR=<SOURCE_DIR> -P ${ESPEAKNG_PATCH_SCRIPT}
    CMAKE_ARGS
        -DCMAKE_INSTALL_PREFIX=${ESPEAKNG_INSTALL_DIR}
        -DBUILD_SHARED_LIBS:BOOL=OFF
        -DCMAKE_POSITION_INDEPENDENT_CODE:BOOL=ON
        -DUSE_ASYNC:BOOL=OFF
        -DUSE_MBROLA:BOOL=OFF
        -DUSE_LIBSONIC:BOOL=OFF
        -DUSE_LIBPCAUDIO:BOOL=OFF
        -DUSE_KLATT:BOOL=OFF
        -DUSE_SPEECHPLAYER:BOOL=OFF
        -DEXTRA_cmn:BOOL=ON
        -DEXTRA_ru:BOOL=ON
        # N_PATH_HOME sizes espeak-ng's data directory buffer. It defaults to
        # PATH_MAX on Linux but only 160 bytes elsewhere, and a longer path is
        # silently truncated and replaced by the build-time PATH_ESPEAK_DATA.
        #
        # Need to explicitly add ucd include directory for CI
        "-DCMAKE_C_FLAGS=-D_FILE_OFFSET_BITS=64 -DN_PATH_HOME=4096 -I${ESPEAKNG_BUILD_DIR}/src/espeak_ng_external/src/ucd-tools/src/include"
        "-DCMAKE_CXX_FLAGS=-D_FILE_OFFSET_BITS=64 -DN_PATH_HOME=4096 -I${ESPEAKNG_BUILD_DIR}/src/espeak_ng_external/src/ucd-tools/src/include"
    BUILD_BYPRODUCTS
        ${ESPEAKNG_STATIC_LIB}
        ${UCD_STATIC_LIB}
    UPDATE_DISCONNECTED TRUE
)

include_directories(
    ${ESPEAKNG_INSTALL_DIR}/include
)

# espeak bridge
add_library(espeakbridge MODULE
    src/piper_tts/espeakbridge.c
)

add_dependencies(espeakbridge espeak_ng_external)
target_link_libraries(espeakbridge
    ${ESPEAKNG_STATIC_LIB}
    ${UCD_STATIC_LIB}
    Python::SABIModule
)
target_include_directories(espeakbridge PRIVATE
    ${ESPEAKNG_INSTALL_DIR}/include
)

if(WIN32)
    # Fix dll thunk issue (__imp_SYMBOL not found)
    target_compile_definitions(espeakbridge PRIVATE LIBESPEAK_NG_EXPORT)

    # Fix .dll suffix
    set_target_properties(espeakbridge PROPERTIES
        PREFIX ""
        SUFFIX ".pyd"
    )
else()
    set_target_properties(espeakbridge PROPERTIES
        PREFIX ""
    )
endif()

install(TARGETS espeakbridge
    LIBRARY DESTINATION .
    RUNTIME DESTINATION .
)

# Copy espeak-ng-data
set(DATA_SRC ${CMAKE_BINARY_DIR}/espeak_ng-install/share/espeak-ng-data)
set(DATA_DST ${CMAKE_CURRENT_SOURCE_DIR}/src/piper_tts/espeak-ng-data)

add_custom_target(copy_espeak_ng_data ALL
    COMMAND ${CMAKE_COMMAND} -E copy_directory ${DATA_SRC} ${DATA_DST}
    DEPENDS espeak_ng_external
    COMMENT "Copying espeak-ng-data after espeak-ng external project builds"
)
