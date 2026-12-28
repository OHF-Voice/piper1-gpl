# Builds libpiper
cmake_minimum_required(VERSION 3.26)

# Include cmake modules from directory 'cmake'.
list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_LIST_DIR}/cmake")

# Save time and space (150MB) by downloading archives instead of cloning them.
option(PIPER_USE_GIT_CLONE "Clone external dependencies using Git instead of downloading an archive" ON)

project(piper LANGUAGES C CXX)

# When this file is not added as sub project.
if (PROJECT_IS_TOP_LEVEL)
    set(PIPER_IS_TOP_LEVEL "ON")
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(MSVC)
    # Keep source and narrow string literals in UTF-8 on every Windows code page.
    add_compile_options(/utf-8)
endif()

include(PiperHelper)
include(ExternalProject)

# Install location for espeak-ng
if (NOT ESPEAKNG_BUILD_DIR)
	set(ESPEAKNG_BUILD_DIR ${CMAKE_BINARY_DIR}/espeak_ng)
endif ()
if (NOT ESPEAKNG_INSTALL_DIR)
	set(ESPEAKNG_INSTALL_DIR ${CMAKE_BINARY_DIR}/espeak_ng-install)
endif ()
set(ESPEAKNG_DATA_SRC ${ESPEAKNG_INSTALL_DIR}/share/espeak-ng-data)

# Separate native and cross build trees so CMake does not reuse incompatible platform state.
if(CMAKE_CROSSCOMPILING)
    set(ESPEAKNG_BUILD_MODE "target")
else()
    set(ESPEAKNG_BUILD_MODE "native")
endif()
set(ESPEAKNG_BINARY_DIR ${ESPEAKNG_BUILD_DIR}/src/espeak_ng_external-${ESPEAKNG_BUILD_MODE}-build)

# ucd-tools is built (not installed) by espeak-ng, so we reference its static
# library directly from the build tree. Multi-config generators (e.g. Visual
# Studio) place the output in a per-config subdirectory whose name is only
# known at build time, so resolve it with a $<CONFIG> generator expression.
# Single-config generators (Unix Makefiles, Ninja) write directly into the
# build directory with no subdirectory.
get_property(IS_MULTI_CONFIG GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
if(IS_MULTI_CONFIG)
    set(UCD_CONFIG_SUBDIR "$<CONFIG>/")
else()
    set(UCD_CONFIG_SUBDIR "")
endif()

# Use the same mode-specific build tree as espeak-ng so native and cross builds link against their own ucd-tools library.
set(UCD_TOOLS_DIR ${ESPEAKNG_BINARY_DIR}/src/ucd-tools)

if(CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
    # MSVC emits .lib files (espeak-ng is re-exported from piper.dll)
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
]=])

# Clear cached cross-compilation settings to prevent a prior target
# configuration from affecting a native build.
set(ESPEAKNG_CMAKE_ARGS
    -U CMAKE_SYSTEM_NAME
    -U CMAKE_TOOLCHAIN_FILE
)
# Apply the target toolchain only when the parent build is cross-compiling.
if(CMAKE_CROSSCOMPILING)
    list(APPEND ESPEAKNG_CMAKE_ARGS
        -DCMAKE_TOOLCHAIN_FILE:FILEPATH=${CMAKE_TOOLCHAIN_FILE}
        -DCMAKE_SYSTEM_NAME=${CMAKE_SYSTEM_NAME}
    )
endif()


if(PIPER_USE_GIT_CLONE)
    set(ESPEAK_NG_DOWNLOAD
        GIT_REPOSITORY https://github.com/espeak-ng/espeak-ng.git
        GIT_TAG 212928b394a96e8fd2096616bfd54e17845c48f6  # 2025-Mar-22
    )
else()
    set(ESPEAK_NG_DOWNLOAD
        URL https://github.com/espeak-ng/espeak-ng/archive/212928b394a96e8fd2096616bfd54e17845c48f6.tar.gz
        URL_HASH SHA256=1f201cabc73e569a7cb434d40d3b30980f923010f8ecd4d1c4ae94691ac2888a
    )
endif()

ExternalProject_Add(espeak_ng_external
    ${ESPEAK_NG_DOWNLOAD}
    PREFIX ${ESPEAKNG_BUILD_DIR}
    BINARY_DIR ${ESPEAKNG_BINARY_DIR}
    PATCH_COMMAND ${CMAKE_COMMAND} -DESPEAKNG_SOURCE_DIR=<SOURCE_DIR> -P ${ESPEAKNG_PATCH_SCRIPT}
    CMAKE_ARGS
        ${ESPEAKNG_CMAKE_ARGS}
        -DCMAKE_INSTALL_PREFIX=${ESPEAKNG_INSTALL_DIR}
        -DCMAKE_BUILD_TYPE=${CMAKE_BUILD_TYPE}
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

if(CMAKE_CROSSCOMPILING)
    find_program(ESPEAKNG_HOST_C_COMPILER NAMES cc gcc NO_CMAKE_FIND_ROOT_PATH REQUIRED)
    find_program(ESPEAKNG_HOST_CXX_COMPILER NAMES c++ g++ NO_CMAKE_FIND_ROOT_PATH REQUIRED)

    ExternalProject_Add(espeak_ng_host_data_external
        DEPENDS espeak_ng_external
        SOURCE_DIR ${ESPEAKNG_BUILD_DIR}/src/espeak_ng_external
        BINARY_DIR ${ESPEAKNG_BUILD_DIR}/host-data-build
        DOWNLOAD_COMMAND ""
        UPDATE_COMMAND ""
        PATCH_COMMAND ""
        CMAKE_GENERATOR ${CMAKE_GENERATOR}
        CMAKE_ARGS
            -DCMAKE_C_COMPILER:FILEPATH=${ESPEAKNG_HOST_C_COMPILER}
            -DCMAKE_CXX_COMPILER:FILEPATH=${ESPEAKNG_HOST_CXX_COMPILER}
            -DCMAKE_INSTALL_PREFIX=${ESPEAKNG_BUILD_DIR}/host-data-install
            -DCMAKE_BUILD_TYPE=${CMAKE_BUILD_TYPE}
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
            -DENABLE_TESTS:BOOL=OFF
            "-DCMAKE_C_FLAGS=-D_FILE_OFFSET_BITS=64 -DN_PATH_HOME=4096 -I${ESPEAKNG_BUILD_DIR}/src/espeak_ng_external/src/ucd-tools/src/include"
            "-DCMAKE_CXX_FLAGS=-D_FILE_OFFSET_BITS=64 -DN_PATH_HOME=4096 -I${ESPEAKNG_BUILD_DIR}/src/espeak_ng_external/src/ucd-tools/src/include"
        BUILD_COMMAND ${CMAKE_COMMAND} --build <BINARY_DIR> --target data
        INSTALL_COMMAND ${CMAKE_COMMAND} -E copy_directory <BINARY_DIR>/espeak-ng-data ${ESPEAKNG_DATA_SRC}
    )
endif()

include_directories(
    ${ESPEAKNG_INSTALL_DIR}/include
)

# ---- open_jtalk (Japanese frontend: text -> full-context labels) ---
#
# Built from tsukumijima/open_jtalk, the same fork pyopenjtalk-plus vendors
# (this is what the ja_JA voice was trained with). Only the frontend sources
# are compiled - no hts_engine waveform code. The fork already ships a CMake
# build at src/CMakeLists.txt producing a single `openjtalk` static library
# from jpcommon, mecab, mecab2njd, njd, njd2jpcommon, njd_set_* and text2mecab.
#
# Notes:
# - The fork declares cmake_minimum_required(VERSION 3.5), so CMake >= 4 needs
#   -DCMAKE_POLICY_VERSION_MINIMUM=3.5.
# - Its configure_file() writes mecab/src/config.h into the *source* tree, so
#   multi-ABI builds (e.g. Android) must build ABIs serially, not in parallel.
set(OPENJTALK_BUILD_DIR ${CMAKE_BINARY_DIR}/open_jtalk)
set(OPENJTALK_SRC_DIR ${OPENJTALK_BUILD_DIR}/src/openjtalk_external/src)
set(OPENJTALK_LIB_DIR
    ${OPENJTALK_BUILD_DIR}/src/openjtalk_external-build)

# Multi-config generators (e.g. Visual Studio) place the library in a
# per-config subdirectory whose name is only known at build time, so
# resolve it with a $<CONFIG> generator expression - the same pattern
# used for the ucd library above. Single-config generators (Unix
# Makefiles, Ninja) write directly into the build directory.
if(IS_MULTI_CONFIG)
    set(OPENJTALK_CONFIG_SUBDIR "$<CONFIG>/")
else()
    set(OPENJTALK_CONFIG_SUBDIR "")
endif()

if(MSVC)
    set(OPENJTALK_STATIC_LIB
        ${OPENJTALK_LIB_DIR}/${OPENJTALK_CONFIG_SUBDIR}openjtalk.lib)
else()
    set(OPENJTALK_STATIC_LIB
        ${OPENJTALK_LIB_DIR}/${OPENJTALK_CONFIG_SUBDIR}libopenjtalk.a)
endif()

if(PIPER_USE_GIT_CLONE)
    set(OPENJTALK_DOWNLOAD
        GIT_REPOSITORY https://github.com/tsukumijima/open_jtalk.git
        # master as of 2026-09-12; re-pin deliberately on update
        GIT_TAG 4a1ef70897689d2ee6b8f9be35454a3a4b15b289
    )
else()
    set(OPENJTALK_DOWNLOAD
        URL https://github.com/tsukumijima/open_jtalk/archive/4a1ef70897689d2ee6b8f9be35454a3a4b15b289.tar.gz
        URL_HASH SHA256=aede59240df519019d344b0501d50230b566bdb97f795ee4f51b8a0930ed3754
    )
endif()

ExternalProject_Add(openjtalk_external
    ${OPENJTALK_DOWNLOAD}
    PREFIX ${OPENJTALK_BUILD_DIR}
    SOURCE_SUBDIR src
    CMAKE_ARGS
        -DCMAKE_TOOLCHAIN_FILE:FILEPATH=${CMAKE_TOOLCHAIN_FILE}
        -DCMAKE_SYSTEM_NAME=${CMAKE_SYSTEM_NAME}
        -DCMAKE_INSTALL_PREFIX=${OPENJTALK_BUILD_DIR}/install
        -DCMAKE_BUILD_TYPE=${CMAKE_BUILD_TYPE}
        -DBUILD_SHARED_LIBS:BOOL=OFF
        -DCMAKE_POSITION_INDEPENDENT_CODE:BOOL=ON
        -DCMAKE_POLICY_VERSION_MINIMUM=3.5
    BUILD_BYPRODUCTS
        ${OPENJTALK_STATIC_LIB}
    UPDATE_DISCONNECTED TRUE
    # open_jtalk defines no install rules: headers come from the
    # source tree and the library from the build tree, so there is
    # nothing to install. The default install step must be skipped
    # explicitly - on Windows it runs MSBuild on an INSTALL project
    # that a project without install rules never generates (MSB1009).
    INSTALL_COMMAND ""
)

set(OPENJTALK_INCLUDE_DIRS
    ${OPENJTALK_SRC_DIR}/jpcommon
    ${OPENJTALK_SRC_DIR}/mecab/src
    ${OPENJTALK_SRC_DIR}/mecab2njd
    ${OPENJTALK_SRC_DIR}/njd
    ${OPENJTALK_SRC_DIR}/njd2jpcommon
    ${OPENJTALK_SRC_DIR}/njd_set_accent_phrase
    ${OPENJTALK_SRC_DIR}/njd_set_accent_type
    ${OPENJTALK_SRC_DIR}/njd_set_digit
    ${OPENJTALK_SRC_DIR}/njd_set_long_vowel
    ${OPENJTALK_SRC_DIR}/njd_set_pronunciation
    ${OPENJTALK_SRC_DIR}/njd_set_unvoiced_vowel
    ${OPENJTALK_SRC_DIR}/text2mecab
)

# ---- onnxruntime ---

find_package(onnxruntime QUIET)

# Without a system onnxruntime or -DONNXRUNTIME_DIR, download a prebuilt one
# into <root>/lib/onnxruntime-<platform>-<version>/, with include/ and lib/
# laid out like Microsoft's release archives.
if(NOT TARGET onnxruntime::onnxruntime AND NOT DEFINED ONNXRUNTIME_DIR)
    if(NOT DEFINED ONNXRUNTIME_VERSION)
        set(ONNXRUNTIME_VERSION "1.22.0")
    endif()

    # ONNXRUNTIME_PREFIX names the directory, ONNXRUNTIME_RID is the platform
    # in the NuGet package
    if(WIN32)
        # Windows x86-64
        set(ONNXRUNTIME_PREFIX "onnxruntime-win-x64-${ONNXRUNTIME_VERSION}")
        set(ONNXRUNTIME_RID "win-x64")
        set(ONNXRUNTIME_EXT "zip")
    elseif (APPLE)
        if(CMAKE_SYSTEM_PROCESSOR STREQUAL x86_64)
            # MacOS x86-64
            set(ONNXRUNTIME_PREFIX "onnxruntime-osx-x86_64-${ONNXRUNTIME_VERSION}")
            set(ONNXRUNTIME_RID "osx-x64")
        elseif(CMAKE_SYSTEM_PROCESSOR STREQUAL arm64)
            # MacOS Apple Silicon
            set(ONNXRUNTIME_PREFIX "onnxruntime-osx-arm64-${ONNXRUNTIME_VERSION}")
            set(ONNXRUNTIME_RID "osx-arm64")
        else()
            message(FATAL_ERROR "Unsupported architecture for onnxruntime")
        endif()

        set(ONNXRUNTIME_EXT "tgz")
    else()
        if(CMAKE_SYSTEM_PROCESSOR STREQUAL x86_64)
            # Linux x86-64
            set(ONNXRUNTIME_PREFIX "onnxruntime-linux-x64-${ONNXRUNTIME_VERSION}")
            set(ONNXRUNTIME_RID "linux-x64")
        elseif(CMAKE_SYSTEM_PROCESSOR STREQUAL aarch64)
            # Linux ARM 64-bit
            set(ONNXRUNTIME_PREFIX "onnxruntime-linux-aarch64-${ONNXRUNTIME_VERSION}")
            set(ONNXRUNTIME_RID "linux-arm64")
        elseif(CMAKE_SYSTEM_PROCESSOR STREQUAL armv7l)
            # Linux ARM 32-bit: not in the NuGet package
            set(ONNXRUNTIME_PREFIX "onnxruntime-linux-arm32-${ONNXRUNTIME_VERSION}")
            if(NOT DEFINED ONNXRUNTIME_URL)
                set(ONNXRUNTIME_URL "https://github.com/synesthesiam/prebuilt-apps/releases/download/v1.0/onnxruntime-linux-arm32-${ONNXRUNTIME_VERSION}.tgz")
            endif()
        else()
            message(FATAL_ERROR "Unsupported architecture for onnxruntime")
        endif()

        set(ONNXRUNTIME_EXT "tgz")
    endif()

    if(NOT DEFINED ONNXRUNTIME_SHA256)
        if(NOT DEFINED ONNXRUNTIME_URL AND ONNXRUNTIME_VERSION STREQUAL "1.22.0")
            # Microsoft.ML.OnnxRuntime.1.22.0.nupkg, which matches the SHA512 in
            # the nuget.org catalog. Set ONNXRUNTIME_SHA256 for another version.
            set(ONNXRUNTIME_SHA256 "d571e63a2329baacb713f441e65ad75284de354db6e1ac435fe4bebbb417986a")
        else()
            set(ONNXRUNTIME_SHA256 "")
        endif()
    endif()

    set(ONNXRUNTIME_DIR "${CMAKE_CURRENT_LIST_DIR}/lib/${ONNXRUNTIME_PREFIX}")
    set(ONNXRUNTIME_DOWNLOAD_DIR "${CMAKE_CURRENT_LIST_DIR}/download")

    if(NOT EXISTS "${ONNXRUNTIME_DIR}")
        if(DEFINED ONNXRUNTIME_URL)
            # A .zip or .tgz laid out like Microsoft's release archives, which
            # extracts to a directory like lib/onnxruntime-linux-x64-1.22.0/
            set(ONNXRUNTIME_FILENAME "${ONNXRUNTIME_PREFIX}.${ONNXRUNTIME_EXT}")
            PiperHelper_download("${ONNXRUNTIME_URL}" "${ONNXRUNTIME_DOWNLOAD_DIR}/${ONNXRUNTIME_FILENAME}" "${ONNXRUNTIME_SHA256}")
            file(ARCHIVE_EXTRACT INPUT "${ONNXRUNTIME_DOWNLOAD_DIR}/${ONNXRUNTIME_FILENAME}" DESTINATION "${CMAKE_CURRENT_LIST_DIR}/lib")
        else()
            # Microsoft's NuGet package: one archive for every platform, with
            # the headers in build/native/include and the libraries in
            # runtimes/<rid>/native
            set(ONNXRUNTIME_FILENAME "microsoft.ml.onnxruntime.${ONNXRUNTIME_VERSION}.nupkg")
            set(ONNXRUNTIME_NUGET_URL "https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime/${ONNXRUNTIME_VERSION}/${ONNXRUNTIME_FILENAME}")
            if(NOT ONNXRUNTIME_SHA256)
                message(WARNING "No SHA256 for onnxruntime ${ONNXRUNTIME_VERSION}; set ONNXRUNTIME_SHA256 to verify the download")
            endif()
            PiperHelper_download("${ONNXRUNTIME_NUGET_URL}" "${ONNXRUNTIME_DOWNLOAD_DIR}/${ONNXRUNTIME_FILENAME}" "${ONNXRUNTIME_SHA256}")

            set(nuget_dir "${ONNXRUNTIME_DOWNLOAD_DIR}/nuget-${ONNXRUNTIME_VERSION}")
            set(native_dir "${nuget_dir}/runtimes/${ONNXRUNTIME_RID}/native")
            set(staging_dir "${ONNXRUNTIME_DIR}.part")
            file(REMOVE_RECURSE "${nuget_dir}" "${staging_dir}")
            file(ARCHIVE_EXTRACT INPUT "${ONNXRUNTIME_DOWNLOAD_DIR}/${ONNXRUNTIME_FILENAME}" DESTINATION "${nuget_dir}"
                PATTERNS "build/native/include/*" "runtimes/${ONNXRUNTIME_RID}/native/*" "LICENSE" "ThirdPartyNotices.txt")

            file(MAKE_DIRECTORY "${staging_dir}/lib")
            file(COPY "${nuget_dir}/build/native/include/" DESTINATION "${staging_dir}/include")
            file(COPY "${nuget_dir}/LICENSE" "${nuget_dir}/ThirdPartyNotices.txt" DESTINATION "${staging_dir}")

            # Give the library the file names of the release archives, which
            # its embedded name (install name or soname) refers to
            if(WIN32)
                file(COPY "${native_dir}/" DESTINATION "${staging_dir}/lib")
            elseif(APPLE)
                # Install name: @rpath/libonnxruntime.<version>.dylib
                file(COPY_FILE "${native_dir}/libonnxruntime.dylib" "${staging_dir}/lib/libonnxruntime.${ONNXRUNTIME_VERSION}.dylib")
                file(CREATE_LINK "libonnxruntime.${ONNXRUNTIME_VERSION}.dylib" "${staging_dir}/lib/libonnxruntime.dylib" SYMBOLIC)
            else()
                # Soname: libonnxruntime.so.<major>
                string(REGEX MATCH "^[0-9]+" onnxruntime_major "${ONNXRUNTIME_VERSION}")
                file(COPY_FILE "${native_dir}/libonnxruntime.so" "${staging_dir}/lib/libonnxruntime.so.${ONNXRUNTIME_VERSION}")
                file(CREATE_LINK "libonnxruntime.so.${ONNXRUNTIME_VERSION}" "${staging_dir}/lib/libonnxruntime.so.${onnxruntime_major}" SYMBOLIC)
                file(CREATE_LINK "libonnxruntime.so.${onnxruntime_major}" "${staging_dir}/lib/libonnxruntime.so" SYMBOLIC)
                file(COPY "${native_dir}/libonnxruntime_providers_shared.so" DESTINATION "${staging_dir}/lib")
            endif()

            file(RENAME "${staging_dir}" "${ONNXRUNTIME_DIR}")
            file(REMOVE_RECURSE "${nuget_dir}")
        endif()
    endif()
endif()

if(DEFINED ONNXRUNTIME_DIR)
    find_library(ONNXRUNTIME_LIB NAMES onnxruntime PATHS ${ONNXRUNTIME_DIR}/lib NO_CMAKE_FIND_ROOT_PATH REQUIRED)
    add_library(onnxruntime::onnxruntime UNKNOWN IMPORTED)
    set_target_properties(onnxruntime::onnxruntime PROPERTIES
        IMPORTED_LOCATION ${ONNXRUNTIME_LIB}
        INTERFACE_INCLUDE_DIRECTORIES ${ONNXRUNTIME_DIR}/include
    )
    if (WIN32)
        get_filename_component(ONNXRUNTIME_LIB_DIR ${ONNXRUNTIME_LIB} DIRECTORY)
        cmake_path(REPLACE_EXTENSION ONNXRUNTIME_LIB LAST_ONLY "dll" OUTPUT_VARIABLE ONNXRUNTIME_DLL)
    endif()
endif()

# ---- linting ----

include(ClangTidy.cmake)

# ---- libpiper ---

add_library(piper SHARED)
PiperHelper_AddForCoverage(piper)
target_sources(piper
    PUBLIC
    include/piper.h
    include/chinese_phonemizer.h
    include/json.hpp
    include/piper_impl.hpp
    PRIVATE
    src/piper.cpp
    src/chinese_phonemizer.cpp
    src/japanese_phonemizer.cpp
    src/japanese_phonemizer.h
)

enable_clang_tidy(piper)

add_dependencies(piper espeak_ng_external openjtalk_external)
target_include_directories(piper PUBLIC
    ${ESPEAKNG_INSTALL_DIR}/include
    ${OPENJTALK_INCLUDE_DIRS}
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(piper
    ${ESPEAKNG_STATIC_LIB}
    ${UCD_STATIC_LIB}
    ${OPENJTALK_STATIC_LIB}
    onnxruntime::onnxruntime
)

# ---- libpiper static ---

add_library(piper-static STATIC)
PiperHelper_AddForCoverage(piper-static)
target_sources(piper-static
    PUBLIC
    include/piper.h
    PRIVATE
    include/chinese_phonemizer.h
    include/json.hpp
    include/piper_impl.hpp
    src/piper.cpp
    src/chinese_phonemizer.cpp
    src/japanese_phonemizer.cpp
    src/japanese_phonemizer.h
)

# Prevent dll-exports on WIN32 builds.
target_compile_definitions(piper-static PUBLIC BUILDING_LIBPIPER_STATIC)
add_library(piper::static ALIAS piper-static)

add_dependencies(piper-static espeak_ng_external openjtalk_external)
if(CMAKE_CROSSCOMPILING)
    # Ensure host-generated data is available before cross-compiled CLI tests run.
    add_dependencies(piper-static espeak_ng_host_data_external)
endif()
target_include_directories(piper-static
    PRIVATE
    ${ESPEAKNG_INSTALL_DIR}/include
    ${OPENJTALK_INCLUDE_DIRS}
    ${ONNXRUNTIME_DIR}/include
    PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_directories(piper-static
    PUBLIC
    ${ONNXRUNTIME_DIR}/lib
)
target_link_libraries(piper-static
    PRIVATE
    ${ESPEAKNG_STATIC_LIB}
    ${UCD_STATIC_LIB}
    ${OPENJTALK_STATIC_LIB}
    onnxruntime::onnxruntime
)

# ---- piper exe ---

# Set folder for IDE when supported.
set(CMAKE_FOLDER "Piper Utilities")
add_subdirectory(src/main)
unset(CMAKE_FOLDER)

# ---- version
file(READ ${CMAKE_CURRENT_LIST_DIR}/../setup.py SETUP_PY_CONTENTS)
string(REGEX MATCH "version=\"([0-9]+\\.[0-9]+\\.[0-9]+)\"" _ ${SETUP_PY_CONTENTS})
set(PIPER_VERSION ${CMAKE_MATCH_1})

if(PIPER_VERSION)
  message(STATUS "Parsed Piper Version: ${PIPER_VERSION}")
  target_compile_definitions(piper PRIVATE PIPER_VERSION="${PIPER_VERSION}")
else()
  message(WARNING "Could not parse version from setup.py")
endif()

# Windows DLL export for Chinese phonemizer symbols (fixes LNK2019)
target_compile_definitions(piper PRIVATE BUILDING_LIBPIPER)


# ---- install ---

include(GNUInstallDirs)

if(WIN32)
    install(TARGETS piper
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    )
else()
    install(TARGETS piper
        DESTINATION ${CMAKE_INSTALL_LIBDIR}
    )
endif()

install(
    FILES ${CMAKE_CURRENT_SOURCE_DIR}/include/piper.h
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)

if(DEFINED ONNXRUNTIME_DIR)
    if(WIN32)
        install(
            DIRECTORY ${ONNXRUNTIME_DIR}/lib/
            DESTINATION ${CMAKE_INSTALL_BINDIR}
            FILES_MATCHING PATTERN "*.dll"
            PATTERN "cmake" EXCLUDE
            PATTERN "pkgconfig" EXCLUDE
        )
        install(
            DIRECTORY ${ONNXRUNTIME_DIR}/lib/
            DESTINATION ${CMAKE_INSTALL_LIBDIR}
            PATTERN "*.dll" EXCLUDE
            PATTERN "cmake" EXCLUDE
            PATTERN "pkgconfig" EXCLUDE
        )
    else()
        install(
            DIRECTORY ${ONNXRUNTIME_DIR}/lib/
            DESTINATION ${CMAKE_INSTALL_LIBDIR}
            PATTERN "cmake" EXCLUDE
            PATTERN "pkgconfig" EXCLUDE
        )
    endif()
endif()

# Copy espeak-ng-data
if(CMAKE_CROSSCOMPILING)
    install(CODE "
        if(NOT EXISTS \"${ESPEAKNG_DATA_SRC}/phondata\")
            execute_process(
                COMMAND \"${CMAKE_COMMAND}\" --build \"${CMAKE_BINARY_DIR}\" --target espeak_ng_host_data_external
                COMMAND_ERROR_IS_FATAL ANY
            )
        endif()
    ")
endif()

install(
    DIRECTORY ${ESPEAKNG_DATA_SRC}
    DESTINATION ${CMAKE_INSTALL_DATAROOTDIR}
)

if(WIN32)
    # The CLI looks next to its executable; retain the shared API data above.
    install(
        DIRECTORY ${ESPEAKNG_DATA_SRC}
        DESTINATION ${CMAKE_INSTALL_BINDIR}
    )
endif()

# ----------------
# Testing
# ----------------

option(PIPER_BUILD_TESTS "Build piper tests" OFF)

if(PIPER_BUILD_TESTS)
    enable_testing()
    set(CMAKE_FOLDER "Piper Tests")
    add_subdirectory(tests)
    unset(CMAKE_FOLDER)
endif()

# Optional subdirectory to add tests/apps during development or dynamically by workflows.
if((PIPER_IS_TOP_LEVEL) AND EXISTS ${CMAKE_CURRENT_LIST_DIR}/tests/app)
    add_subdirectory(tests/app)
endif()

# ---- clang format ---

# Do not propagate the format target when piper is imported with FetchContent.
if(PIPER_IS_TOP_LEVEL)

    find_program(CLANG_FORMAT clang-format)

    set(CLANG_FORMAT_ARGS "-i" CACHE STRING "Arguments for clang-format")

    if(CLANG_FORMAT)
        file(GLOB_RECURSE FORMAT_SOURCES
            "src/*.cpp"
            "src/*.h"
            "src/*.hpp"
            "tests/*.cpp"
            "tests/*.h"
            "tests/*.hpp"
            "include/piper.h"
            "include/piper_impl.hpp"
        )
        # Set folder for IDE when supported.
        set(CMAKE_FOLDER "Piper Utilities")
        add_custom_target(format
            COMMAND ${CLANG_FORMAT} ${CLANG_FORMAT_ARGS} ${FORMAT_SOURCES}
            COMMENT "Formatting C/C++ files with clang-format"
        )
        unset(CMAKE_FOLDER)
        message(STATUS "Added 'format' target to run clang-format.")
    else()
        message(WARNING "clang-format not found. The 'format' target will not be available.")
    endif()
endif()
