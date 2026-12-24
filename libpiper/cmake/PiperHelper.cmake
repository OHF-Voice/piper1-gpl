cmake_minimum_required(VERSION 3.26)

##!
# PiperHelper_DownloadModel(VOICE <voice-name> OUTPUT_DIR <var-out>)
#
function(PiperHelper_DownloadModel)
    cmake_parse_arguments(PARSE_ARGV 0 ARG "" "VOICE;OUTPUT_DIR" "")
    if (ARG_UNPARSED_ARGUMENTS)
        message(FATAL_ERROR "${CMAKE_CURRENT_FUNCTION}: Unknown arguments: ${ARG_UNPARSED_ARGUMENTS}")
    endif ()
    if(NOT ARG_VOICE OR NOT ARG_OUTPUT_DIR)
        message(FATAL_ERROR "${CMAKE_CURRENT_FUNCTION}: requires VOICE and OUTPUT_DIR arguments.")
    endif()

    string(REPLACE "/" "-" VOICE_DIR_NAME ${ARG_VOICE})
    set(MODEL_DIR "${CMAKE_BINARY_DIR}/models/${VOICE_DIR_NAME}")
    set(MODEL_PATH "${MODEL_DIR}/model.onnx")
    set(MODEL_CONFIG_PATH "${MODEL_PATH}.json")

    set(MODEL_BASE_URL "https://huggingface.co/rhasspy/piper-voices/resolve/main")
    set(MODEL_URL "${MODEL_BASE_URL}/${ARG_VOICE}.onnx")
    set(MODEL_CONFIG_URL "${MODEL_URL}.json")

    # Download model.onnx if it does not exist
    if(NOT EXISTS "${MODEL_PATH}")
        message(STATUS "Downloading ${MODEL_URL}")
        file(DOWNLOAD
            ${MODEL_URL}
            ${MODEL_PATH}
            SHOW_PROGRESS
            TLS_VERIFY ON
        )
    else()
        message(STATUS "Model already exists at ${MODEL_PATH}, skipping download.")
    endif()

    # Download model.onnx.json if it does not exist
    if(NOT EXISTS "${MODEL_CONFIG_PATH}")
        message(STATUS "Downloading ${MODEL_CONFIG_URL}")
        file(DOWNLOAD
            ${MODEL_CONFIG_URL}
            ${MODEL_CONFIG_PATH}
            SHOW_PROGRESS
            TLS_VERIFY ON
        )
    else()
        message(STATUS "Model config already exists at ${MODEL_CONFIG_PATH}, skipping download.")
    endif()

    set(${ARG_OUTPUT_DIR} ${MODEL_DIR} PARENT_SCOPE)
endfunction()

##!
# PiperHelper_DownloadG2pwData(OUTPUT_DIR <directory>)
#
function(PiperHelper_DownloadG2pwData)
    cmake_parse_arguments(PARSE_ARGV 0 ARG "" "OUTPUT_DIR" "")
    if (ARG_UNPARSED_ARGUMENTS)
        message(FATAL_ERROR "${CMAKE_CURRENT_FUNCTION}: Unknown arguments: ${ARG_UNPARSED_ARGUMENTS}")
    endif ()

    set(G2PW_DIR "${CMAKE_BINARY_DIR}/g2pw")
    file(MAKE_DIRECTORY ${G2PW_DIR})

    # Small dict files from GitYCC/g2pW – enough for mono/bopomofo hanzi path
    # raw.githubusercontent.com is flaky on GitHub hosted runners (403/22).
    # Try multiple mirrors: raw github, jsDelivr CDN, github.com raw.
    set(G2PW_URLS
        "https://raw.githubusercontent.com/GitYCC/g2pW/master/g2pw"
        "https://cdn.jsdelivr.net/gh/GitYCC/g2pW@master/g2pw"
        "https://github.com/GitYCC/g2pW/raw/master/g2pw"
    )

    # Phase 1 required files – must exist or CMake fails clearly.
    # Windows hosted runs previously only got char_bopomofo_dict.json and
    # skipped after a warning, causing Hanzi tests to fail with generic
    # PIPER_ERR. Now we require both source and bopomofo map.
    foreach(F IN ITEMS
            "char_bopomofo_dict.json"
            "bopomofo_to_pinyin_wo_tune_dict.json")
        # Clean up previous empty/corrupt artifact (CMake leaves 0-byte on HTTP error)
        if(EXISTS "${G2PW_DIR}/${F}")
            file(SIZE "${G2PW_DIR}/${F}" _existing_size)
            if(_existing_size EQUAL 0)
                file(REMOVE "${G2PW_DIR}/${F}")
            endif()
        endif()
        if(NOT EXISTS "${G2PW_DIR}/${F}")
            message(STATUS "Downloading g2pw ${F}")
            set(_dl_ok FALSE)
            set(_last_status "unknown")
            foreach(_base IN LISTS G2PW_URLS)
                if(_dl_ok)
                    break()
                endif()
                foreach(_attempt RANGE 1 2)
                    file(DOWNLOAD
                        "${_base}/${F}"
                        "${G2PW_DIR}/${F}"
                        SHOW_PROGRESS
                        TLS_VERIFY ON
                        STATUS dl_status
                    )
                    list(GET dl_status 0 dl_code)
                    set(_last_status "${dl_status} from ${_base}")
                    if(dl_code EQUAL 0)
                        # CMake may leave empty file on transient failure – verify size
                        file(SIZE "${G2PW_DIR}/${F}" _fsize)
                        if(_fsize GREATER 0)
                            set(_dl_ok TRUE)
                            message(STATUS "Downloaded ${F} from ${_base} (${_fsize} bytes)")
                            break()
                        else()
                            file(REMOVE "${G2PW_DIR}/${F}")
                            message(WARNING "Downloaded ${F} from ${_base} is empty (attempt ${_attempt}/2), retrying...")
                            set(dl_code 1)
                            set(dl_status "1;empty file")
                            set(_last_status "empty from ${_base}")
                        endif()
                    endif()
                    # Clean partial file before retry/fallback
                    file(REMOVE "${G2PW_DIR}/${F}")
                    if(_attempt LESS 2)
                        message(STATUS "Retry ${_attempt}/2 for ${F} from ${_base} after failure (${dl_status})")
                        execute_process(COMMAND ${CMAKE_COMMAND} -E sleep 3)
                    endif()
                endforeach()
                if(NOT _dl_ok)
                    # small backoff between mirrors
                    execute_process(COMMAND ${CMAKE_COMMAND} -E sleep 1)
                endif()
            endforeach()

            if(NOT _dl_ok)
                message(WARNING "Failed to download ${F} from all mirrors after attempts (${_last_status}), trying local fallbacks")
                # Ensure no empty leftover
                file(REMOVE "${G2PW_DIR}/${F}")
                if(EXISTS "/usr/local/lib/python3.12/dist-packages/g2pw/${F}")
                    file(COPY "/usr/local/lib/python3.12/dist-packages/g2pw/${F}"
                         DESTINATION "${G2PW_DIR}")
                elseif(EXISTS "/tmp/g2pw_full/${F}")
                    file(COPY "/tmp/g2pw_full/${F}"
                         DESTINATION "${G2PW_DIR}")
                endif()
                if(NOT EXISTS "${G2PW_DIR}/${F}")
                    message(FATAL_ERROR "Phase 1 required g2pw file ${F} missing in ${G2PW_DIR} after download attempts (${_last_status}). "
                        "Hanzi mono fallback needs char_bopomofo_dict.json + bopomofo_to_pinyin_wo_tune_dict.json. "
                        "GitHub hosted runners often hit raw.githubusercontent.com transient 403/22 – fixed with mirror list (raw + jsDelivr + github raw) + retry+remove-empty logic; "
                        "if still failing, check network or provide /tmp/g2pw_full/${F} as fallback.")
                endif()
            endif()
        endif()
    endforeach()

    # Phase 2 file – not required for monophonic Phase 1, optional
    set(F "bert-base-chinese_s2t_dict.txt")
    if(NOT EXISTS "${G2PW_DIR}/${F}")
        message(STATUS "Downloading g2pw ${F} (Phase 2 optional)")
        set(_dl2_ok FALSE)
        foreach(_base_opt IN LISTS G2PW_URLS)
            if(_dl2_ok)
                break()
            endif()
            file(DOWNLOAD
                "${_base_opt}/${F}"
                "${G2PW_DIR}/${F}"
                SHOW_PROGRESS
                TLS_VERIFY ON
                STATUS dl_status2
            )
            list(GET dl_status2 0 dl_code2)
            if(dl_code2 EQUAL 0)
                file(SIZE "${G2PW_DIR}/${F}" _fsize2)
                if(_fsize2 GREATER 0)
                    set(_dl2_ok TRUE)
                    break()
                else()
                    file(REMOVE "${G2PW_DIR}/${F}")
                endif()
            else()
                file(REMOVE "${G2PW_DIR}/${F}")
            endif()
        endforeach()
        if(NOT _dl2_ok)
            message(STATUS "Optional ${F} download failed (${dl_status2}) – continuing, Phase 2 deferred")
            if(EXISTS "/tmp/g2pw_full/${F}")
                file(COPY "/tmp/g2pw_full/${F}" DESTINATION "${G2PW_DIR}")
            endif()
        endif()
    endif()

    # MONOPHONIC/POLYPHONIC are not in g2pW repo – they live in model bundles.
    # Copy from /tmp/g2pw_full if we have it locally (built by us), otherwise
    # leave out – hasDicts() will be true from char_bopomofo + b2p for mono.
    foreach(F IN ITEMS "MONOPHONIC_CHARS.txt" "POLYPHONIC_CHARS.txt" "vocab.txt")
        if(NOT EXISTS "${G2PW_DIR}/${F}" AND EXISTS "/tmp/g2pw_full/${F}")
            file(COPY "/tmp/g2pw_full/${F}" DESTINATION "${G2PW_DIR}")
        endif()
    endforeach()

    set(${ARG_OUTPUT_DIR} ${G2PW_DIR} PARENT_SCOPE)
endfunction()

##!
# PiperHelp_AddForCoverage(<target>)
# Adds compiler and linker options to the given target,
#
function (PiperHelper_AddForCoverage _target)
    if (NOT TARGET ${_target})
        message(NOTICE "${CMAKE_CURRENT_FUNCTION}: Trying to add a non-existing target: ${_target}")
    endif()
    # Skip when build is not a coverage type.
    if (CMAKE_BUILD_TYPE STREQUAL "Coverage")
        # Get the type of the target.
        get_target_property(_type "${_target}" TYPE)
        # When the GNU compiler is involved.
        if (CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
            message(STATUS "Target '${_target}' added for coverage.")
            # No optimization when compiling for coverage.
            target_compile_options("${_target}" BEFORE PRIVATE -g -O0 -coverage -fprofile-arcs -ftest-coverage)
            # Only add linking options for target types that are linked.
            if (_type STREQUAL "EXECUTABLE" OR _type STREQUAL "SHARED_LIBRARY")
                target_link_options("${_target}" BEFORE PRIVATE -coverage)
                # Probably superfluous since it is probably linked already using the option.
                target_link_libraries("${_target}" gcov)
            endif ()
        endif ()
    endif ()
endfunction()

##!
# Download url to path unless it is already there. Fails on an HTTP error
# instead of saving the error page, and checks sha256 (when not empty) for a
# fresh download and for one left from an earlier configure.
#
function(PiperHelper_download url path sha256)
    if(EXISTS "${path}")
        if(NOT sha256)
            return()
        endif()

        file(SHA256 "${path}" existing_sha256)
        string(TOLOWER "${sha256}" expected_sha256)
        if(existing_sha256 STREQUAL expected_sha256)
            return()
        endif()

        message(STATUS "${path} does not match its SHA256; downloading it again")
        file(REMOVE "${path}")
    endif()

    set(hash_args "")
    if(sha256)
        set(hash_args EXPECTED_HASH "SHA256=${sha256}")
    endif()

    message(STATUS "Downloading ${url}")
    file(DOWNLOAD "${url}" "${path}.part" STATUS download_status TLS_VERIFY ON ${hash_args})
    list(GET download_status 0 download_code)
    if(NOT download_code EQUAL 0)
        list(GET download_status 1 download_message)
        file(REMOVE "${path}.part")
        message(FATAL_ERROR "Failed to download ${url}: ${download_message}")
    endif()

    file(RENAME "${path}.part" "${path}")
endfunction()
