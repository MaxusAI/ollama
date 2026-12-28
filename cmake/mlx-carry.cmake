# MaxusAI: which MLX patches this platform's build carries, and how the MLX
# version stamp names them (ADR 0051).
#
# Included from two places that must agree:
#   - cmake/local.cmake applies the patches to the fetched (or overridden) MLX
#     source, through cmake/apply-git-patches.cmake;
#   - mlx/CMakeLists.txt stamps libmlx with `git describe`, which reports a
#     patched tree as -dirty. ollama_mlx_carry_id() lets it say -carry.<id>
#     instead, but only when the tree differs from the pinned commit by exactly
#     these patches. Any other edit keeps -dirty, which preflight refuses.

# Repository root, resolved from this file so both includers get the same path.
get_filename_component(_ollama_mlx_carry_root "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)

# The patch directories applied to the MLX source, in order.
#
# mlx/compat/mlx applies everywhere (upstream ollama's own carry directory).
# mlx/compat/mlx-metal applies on Apple builds only: its patches touch
# mlx/backend/metal, which no other platform compiles, so carrying them
# elsewhere would change a CUDA payload's MLX stamp, and fail its profile's pin,
# for code it never builds.
function(ollama_mlx_carry_dirs out)
    set(_dirs "${_ollama_mlx_carry_root}/mlx/compat/mlx")
    if(APPLE)
        list(APPEND _dirs "${_ollama_mlx_carry_root}/mlx/compat/mlx-metal")
    endif()
    set(${out} "${_dirs}" PARENT_SCOPE)
endfunction()

# Every carried patch file, in the order apply-git-patches.cmake applies them:
# directory by directory, and within a directory by file name.
function(ollama_mlx_carry_patches out)
    ollama_mlx_carry_dirs(_dirs)
    # In a configure, re-run it when a patch is added or removed.
    set(_glob_flags)
    if(NOT CMAKE_SCRIPT_MODE_FILE)
        set(_glob_flags CONFIGURE_DEPENDS)
    endif()
    set(_all)
    foreach(_dir IN LISTS _dirs)
        file(GLOB_RECURSE _patches ${_glob_flags} "${_dir}/*.patch")
        set(_entries)
        foreach(_patch IN LISTS _patches)
            get_filename_component(_name "${_patch}" NAME)
            list(APPEND _entries "${_name}|${_patch}")
        endforeach()
        list(SORT _entries)
        foreach(_entry IN LISTS _entries)
            string(REGEX REPLACE "^[^|]*\\|" "" _patch "${_entry}")
            list(APPEND _all "${_patch}")
        endforeach()
    endforeach()
    set(${out} "${_all}" PARENT_SCOPE)
endfunction()

# Re-run the calling configure whenever its stamp could go stale: a carried
# patch is added, removed or edited, a file a patch touches changes (the patch
# step applied, or someone edited it), or the checkout's HEAD moves.
#
# The stamp is computed at configure time, and a configure that last saw a
# clean tree registered nothing else to watch. Measured 2026-12-06: re-adding
# the patch to such a build applied it and compiled it, and the library still
# claimed the bare pin.
function(ollama_mlx_carry_watch source_dir)
    ollama_mlx_carry_patches(_patches)
    set(_deps ${_patches})
    foreach(_patch IN LISTS _patches)
        file(STRINGS "${_patch}" _headers REGEX "^diff --git a/")
        foreach(_header IN LISTS _headers)
            string(REGEX REPLACE "^diff --git a/(.*) b/.*$" "\\1" _file "${_header}")
            if(EXISTS "${source_dir}/${_file}")
                list(APPEND _deps "${source_dir}/${_file}")
            endif()
        endforeach()
    endforeach()
    find_package(Git QUIET)
    if(GIT_FOUND)
        execute_process(COMMAND "${GIT_EXECUTABLE}" rev-parse --path-format=absolute --git-path HEAD
            WORKING_DIRECTORY "${source_dir}"
            OUTPUT_VARIABLE _head OUTPUT_STRIP_TRAILING_WHITESPACE
            RESULT_VARIABLE _rc ERROR_QUIET)
        if(_rc EQUAL 0 AND EXISTS "${_head}")
            list(APPEND _deps "${_head}")
        endif()
    endif()
    list(REMOVE_DUPLICATES _deps)
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${_deps})
endfunction()

# Sets <out> to an 8-hex id of the carried patch set when the git checkout at
# <source_dir> is exactly HEAD plus those patches, and to "" otherwise.
#
# The comparison builds HEAD + patches in a scratch index (GIT_INDEX_FILE) and
# diffs the working tree against it, so it neither touches the checkout's own
# index nor writes objects into its repository. Untracked files are ignored, as
# `git describe --dirty` ignores them.
#
# The id is a hash of the patch files' contents in apply order: two builds with
# the same id carry the same patches, and editing, adding or removing a patch
# changes it.
function(ollama_mlx_carry_id source_dir out)
    set(${out} "" PARENT_SCOPE)
    ollama_mlx_carry_patches(_patches)
    if(NOT _patches)
        return()
    endif()
    find_package(Git QUIET)
    if(NOT GIT_FOUND)
        return()
    endif()

    set(_index "${CMAKE_CURRENT_BINARY_DIR}/ollama-mlx-carry.index")
    file(REMOVE "${_index}")
    set(_git ${CMAKE_COMMAND} -E env "GIT_INDEX_FILE=${_index}" "${GIT_EXECUTABLE}")

    execute_process(COMMAND ${_git} read-tree HEAD
        WORKING_DIRECTORY "${source_dir}"
        RESULT_VARIABLE _rc OUTPUT_QUIET ERROR_QUIET)
    set(_ok FALSE)
    if(_rc EQUAL 0)
        set(_ok TRUE)
        set(_digests "")
        foreach(_patch IN LISTS _patches)
            execute_process(COMMAND ${_git} apply --cached --whitespace=nowarn "${_patch}"
                WORKING_DIRECTORY "${source_dir}"
                RESULT_VARIABLE _rc OUTPUT_QUIET ERROR_QUIET)
            if(NOT _rc EQUAL 0)
                set(_ok FALSE)
                break()
            endif()
            file(SHA256 "${_patch}" _digest)
            string(APPEND _digests "${_digest}\n")
        endforeach()
    endif()
    if(_ok)
        # A fresh index has no stat data; refresh so the diff compares content.
        # Its exit status is non-zero whenever files differ, which diff-files
        # reports below, so it is not checked here.
        execute_process(COMMAND ${_git} update-index -q --refresh
            WORKING_DIRECTORY "${source_dir}"
            OUTPUT_QUIET ERROR_QUIET)
        execute_process(COMMAND ${_git} diff-files --quiet
            WORKING_DIRECTORY "${source_dir}"
            RESULT_VARIABLE _rc OUTPUT_QUIET ERROR_QUIET)
        if(NOT _rc EQUAL 0)
            set(_ok FALSE)
        endif()
    endif()
    file(REMOVE "${_index}")

    if(_ok)
        string(SHA256 _id "${_digests}")
        string(SUBSTRING "${_id}" 0 8 _id)
        set(${out} "${_id}" PARENT_SCOPE)
    endif()
endfunction()
