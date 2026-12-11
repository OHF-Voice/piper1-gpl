// Partially written by ChatGPT 2025-Jul-09

#define Py_LIMITED_API 0x03090000
#include <Python.h>
#include <espeak-ng/speak_lib.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <locale.h>
#include <windows.h>
#endif

#define CLAUSE_INTONATION_FULL_STOP 0x00000000
#define CLAUSE_INTONATION_COMMA 0x00001000
#define CLAUSE_INTONATION_QUESTION 0x00002000
#define CLAUSE_INTONATION_EXCLAMATION 0x00003000

#define CLAUSE_TYPE_CLAUSE 0x00040000
#define CLAUSE_TYPE_SENTENCE 0x00080000

#define CLAUSE_PERIOD (40 | CLAUSE_INTONATION_FULL_STOP | CLAUSE_TYPE_SENTENCE)
#define CLAUSE_COMMA (20 | CLAUSE_INTONATION_COMMA | CLAUSE_TYPE_CLAUSE)
#define CLAUSE_QUESTION (40 | CLAUSE_INTONATION_QUESTION | CLAUSE_TYPE_SENTENCE)
#define CLAUSE_EXCLAMATION                                                     \
    (45 | CLAUSE_INTONATION_EXCLAMATION | CLAUSE_TYPE_SENTENCE)
#define CLAUSE_COLON (30 | CLAUSE_INTONATION_FULL_STOP | CLAUSE_TYPE_CLAUSE)
#define CLAUSE_SEMICOLON (30 | CLAUSE_INTONATION_COMMA | CLAUSE_TYPE_CLAUSE)

// Data directory espeak-ng was initialized with, or NULL before the first
// initialize(). Guarded by the GIL, which every call here holds.
static char *initialized_data_dir = NULL;

#ifdef _WIN32
// Wide string to a malloc'd string in code_page, or NULL if a character has
// no exact equivalent there.
static char *wide_to_code_page(const wchar_t *wide, UINT code_page) {
    BOOL used_default = FALSE;
    int size = WideCharToMultiByte(code_page, WC_NO_BEST_FIT_CHARS, wide, -1,
                                   NULL, 0, NULL, &used_default);
    if ((size <= 0) || used_default) {
        return NULL;
    }

    char *result = malloc(size);
    if (result == NULL) {
        return NULL;
    }

    if ((WideCharToMultiByte(code_page, WC_NO_BEST_FIT_CHARS, wide, -1, result,
                             size, NULL, &used_default) <= 0) ||
        used_default) {
        free(result);
        return NULL;
    }

    return result;
}

// espeak-ng opens its data with the C runtime's narrow file functions (stat,
// fopen), which read a path in the code page of the LC_CTYPE locale.
// espeak_Initialize first looks for the data directory, then
// espeak_ng_Initialize switches LC_CTYPE to UTF-8 and opens the files. So a
// UTF-8 path with non-ASCII characters, such as a virtual environment under
// C:\Users\José, was read in the ANSI code page and not found, and espeak-ng
// fell back to the directory the wheel was built in and exited the process.
//
// Make espeak-ng's locale switch before it looks for the directory, so both
// steps read the path the same way. Keep this in step with
// espeak_ng_Initialize in libespeak-ng/speech.c. Its voice listing, which used
// FindFirstFileA (always the ANSI code page), is patched in CMakeLists.txt to
// read paths the same way too.
static void set_espeak_locale(void) {
    if (setlocale(LC_CTYPE, "C.UTF-8") == NULL) {
        if (setlocale(LC_CTYPE, "UTF-8") == NULL) {
            if (setlocale(LC_CTYPE, "en_US.UTF-8") == NULL) {
                setlocale(LC_CTYPE, "");
            }
        }
    }
}

// Returns a malloc'd copy of the path that the C runtime can open when the
// locale is not UTF-8 (no UTF-8 locale before Windows 10 version 1803): the
// path in the locale's code page, or else the 8.3 short path, which is ASCII
// on volumes that have short names. Returns NULL when the UTF-8 path is
// already right, or when neither works.
static char *to_crt_path(const char *utf8_path) {
    const unsigned char *c = (const unsigned char *)utf8_path;
    while ((*c != 0) && (*c < 0x80)) {
        c++;
    }
    if (*c == 0) {
        return NULL; // ASCII is the same in every code page
    }

    // Same choice as the UCRT makes for narrow file names
    if (___lc_codepage_func() == CP_UTF8) {
        return NULL;
    }
    UINT code_page = AreFileApisANSI() ? GetACP() : GetOEMCP();
    if (code_page == CP_UTF8) {
        return NULL;
    }

    int wide_size = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS,
                                        utf8_path, -1, NULL, 0);
    if (wide_size <= 0) {
        return NULL;
    }

    wchar_t *wide = malloc(wide_size * sizeof(wchar_t));
    if (wide == NULL) {
        return NULL;
    }

    char *result = NULL;
    if (MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, utf8_path, -1, wide,
                            wide_size) > 0) {
        result = wide_to_code_page(wide, code_page);

        if (result == NULL) {
            DWORD short_size = GetShortPathNameW(wide, NULL, 0);
            wchar_t *short_path =
                (short_size > 0) ? malloc(short_size * sizeof(wchar_t)) : NULL;
            if (short_path != NULL) {
                DWORD short_length =
                    GetShortPathNameW(wide, short_path, short_size);
                if ((short_length > 0) && (short_length < short_size)) {
                    result = wide_to_code_page(short_path, code_page);
                }
                free(short_path);
            }
        }
    }

    free(wide);
    return result;
}
#endif

static PyObject *py_initialize(PyObject *self, PyObject *args) {
    const char *data_dir;
    if (!PyArg_ParseTuple(args, "s", &data_dir)) {
        return NULL;
    }

    // espeak_Initialize must not run twice. A second call frees and reloads
    // the phoneme tables while the current voice still points into the old
    // ones, so the next get_phonemes() reads freed memory. Every
    // EspeakPhonemizer() calls this, so initialize once per data directory,
    // and tear the old state down before switching to another.
    if (initialized_data_dir != NULL) {
        if (strcmp(initialized_data_dir, data_dir) == 0) {
            Py_RETURN_NONE;
        }

        espeak_Terminate();
        free(initialized_data_dir);
        initialized_data_dir = NULL;
    }

    size_t data_dir_size = strlen(data_dir) + 1;
    char *data_dir_copy = malloc(data_dir_size);
    if (data_dir_copy == NULL) {
        return PyErr_NoMemory();
    }
    memcpy(data_dir_copy, data_dir, data_dir_size);

    const char *espeak_data_dir = data_dir;
#ifdef _WIN32
    set_espeak_locale();
    char *crt_data_dir = to_crt_path(data_dir);
    if (crt_data_dir != NULL) {
        espeak_data_dir = crt_data_dir;
    }
#endif

    // espeak-ng copies the path, so it can be freed right after
    int sample_rate =
        espeak_Initialize(AUDIO_OUTPUT_SYNCHRONOUS, 0, espeak_data_dir, 0);

#ifdef _WIN32
    free(crt_data_dir);
#endif

    if (sample_rate < 0) {
        free(data_dir_copy);
        PyErr_SetString(PyExc_RuntimeError, "Failed to initialize espeak-ng");
        return NULL;
    }

    initialized_data_dir = data_dir_copy;
    Py_RETURN_NONE;
}

static PyObject *py_set_voice(PyObject *self, PyObject *args) {
    const char *voice;
    if (!PyArg_ParseTuple(args, "s", &voice)) {
        return NULL;
    }

    if (espeak_SetVoiceByName(voice) != EE_OK) {
        PyErr_Format(PyExc_RuntimeError, "Failed to set voice: %s", voice);
        return NULL;
    }

    Py_RETURN_NONE;
}

static PyObject *py_get_phonemes(PyObject *self, PyObject *args) {
    const char *text;
    if (!PyArg_ParseTuple(args, "s", &text)) {
        return NULL;
    }

    PyObject *phonemes_and_terminators = PyList_New(0);
    if (phonemes_and_terminators == NULL) {
        return NULL;
    }

    while (text != NULL) {
        int terminator = 0;
        char *terminator_str = "";

        const char *phonemes = espeak_TextToPhonemesWithTerminator(
            (const void **)&text, espeakCHARS_AUTO, espeakPHONEMES_IPA,
            &terminator);

        // Categorize terminator
        terminator &= 0x000FFFFF;

        if (terminator == CLAUSE_PERIOD) {
            terminator_str = ".";
        } else if (terminator == CLAUSE_QUESTION) {
            terminator_str = "?";
        } else if (terminator == CLAUSE_EXCLAMATION) {
            terminator_str = "!";
        } else if (terminator == CLAUSE_COMMA) {
            terminator_str = ",";
        } else if (terminator == CLAUSE_COLON) {
            terminator_str = ":";
        } else if (terminator == CLAUSE_SEMICOLON) {
            terminator_str = ";";
        }

        // Py_BuildValue returns a new reference and PyList_Append adds its
        // own, so the tuple must be released here or every clause leaks.
        PyObject *clause = Py_BuildValue(
            "(ssO)", phonemes, terminator_str,
            (terminator & CLAUSE_TYPE_SENTENCE) == CLAUSE_TYPE_SENTENCE
                ? Py_True
                : Py_False);
        if (clause == NULL) {
            Py_DECREF(phonemes_and_terminators);
            return NULL;
        }

        int append_result = PyList_Append(phonemes_and_terminators, clause);
        Py_DECREF(clause);
        if (append_result < 0) {
            Py_DECREF(phonemes_and_terminators);
            return NULL;
        }
    }

    return phonemes_and_terminators;
}

static PyMethodDef methods[] = {
    {"initialize", py_initialize, METH_VARARGS, "Initialize espeak-ng"},
    {"set_voice", py_set_voice, METH_VARARGS, "Set voice by name"},
    {"get_phonemes", py_get_phonemes, METH_VARARGS, "Get phonemes from text"},
    {NULL, NULL, 0, NULL}};

static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, "espeakbridge", NULL,
                                    -1, methods};

PyMODINIT_FUNC PyInit_espeakbridge(void) { return PyModule_Create(&module); }
