! GENERATED FILE - DO NOT EDIT.
!
! Regenerate with scripts/generate_runtime_source.sh after editing
! runtime/ffc_runtime.c, which is the single source of truth for the ffc
! runtime. test_runtime_link_compiler fails when this copy drifts.
!
! ffc links its runtime into every executable it emits (issue #565), so the
! runtime source ships inside the compiler binary. That makes a
! compiler/runtime version mismatch impossible by construction: there is no
! separately installed artifact to go missing or go stale.
module ffc_runtime_source
    implicit none
    private

    public :: ffc_runtime_source_text

contains

    ! The verbatim contents of runtime/ffc_runtime.c, newline-terminated.
    subroutine ffc_runtime_source_text(text)
        character(len=:), allocatable, intent(out) :: text
        character(len=1), parameter :: NL = new_line('a')

        text = ''
        text = text// &
            '/* The runtime states the language level and the feature set it'//NL
        text = text// &
            ' * needs, before any include, instead of inheriting whatever the'//NL
        text = text// &
            ' * invoking driver happens to default to.'//NL
        text = text// &
            ' *'//NL
        text = text// &
            ' * Three drivers compile this file: the system C compiler that'//NL
        text = text// &
            ' * links every emitted executable, clang in'//NL
        text = text// &
            ' * runtime/CMakeLists.txt, and any packager''s. random() and'//NL
        text = text// &
            ' * srandom() are POSIX, not ISO C, so without this a strict'//NL
        text = text// &
            ' * driver reaches them only through an implicit declaration: a'//NL
        text = text// &
            ' * warning on a lenient toolchain, a hard error on a strict one'//NL
        text = text// &
            ' * or on a C23 default. Declaring the macro makes every driver'//NL
        text = text// &
            ' * agree. */'//NL
        text = text// &
            '#define _XOPEN_SOURCE 700'//NL
        text = text//NL
        text = text// &
            '/* ffc runtime support library.'//NL
        text = text// &
            ' *'//NL
        text = text// &
            ' * Single source of truth for the ffc runtime. Two consumers'//NL
        text = text// &
            ' * read this file:'//NL
        text = text// &
            ' *'//NL
        text = text// &
            ' *   - src/ffc_runtime_source.f90 embeds it verbatim in the'//NL
        text = text// &
            ' *     compiler, and ffc links it into every executable it'//NL
        text = text// &
            ' *     emits (issue #565). Regenerate that module with'//NL
        text = text// &
            ' *     scripts/generate_runtime_source.sh after every edit;'//NL
        text = text// &
            ' *     test_runtime_link_compiler checks the two agree.'//NL
        text = text// &
            ' *   - runtime/CMakeLists.txt packages it into the'//NL
        text = text// &
            ' *     backend-qualified LIRIC runtime archives (#374), used'//NL
        text = text// &
            ' *     by sessions that resolve runtime calls without a'//NL
        text = text// &
            ' *     system linker.'//NL
        text = text// &
            ' *'//NL
        text = text// &
            ' * Every entry point defined here must also be listed in'//NL
        text = text// &
            ' * ffc_runtime_link''s FFC_RUNTIME_SYMBOLS, and documented in'//NL
        text = text// &
            ' * docs/RUNTIME_ABI.md. Lines stay at or below 66 columns so'//NL
        text = text// &
            ' * the generated Fortran embedding fits in 88.'//NL
        text = text// &
            ' */'//NL
        text = text//NL
        text = text// &
            '/* Returns 42. The sole purpose is to give a consumer a'//NL
        text = text// &
            ' * cheap, unambiguous end-to-end check that the runtime it'//NL
        text = text// &
            ' * linked is really present and callable. */'//NL
        text = text// &
            'int _ffc_runtime_probe(void) {'//NL
        text = text// &
            '    return 42;'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            '/* ---- File units (issue #396) ----------------------------- */'//NL
        text = text//NL
        text = text// &
            '/* The runtime owns file-unit state: which units are connected,'//NL
        text = text// &
            ' * the FILE* behind each, and the status of the last operation.'//NL
        text = text// &
            ' * Before #396 the compiler emitted one stack slot per unit inside'//NL
        text = text// &
            ' * the function that opened it, so unit state was scoped to a'//NL
        text = text// &
            ' * lowered function and keyed by a compile-time constant. Here it'//NL
        text = text// &
            ' * is per process and keyed by the unit number the program'//NL
        text = text// &
            ' * computes at run time, which is what Fortran describes.'//NL
        text = text// &
            ' *'//NL
        text = text// &
            ' * Status codes are stable and are the values IOSTAT= reports:'//NL
        text = text// &
            ' *'//NL
        text = text// &
            ' *   0                  success'//NL
        text = text// &
            ' *   FFC_IOSTAT_BADUNIT unit number outside the supported range'//NL
        text = text// &
            ' *   FFC_IOSTAT_NOUNIT  operation on an unconnected unit'//NL
        text = text// &
            ' *   FFC_IOSTAT_INUSE   OPEN on an already connected unit'//NL
        text = text// &
            ' *   FFC_IOSTAT_OPEN    the file could not be opened'//NL
        text = text// &
            ' *   FFC_IOSTAT_NOSPACE no free unit left for NEWUNIT'//NL
        text = text// &
            ' */'//NL
        text = text//NL
        text = text// &
            '#include <stdio.h>'//NL
        text = text// &
            '#include <stdlib.h>'//NL
        text = text// &
            '#include <string.h>'//NL
        text = text// &
            '#include <ctype.h>'//NL
        text = text// &
            '#include <errno.h>'//NL
        text = text// &
            '#include <sys/stat.h>'//NL
        text = text//NL
        text = text// &
            '#define FFC_PATH_MAX 4096'//NL
        text = text// &
            '#define FFC_UNIT_MIN 0'//NL
        text = text// &
            '#define FFC_UNIT_MAX 2048'//NL
        text = text// &
            '#define FFC_NEWUNIT_FIRST 1000'//NL
        text = text//NL
        text = text// &
            '#define FFC_IOSTAT_BADUNIT 5001'//NL
        text = text// &
            '#define FFC_IOSTAT_NOUNIT 5002'//NL
        text = text// &
            '#define FFC_IOSTAT_INUSE 5003'//NL
        text = text// &
            '#define FFC_IOSTAT_OPEN 5004'//NL
        text = text// &
            '#define FFC_IOSTAT_NOSPACE 5005'//NL
        text = text// &
            '#define FFC_IOSTAT_BADSTATUS 5007'//NL
        text = text//NL
        text = text// &
            'struct ffc_unit {'//NL
        text = text// &
            '    FILE *fp;'//NL
        text = text// &
            '    int connected;'//NL
        text = text// &
            '    int sign_plus;'//NL
        text = text// &
            '    int stream;'//NL
        text = text// &
            '    char path[FFC_PATH_MAX];'//NL
        text = text// &
            '};'//NL
        text = text//NL
        text = text// &
            'static struct ffc_unit ffc_units[FFC_UNIT_MAX + 1];'//NL
        text = text// &
            'static int ffc_unit_last_status = 0;'//NL
        text = text//NL
        text = text// &
            'static int ffc_unit_valid(int unit) {'//NL
        text = text// &
            '    return unit >= FFC_UNIT_MIN && unit <= FFC_UNIT_MAX;'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            '/* Compare a Fortran STATUS= value case-insensitively and ignore'//NL
        text = text// &
            ' * fixed-length trailing blanks. */'//NL
        text = text// &
            'static int ffc_streq(const char *a, const char *b) {'//NL
        text = text// &
            '    int i = 0;'//NL
        text = text// &
            '    if (a == NULL || b == NULL) {'//NL
        text = text// &
            '        return 0;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    while (a[i] != ''\0'' && b[i] != ''\0'' &&'//NL
        text = text// &
            '           tolower((unsigned char)a[i]) =='//NL
        text = text// &
            '           tolower((unsigned char)b[i])) {'//NL
        text = text// &
            '        i++;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    if (b[i] == ''\0'') {'//NL
        text = text// &
            '        while (a[i] == '' '') {'//NL
        text = text// &
            '            i++;'//NL
        text = text// &
            '        }'//NL
        text = text// &
            '        return a[i] == ''\0'';'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    return a[i] == ''\0'' && b[i] == ''\0'';'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            '/* Units the process starts with: 5 is standard input, 6 standard'//NL
        text = text// &
            ' * output, and 0 standard error. */'//NL
        text = text// &
            'static int ffc_unit_standard(int unit) {'//NL
        text = text// &
            '    return unit == 0 || unit == 5 || unit == 6;'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            'static int ffc_unit_fail(int status) {'//NL
        text = text// &
            '    ffc_unit_last_status = status;'//NL
        text = text// &
            '    return status;'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            '/* Status of the most recent unit operation. */'//NL
        text = text// &
            'int _ffc_unit_status(void) {'//NL
        text = text// &
            '    return ffc_unit_last_status;'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            '/* Lowest free unit at or above FFC_NEWUNIT_FIRST, which is above'//NL
        text = text// &
            ' * anything a program is expected to name explicitly. Returns -1'//NL
        text = text// &
            ' * on exhaustion, so a caller can store it and let the operation'//NL
        text = text// &
            ' * that follows fail on a bad unit number. */'//NL
        text = text// &
            'int _ffc_unit_newunit(void) {'//NL
        text = text// &
            '    int unit;'//NL
        text = text// &
            '    for (unit = FFC_NEWUNIT_FIRST; unit <= FFC_UNIT_MAX; unit++) {'//NL
        text = text// &
            '        if (!ffc_units[unit].connected) {'//NL
        text = text// &
            '            ffc_unit_last_status = 0;'//NL
        text = text// &
            '            return unit;'//NL
        text = text// &
            '        }'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    ffc_unit_fail(FFC_IOSTAT_NOSPACE);'//NL
        text = text// &
            '    return -1;'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            '/* Opens the file for a Fortran STATUS= value. Units are readable'//NL
        text = text// &
            ' * and writable, so every mode is an update mode: a unit can be'//NL
        text = text// &
            ' * written, rewound, and read back. STATUS=''UNKNOWN'' and an absent'//NL
        text = text// &
            ' * STATUS keep an existing file''s contents and create the file'//NL
        text = text// &
            ' * otherwise, which is what gfortran does; that is why it probes'//NL
        text = text// &
            ' * "r+" before falling back to "w+" rather than truncating. */'//NL
        text = text// &
            'static FILE *ffc_unit_fopen(const char *path,'//NL
        text = text// &
            '                            const char *status) {'//NL
        text = text// &
            '    FILE *fp;'//NL
        text = text// &
            '    if (ffc_streq(status, "old")) {'//NL
        text = text// &
            '        return fopen(path, "r+");'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    if (ffc_streq(status, "new") ||'//NL
        text = text// &
            '        ffc_streq(status, "replace")) {'//NL
        text = text// &
            '        return fopen(path, "w+");'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    fp = fopen(path, "r+");'//NL
        text = text// &
            '    if (fp != NULL) {'//NL
        text = text// &
            '        return fp;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    /* STATUS=''UNKNOWN'' on an existing file must not be replaced'//NL
        text = text// &
            '     * just because the update probe failed: a file that exists'//NL
        text = text// &
            '     * but rejects "r+" (permissions, ACL) would be truncated by'//NL
        text = text// &
            '     * an unconditional "w+". Create only when the probe says the'//NL
        text = text// &
            '     * file is genuinely absent, which is the same invariant'//NL
        text = text// &
            '     * _ffc_unit_file_mode holds for fort.<N>. */'//NL
        text = text// &
            '    if (errno != ENOENT) {'//NL
        text = text// &
            '        return NULL;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    return fopen(path, "w+");'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            '/* Connects unit to path with the given Fortran STATUS= value. A'//NL
        text = text// &
            ' * null or empty path, or STATUS=''SCRATCH'', connects a temporary'//NL
        text = text// &
            ' * file that disappears when the unit is closed.'//NL
        text = text// &
            ' *'//NL
        text = text// &
            ' * Connecting a unit that is already connected is an error rather'//NL
        text = text// &
            ' * than a silent reconnection, so a leaked unit surfaces where it'//NL
        text = text// &
            ' * happens. */'//NL
        text = text// &
            'int _ffc_unit_open(int unit, const char *path,'//NL
        text = text// &
            '                   int path_len, const char *status) {'//NL
        text = text// &
            '    FILE *fp;'//NL
        text = text// &
            '    char name[FFC_PATH_MAX];'//NL
        text = text// &
            '    int n;'//NL
        text = text// &
            '    if (!ffc_unit_valid(unit)) {'//NL
        text = text// &
            '        return ffc_unit_fail(FFC_IOSTAT_BADUNIT);'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    if (ffc_units[unit].connected) {'//NL
        text = text// &
            '        return ffc_unit_fail(FFC_IOSTAT_INUSE);'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    /* FILE= carries the whole declared width of a Fortran'//NL
        text = text// &
            '     * character value, so trailing blanks are padding and never'//NL
        text = text// &
            '     * part of the file name. */'//NL
        text = text// &
            '    n = path == NULL ? 0 : path_len;'//NL
        text = text// &
            '    if (n < 0) {'//NL
        text = text// &
            '        n = 0;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    if (n > (int)sizeof(name) - 1) {'//NL
        text = text// &
            '        n = (int)sizeof(name) - 1;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    while (n > 0 &&'//NL
        text = text// &
            '           (path[n - 1] == '' '' || path[n - 1] == ''\0'')) {'//NL
        text = text// &
            '        n--;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    if (n > 0) {'//NL
        text = text// &
            '        memcpy(name, path, (size_t)n);'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    name[n] = ''\0'';'//NL
        text = text// &
            '    /* OPEN on a preconnected unit without FILE= reconfigures'//NL
        text = text// &
            '     * that connection rather than replacing it, so unit 6 keeps'//NL
        text = text// &
            '     * writing to standard output. */'//NL
        text = text// &
            '    if (n == 0 && ffc_unit_standard(unit)) {'//NL
        text = text// &
            '        ffc_unit_last_status = 0;'//NL
        text = text// &
            '        return 0;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    if (n == 0 || ffc_streq(status, "scratch")) {'//NL
        text = text// &
            '        fp = tmpfile();'//NL
        text = text// &
            '    } else {'//NL
        text = text// &
            '        fp = ffc_unit_fopen(name, status);'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    if (fp == NULL) {'//NL
        text = text// &
            '        return ffc_unit_fail(FFC_IOSTAT_OPEN);'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    ffc_units[unit].fp = fp;'//NL
        text = text// &
            '    ffc_units[unit].connected = 1;'//NL
        text = text// &
            '    ffc_units[unit].sign_plus = 0;'//NL
        text = text// &
            '    ffc_units[unit].stream = 0;'//NL
        text = text// &
            '    if (n > 0) {'//NL
        text = text// &
            '        memcpy(ffc_units[unit].path, name, (size_t)n + 1);'//NL
        text = text// &
            '    } else {'//NL
        text = text// &
            '        ffc_units[unit].path[0] = ''\0'';'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    ffc_unit_last_status = 0;'//NL
        text = text// &
            '    return 0;'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            '/* Whether the unit is currently connected. */'//NL
        text = text// &
            'int _ffc_unit_is_open(int unit) {'//NL
        text = text// &
            '    if (!ffc_unit_valid(unit)) {'//NL
        text = text// &
            '        return 0;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    return ffc_units[unit].connected ? 1 : 0;'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            '/* Connect an unconnected numeric unit to its default file'//NL
        text = text// &
            ' * fort.<N>. The mode is the caller''s I/O intent, because the'//NL
        text = text// &
            ' * default connection is made by the first statement that uses'//NL
        text = text// &
            ' * the unit, and that statement decides whether existing bytes'//NL
        text = text// &
            ' * survive: gfortran truncates fort.<N> when a WRITE creates it'//NL
        text = text// &
            ' * (a 40-byte fort.10 is 3 bytes afterwards) and keeps them'//NL
        text = text// &
            ' * when a READ creates it ("world" reads back "world"). Opening'//NL
        text = text// &
            ' * every default file "w+" destroyed what a READ came for and'//NL
        text = text// &
            ' * then reported an empty file. */'//NL
        text = text// &
            'static FILE *ffc_unit_file_mode(int unit, const char *mode) {'//NL
        text = text// &
            '    char name[32];'//NL
        text = text// &
            '    FILE *fp;'//NL
        text = text// &
            '    if (!ffc_unit_valid(unit)) {'//NL
        text = text// &
            '        ffc_unit_fail(FFC_IOSTAT_BADUNIT);'//NL
        text = text// &
            '        return NULL;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    if (ffc_units[unit].connected) {'//NL
        text = text// &
            '        ffc_unit_last_status = 0;'//NL
        text = text// &
            '        return ffc_units[unit].fp;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    /* Preconnected units. Fortran connects 5 to standard input'//NL
        text = text// &
            '     * and 6 to standard output; gfortran also connects 0 to'//NL
        text = text// &
            '     * standard error. They are never opened as fort.<N>, and'//NL
        text = text// &
            '     * never closed. */'//NL
        text = text// &
            '    if (unit == 5) {'//NL
        text = text// &
            '        ffc_unit_last_status = 0;'//NL
        text = text// &
            '        return stdin;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    if (unit == 6) {'//NL
        text = text// &
            '        ffc_unit_last_status = 0;'//NL
        text = text// &
            '        return stdout;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    if (unit == 0) {'//NL
        text = text// &
            '        ffc_unit_last_status = 0;'//NL
        text = text// &
            '        return stderr;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    snprintf(name, sizeof name, "fort.%d", unit);'//NL
        text = text// &
            '    fp = fopen(name, mode);'//NL
        text = text// &
            '    if (fp == NULL && mode[0] == ''r'' && errno == ENOENT) {'//NL
        text = text// &
            '        /* Only a genuine ENOENT may create the file. An'//NL
        text = text// &
            '         * unconditional "w+" fallback succeeds on a file that'//NL
        text = text// &
            '         * exists but is not readable and truncates it, the'//NL
        text = text// &
            '         * destruction this function exists to prevent. And'//NL
        text = text// &
            '         * gfortran itself refuses a read-only fort.<N> with'//NL
        text = text// &
            '         * "Cannot open file ''fort.10'': Permission denied" and'//NL
        text = text// &
            '         * exit 2, so EACCES stays an error here rather than'//NL
        text = text// &
            '         * being routed around via plain "r". Creating the file'//NL
        text = text// &
            '         * empty when it truly is absent lets the read reach'//NL
        text = text// &
            '         * end of file, which is what gfortran reports. */'//NL
        text = text// &
            '        fp = fopen(name, "w+");'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    if (fp == NULL) {'//NL
        text = text// &
            '        ffc_unit_fail(FFC_IOSTAT_OPEN);'//NL
        text = text// &
            '        return NULL;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    ffc_units[unit].fp = fp;'//NL
        text = text// &
            '    ffc_units[unit].connected = 1;'//NL
        text = text// &
            '    memcpy(ffc_units[unit].path, name, strlen(name) + 1);'//NL
        text = text// &
            '    ffc_unit_last_status = 0;'//NL
        text = text// &
            '    return fp;'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            '/* Write-intent connection: truncates fort.<N>, as gfortran'//NL
        text = text// &
            ' * does when a WRITE makes the default connection. */'//NL
        text = text// &
            'FILE *_ffc_unit_file(int unit) {'//NL
        text = text// &
            '    return ffc_unit_file_mode(unit, "w+");'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            '/* Read-intent connection: never truncates, and creates an'//NL
        text = text// &
            ' * absent default file empty so the read sees end of file. */'//NL
        text = text// &
            'FILE *_ffc_unit_file_read(int unit) {'//NL
        text = text// &
            '    return ffc_unit_file_mode(unit, "r+");'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            '/* Repositions the unit to its first record. Connects through the'//NL
        text = text// &
            ' * read-intent path: REWIND carries no write of its own, so making'//NL
        text = text// &
            ' * the default connection here must never truncate. Routing it'//NL
        text = text// &
            ' * through the write-intent _ffc_unit_file destroyed fort.<N> for'//NL
        text = text// &
            ' * a program that only ever read it (verified: rewind(10) then'//NL
        text = text// &
            ' * read(unit=10,fmt=''(a)'') left a 0-byte file where the source'//NL
        text = text// &
            ' * held "PRESERVE"). */'//NL
        text = text// &
            'int _ffc_unit_rewind(int unit) {'//NL
        text = text// &
            '    FILE *fp = _ffc_unit_file_read(unit);'//NL
        text = text// &
            '    if (fp == NULL) {'//NL
        text = text// &
            '        return ffc_unit_last_status;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    rewind(fp);'//NL
        text = text// &
            '    ffc_unit_last_status = 0;'//NL
        text = text// &
            '    return 0;'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            '/* Disconnects the unit. CLOSE on a unit that is not connected is'//NL
        text = text// &
            ' * not an error in Fortran, so it reports success and leaves the'//NL
        text = text// &
            ' * unit free; only a bad unit number fails. STATUS=''DELETE'''//NL
        text = text// &
            ' * removes a named file after flushing and closing it. */'//NL
        text = text// &
            'int _ffc_unit_close_status(int unit, const char *status) {'//NL
        text = text// &
            '    int remove_status;'//NL
        text = text// &
            '    if (status != NULL && status[0] != ''\0'' &&'//NL
        text = text// &
            '        (!ffc_streq(status, "keep") &&'//NL
        text = text// &
            '         !ffc_streq(status, "delete"))) {'//NL
        text = text// &
            '        return ffc_unit_fail(FFC_IOSTAT_BADSTATUS);'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    if (!ffc_unit_valid(unit)) {'//NL
        text = text// &
            '        return ffc_unit_fail(FFC_IOSTAT_BADUNIT);'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    if (ffc_units[unit].connected) {'//NL
        text = text// &
            '        fclose(ffc_units[unit].fp);'//NL
        text = text// &
            '        ffc_units[unit].fp = NULL;'//NL
        text = text// &
            '        ffc_units[unit].connected = 0;'//NL
        text = text// &
            '        ffc_units[unit].sign_plus = 0;'//NL
        text = text// &
            '        remove_status = 0;'//NL
        text = text// &
            '        if (ffc_streq(status, "delete") &&'//NL
        text = text// &
            '            ffc_units[unit].path[0] != ''\0'') {'//NL
        text = text// &
            '            remove_status = remove(ffc_units[unit].path);'//NL
        text = text// &
            '        }'//NL
        text = text// &
            '        ffc_units[unit].path[0] = ''\0'';'//NL
        text = text// &
            '        if (remove_status != 0) {'//NL
        text = text// &
            '            return ffc_unit_fail(FFC_IOSTAT_OPEN);'//NL
        text = text// &
            '        }'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    ffc_unit_last_status = 0;'//NL
        text = text// &
            '    return 0;'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            'int _ffc_unit_close(int unit) {'//NL
        text = text// &
            '    return _ffc_unit_close_status(unit, "keep");'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            '/* Returns the byte size of a named file, or -1 when the file'//NL
        text = text// &
            ' * cannot be inspected. The compiler maps this to'//NL
        text = text// &
            ' * INQUIRE(SIZE=). */'//NL
        text = text// &
            'long long _ffc_inquire_file_size(const char *path) {'//NL
        text = text// &
            '    struct stat info;'//NL
        text = text// &
            '    if (path == NULL || stat(path, &info) != 0 ||'//NL
        text = text// &
            '        info.st_size < 0) {'//NL
        text = text// &
            '        return -1;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    return (long long) info.st_size;'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            '/* Returns the current size of a connected unit without changing'//NL
        text = text// &
            ' * its position, or -1 when the unit has no seekable stream. */'//NL
        text = text// &
            'long long _ffc_inquire_unit_size(int unit) {'//NL
        text = text// &
            '    FILE *fp;'//NL
        text = text// &
            '    long current;'//NL
        text = text// &
            '    long end;'//NL
        text = text//NL
        text = text// &
            '    if (!ffc_unit_valid(unit) || !ffc_units[unit].connected) {'//NL
        text = text// &
            '        return -1;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    fp = ffc_units[unit].fp;'//NL
        text = text// &
            '    if (fp == NULL || fflush(fp) != 0) {'//NL
        text = text// &
            '        return -1;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    current = ftell(fp);'//NL
        text = text// &
            '    if (current < 0 || fseek(fp, 0L, SEEK_END) != 0) {'//NL
        text = text// &
            '        return -1;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    end = ftell(fp);'//NL
        text = text// &
            '    if (fseek(fp, current, SEEK_SET) != 0 || end < 0) {'//NL
        text = text// &
            '        return -1;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    ffc_unit_last_status = 0;'//NL
        text = text// &
            '    return (long long) end;'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            '/* ---- RANDOM_SEED (issue #588) ---------------------------- */'//NL
        text = text//NL
        text = text// &
            '/* RANDOM_NUMBER draws from glibc''s random(), whose state is'//NL
        text = text// &
            ' * seeded by srandom(). That state is one integer, so the'//NL
        text = text// &
            ' * seed array RANDOM_SEED works with has size 1 and only its'//NL
        text = text// &
            ' * first element is read or written. The last seed put is'//NL
        text = text// &
            ' * kept here because srandom() offers no way to read it back,'//NL
        text = text// &
            ' * and RANDOM_SEED(GET=) must report it. */'//NL
        text = text//NL
        text = text// &
            'static int ffc_random_seed_state = 1;'//NL
        text = text//NL
        text = text// &
            '/* RANDOM_SEED(SIZE=n): the seed array size, always 1. */'//NL
        text = text// &
            'int _ffc_random_seed_size(void) {'//NL
        text = text// &
            '    return 1;'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            '/* RANDOM_SEED(PUT=seed): restart the generator from seed[0],'//NL
        text = text// &
            ' * so an identical PUT replays an identical sequence. */'//NL
        text = text// &
            'void _ffc_random_seed_put(const int *seed) {'//NL
        text = text// &
            '    if (seed == NULL) {'//NL
        text = text// &
            '        return;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    ffc_random_seed_state = seed[0];'//NL
        text = text// &
            '    srandom((unsigned int) seed[0]);'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            '/* RANDOM_SEED(GET=seed): report the current seed. */'//NL
        text = text// &
            'void _ffc_random_seed_get(int *seed) {'//NL
        text = text// &
            '    if (seed == NULL) {'//NL
        text = text// &
            '        return;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    seed[0] = ffc_random_seed_state;'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            '/* ---- RANDOM_NUMBER ----------------------------------------- */'//NL
        text = text//NL
        text = text// &
            '/* random() yields 31 bits. A float keeps the top 24 and a'//NL
        text = text// &
            ' * double combines 53 bits of two draws, so a draw is exactly'//NL
        text = text// &
            ' * representable and lies in [0, 1), never rounding up to 1. */'//NL
        text = text// &
            'float _ffc_random_f32(void) {'//NL
        text = text// &
            '    return (float) (random() >> 7) * 0x1p-24f;'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            'double _ffc_random_f64(void) {'//NL
        text = text// &
            '    long long hi = random() >> 4;'//NL
        text = text// &
            '    long long lo = random() >> 5;'//NL
        text = text// &
            '    return (double) ((hi << 26) | lo) * 0x1p-53;'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            '/* RANDOM_NUMBER(harvest) for n contiguous elements. */'//NL
        text = text// &
            'void _ffc_random_fill_f32(float *harvest, long long n) {'//NL
        text = text// &
            '    for (long long i = 0; i < n; i++) {'//NL
        text = text// &
            '        harvest[i] = _ffc_random_f32();'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            'void _ffc_random_fill_f64(double *harvest, long long n) {'//NL
        text = text// &
            '    for (long long i = 0; i < n; i++) {'//NL
        text = text// &
            '        harvest[i] = _ffc_random_f64();'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            '/* RANDOM_SEED() with no arguments: reset to the processor''s'//NL
        text = text// &
            ' * default seed, which is glibc''s own initial random() state'//NL
        text = text// &
            ' * (srandom(1)). Repeatable across runs, as F2018 permits. */'//NL
        text = text// &
            'void _ffc_random_seed_default(void) {'//NL
        text = text// &
            '    ffc_random_seed_state = 1;'//NL
        text = text// &
            '    srandom(1u);'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            '/* ---- Scalar formatted output (issue #423) ----------------- */'//NL
        text = text//NL
        text = text// &
            '/* One entry point per scalar type, so the type tag is resolved at'//NL
        text = text// &
            ' * compile time and the call is not variadic: a non-variadic ABI'//NL
        text = text// &
            ' * is the same on every target, while a variadic one is not.'//NL
        text = text// &
            ' *'//NL
        text = text// &
            ' * The compiler supplies the unit, the C conversion descriptor it'//NL
        text = text// &
            ' * derived from the Fortran edit descriptor, and the value. The'//NL
        text = text// &
            ' * runtime owns the stream lookup, the conversion, and the status.'//NL
        text = text// &
            ' * Output bytes are unchanged from the printf calls these replace.'//NL
        text = text// &
            ' *'//NL
        text = text// &
            ' * Each returns 0 on success, or the unit status when the unit is'//NL
        text = text// &
            ' * unusable, or FFC_IOSTAT_WRITE when the conversion fails. */'//NL
        text = text//NL
        text = text// &
            '#define FFC_IOSTAT_WRITE 5006'//NL
        text = text//NL
        text = text// &
            'static int ffc_write_failed(int written) {'//NL
        text = text// &
            '    if (written < 0) {'//NL
        text = text// &
            '        ffc_unit_last_status = FFC_IOSTAT_WRITE;'//NL
        text = text// &
            '        return FFC_IOSTAT_WRITE;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    ffc_unit_last_status = 0;'//NL
        text = text// &
            '    return 0;'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            'int _ffc_write_i32(int unit, const char *fmt, int value) {'//NL
        text = text// &
            '    FILE *fp = _ffc_unit_file(unit);'//NL
        text = text// &
            '    if (fp == NULL) {'//NL
        text = text// &
            '        return ffc_unit_last_status;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    return ffc_write_failed(fprintf(fp, fmt, value));'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            'int _ffc_write_i64(int unit, const char *fmt, long long value) {'//NL
        text = text// &
            '    FILE *fp = _ffc_unit_file(unit);'//NL
        text = text// &
            '    if (fp == NULL) {'//NL
        text = text// &
            '        return ffc_unit_last_status;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    return ffc_write_failed(fprintf(fp, fmt, value));'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            'static int ffc_write_repeated(FILE *fp, int ch, int count) {'//NL
        text = text// &
            '    while (count-- > 0) {'//NL
        text = text// &
            '        if (fputc(ch, fp) == EOF) {'//NL
        text = text// &
            '            return -1;'//NL
        text = text// &
            '        }'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    return 0;'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            '/* BOZ descriptors render the integer''s storage bit pattern.'//NL
        text = text// &
            ' * Narrow negatives must be masked before unsigned conversion;'//NL
        text = text// &
            ' * overflow stars depend on the resulting digit count. */'//NL
        text = text// &
            'int _ffc_write_boz(int unit, int radix, int width,'//NL
        text = text// &
            '                   int minimum, int bits, long long value) {'//NL
        text = text// &
            '    static const char digits[] = "0123456789ABCDEF";'//NL
        text = text// &
            '    char reversed[64];'//NL
        text = text// &
            '    unsigned long long pattern = (unsigned long long) value;'//NL
        text = text// &
            '    FILE *fp = _ffc_unit_file(unit);'//NL
        text = text// &
            '    int count = 0;'//NL
        text = text// &
            '    int field;'//NL
        text = text//NL
        text = text// &
            '    if (fp == NULL) {'//NL
        text = text// &
            '        return ffc_unit_last_status;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    if ((radix != 2 && radix != 8 && radix != 16) ||'//NL
        text = text// &
            '        (bits != 8 && bits != 16 && bits != 32 && bits != 64) ||'//NL
        text = text// &
            '        width < 0 || minimum < 0 ||'//NL
        text = text// &
            '        (width > 0 && minimum > width)) {'//NL
        text = text// &
            '        return ffc_write_failed(-1);'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    if (bits < 64) {'//NL
        text = text// &
            '        pattern &= (1ULL << bits) - 1ULL;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    if (pattern != 0 || minimum != 0) {'//NL
        text = text// &
            '        do {'//NL
        text = text// &
            '            reversed[count++] = digits[pattern % radix];'//NL
        text = text// &
            '            pattern /= radix;'//NL
        text = text// &
            '        } while (pattern != 0);'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    field = count > minimum ? count : minimum;'//NL
        text = text// &
            '    if (width > 0 && field > width) {'//NL
        text = text// &
            '        int status = ffc_write_repeated(fp, ''*'', width);'//NL
        text = text// &
            '        return ffc_write_failed(status);'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    if (width == 0) {'//NL
        text = text// &
            '        width = field > 0 ? field : 1;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    if (ffc_write_repeated(fp, '' '', width - field) < 0 ||'//NL
        text = text// &
            '        ffc_write_repeated(fp, ''0'', field - count) < 0) {'//NL
        text = text// &
            '        return ffc_write_failed(-1);'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    while (count > 0) {'//NL
        text = text// &
            '        if (fputc(reversed[--count], fp) == EOF) {'//NL
        text = text// &
            '            return ffc_write_failed(-1);'//NL
        text = text// &
            '        }'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    return ffc_write_failed(0);'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            'int _ffc_write_f64(int unit, const char *fmt, double value) {'//NL
        text = text// &
            '    FILE *fp = _ffc_unit_file(unit);'//NL
        text = text// &
            '    if (fp == NULL) {'//NL
        text = text// &
            '        return ffc_unit_last_status;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    return ffc_write_failed(fprintf(fp, fmt, value));'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            'int _ffc_write_str(int unit, const char *fmt, const char *value) {'//NL
        text = text// &
            '    FILE *fp = _ffc_unit_file(unit);'//NL
        text = text// &
            '    if (fp == NULL) {'//NL
        text = text// &
            '        return ffc_unit_last_status;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    return ffc_write_failed(fprintf(fp, fmt, value));'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            '/* Literal record text: the separating blank and the record'//NL
        text = text// &
            ' * terminator carry no value to convert. */'//NL
        text = text// &
            'int _ffc_write_text(int unit, const char *text) {'//NL
        text = text// &
            '    FILE *fp = _ffc_unit_file(unit);'//NL
        text = text// &
            '    if (fp == NULL) {'//NL
        text = text// &
            '        return ffc_unit_last_status;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    return ffc_write_failed(fputs(text, fp));'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            '/* ---- IOSTAT and IOMSG (issue #427) ------------------------ */'//NL
        text = text//NL
        text = text// &
            '/* Fortran reports I/O status through IOSTAT= and IOMSG=. The'//NL
        text = text// &
            ' * classes are fixed by the standard and by what programs test'//NL
        text = text// &
            ' * for:'//NL
        text = text// &
            ' *'//NL
        text = text// &
            ' *   0    success'//NL
        text = text// &
            ' *   -1   end of file      (gfortran''s IOSTAT_END)'//NL
        text = text// &
            ' *   -2   end of record    (gfortran''s IOSTAT_EOR)'//NL
        text = text// &
            ' *   > 0  an error'//NL
        text = text// &
            ' *'//NL
        text = text// &
            ' * The runtime already records an internal status per unit'//NL
        text = text// &
            ' * operation. These map that to the Fortran class and to the'//NL
        text = text// &
            ' * message text, in one place, so every statement reports the'//NL
        text = text// &
            ' * same value for the same condition. */'//NL
        text = text//NL
        text = text// &
            '#define FFC_IOSTAT_END (-1)'//NL
        text = text// &
            '#define FFC_IOSTAT_EOR (-2)'//NL
        text = text// &
            '#define FFC_IOSTAT_READ_VALUE 5010'//NL
        text = text//NL
        text = text// &
            '/* Text of the last conversion error of a READ, which names the'//NL
        text = text// &
            ' * item. */'//NL
        text = text// &
            'static char ffc_read_msg[96];'//NL
        text = text//NL
        text = text// &
            '/* Fortran status of the most recent I/O operation. Internal'//NL
        text = text// &
            ' * codes are already positive error numbers, and the end-of-file'//NL
        text = text// &
            ' * and end-of-record classes are stored as themselves, so this'//NL
        text = text// &
            ' * is the recorded status unchanged. It exists so lowering has'//NL
        text = text// &
            ' * one name to call rather than knowing the mapping. */'//NL
        text = text// &
            'int _ffc_iostat(void) {'//NL
        text = text// &
            '    return ffc_unit_last_status;'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            '/* Records an end-of-file condition, so a READ that hits it'//NL
        text = text// &
            ' * reports the same -1 every other statement reports. */'//NL
        text = text// &
            'void _ffc_iostat_set_end(void) {'//NL
        text = text// &
            '    ffc_unit_last_status = FFC_IOSTAT_END;'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            'void _ffc_iostat_clear(void) {'//NL
        text = text// &
            '    ffc_unit_last_status = 0;'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            'static const char *ffc_iostat_text(int status) {'//NL
        text = text// &
            '    switch (status) {'//NL
        text = text// &
            '    case 0:'//NL
        text = text// &
            '        return "";'//NL
        text = text// &
            '    case FFC_IOSTAT_END:'//NL
        text = text// &
            '        return "End of file";'//NL
        text = text// &
            '    case FFC_IOSTAT_EOR:'//NL
        text = text// &
            '        return "End of record";'//NL
        text = text// &
            '    case FFC_IOSTAT_BADUNIT:'//NL
        text = text// &
            '        return "Unit number is out of range";'//NL
        text = text// &
            '    case FFC_IOSTAT_NOUNIT:'//NL
        text = text// &
            '        return "Unit is not connected";'//NL
        text = text// &
            '    case FFC_IOSTAT_INUSE:'//NL
        text = text// &
            '        return "Unit is already connected";'//NL
        text = text// &
            '    case FFC_IOSTAT_OPEN:'//NL
        text = text// &
            '        return "Cannot open file";'//NL
        text = text// &
            '    case FFC_IOSTAT_NOSPACE:'//NL
        text = text// &
            '        return "No free unit for NEWUNIT";'//NL
        text = text// &
            '    case FFC_IOSTAT_BADSTATUS:'//NL
        text = text// &
            '        return "Bad STATUS parameter in CLOSE statement";'//NL
        text = text// &
            '    case FFC_IOSTAT_WRITE:'//NL
        text = text// &
            '        return "Write failed";'//NL
        text = text// &
            '    case FFC_IOSTAT_READ_VALUE:'//NL
        text = text// &
            '        return ffc_read_msg;'//NL
        text = text// &
            '    case 5016:'//NL
        text = text// &
            '        return "I/O past end of record on unformatted file";'//NL
        text = text// &
            '    default:'//NL
        text = text// &
            '        return "I/O error";'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            '/* Fatal unhandled end-of-file on stdin: report and exit 2, as'//NL
        text = text// &
            ' * gfortran does. read(*, *) lowers to scanf, which reports'//NL
        text = text// &
            ' * exhaustion by returning EOF, and the lowering never keeps the'//NL
        text = text// &
            ' * value today, so an exhausted stdin prints an undefined number'//NL
        text = text// &
            ' * and exits 0. The caller only emits this when the READ has no'//NL
        text = text// &
            ' * end=, err= or iostat=, so a handler is never hijacked. */'//NL
        text = text// &
            'void _ffc_stdin_require_data(void) {'//NL
        text = text// &
            '    if (!feof(stdin)) {'//NL
        text = text// &
            '        return;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    fputs("Fortran runtime error: ", stderr);'//NL
        text = text// &
            '    fputs(ffc_iostat_text(FFC_IOSTAT_END), stderr);'//NL
        text = text// &
            '    fputc(''\n'', stderr);'//NL
        text = text// &
            '    exit(2);'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            '/* IOMSG= for the most recent operation, written with Fortran'//NL
        text = text// &
            ' * character assignment semantics: the text is truncated to len'//NL
        text = text// &
            ' * and the remainder is blank filled, never NUL terminated.'//NL
        text = text// &
            ' *'//NL
        text = text// &
            ' * The standard defines IOMSG only when an error or end-of-file'//NL
        text = text// &
            ' * condition occurs. After a successful operation this leaves the'//NL
        text = text// &
            ' * variable all blanks rather than untouched, so the destination'//NL
        text = text// &
            ' * is always defined and a program never reads whatever the'//NL
        text = text// &
            ' * buffer happened to hold.'//NL
        text = text// &
            ' *'//NL
        text = text// &
            ' * Writes exactly len characters and a terminating NUL, so dest'//NL
        text = text// &
            ' * must have room for len + 1: the compiler''s character values'//NL
        text = text// &
            ' * are NUL-terminated buffers of the declared length. */'//NL
        text = text// &
            'void _ffc_iomsg(char *dest, int len) {'//NL
        text = text// &
            '    const char *text;'//NL
        text = text// &
            '    int i;'//NL
        text = text// &
            '    if (dest == NULL || len <= 0) {'//NL
        text = text// &
            '        return;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    text = ffc_iostat_text(ffc_unit_last_status);'//NL
        text = text// &
            '    for (i = 0; i < len && text[i] != ''\0''; i++) {'//NL
        text = text// &
            '        dest[i] = text[i];'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    for (; i < len; i++) {'//NL
        text = text// &
            '        dest[i] = '' '';'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    dest[len] = ''\0'';'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            '/* ---- Descriptor storage allocation (issue #428) ----------- */'//NL
        text = text//NL
        text = text// &
            '/* Allocatable arrays and deferred-length characters used to'//NL
        text = text// &
            ' * reach malloc() and free() directly from emitted code, which'//NL
        text = text// &
            ' * meant every size computation, every overflow check, and every'//NL
        text = text// &
            ' * ownership decision was open-coded at each site. These helpers'//NL
        text = text// &
            ' * own that instead: the compiler still decides shape and type,'//NL
        text = text// &
            ' * the runtime decides whether a size is representable, whether'//NL
        text = text// &
            ' * a pointer may be released, and what the status is.'//NL
        text = text// &
            ' *'//NL
        text = text// &
            ' * Sizes arrive as a separate element count and element size, not'//NL
        text = text// &
            ' * as a product, so the multiplication that can overflow happens'//NL
        text = text// &
            ' * here, once, where it is checked. A count of zero is a valid'//NL
        text = text// &
            ' * request: Fortran allows a zero-sized array, and the result is'//NL
        text = text// &
            ' * a non-null pointer that can be released exactly like any'//NL
        text = text// &
            ' * other.'//NL
        text = text// &
            ' *'//NL
        text = text// &
            ' * Status codes are stable, and follow the IOSTAT ranges:'//NL
        text = text// &
            ' *'//NL
        text = text// &
            ' *   0                        success'//NL
        text = text// &
            ' *   FFC_ALLOC_NEGATIVE       negative count or element size'//NL
        text = text// &
            ' *   FFC_ALLOC_OVERFLOW       count * element size is not'//NL
        text = text// &
            ' *                            representable'//NL
        text = text// &
            ' *   FFC_ALLOC_NOMEM          the allocator refused'//NL
        text = text// &
            ' *   FFC_ALLOC_DOUBLE_FREE    release of a pointer that is not'//NL
        text = text// &
            ' *                            live'//NL
        text = text// &
            ' *   FFC_ALLOC_BORROWED       release of storage the descriptor'//NL
        text = text// &
            ' *                            does not own'//NL
        text = text// &
            ' */'//NL
        text = text//NL
        text = text// &
            '#include <stdint.h>'//NL
        text = text// &
            '#include <string.h>'//NL
        text = text//NL
        text = text// &
            '#define FFC_ALLOC_NEGATIVE 6001'//NL
        text = text// &
            '#define FFC_ALLOC_OVERFLOW 6002'//NL
        text = text// &
            '#define FFC_ALLOC_NOMEM 6003'//NL
        text = text// &
            '#define FFC_ALLOC_DOUBLE_FREE 6004'//NL
        text = text// &
            '#define FFC_ALLOC_BORROWED 6005'//NL
        text = text//NL
        text = text// &
            'static int ffc_alloc_last_status = 0;'//NL
        text = text//NL
        text = text// &
            '/* Live allocations handed out by _ffc_alloc, so releasing a'//NL
        text = text// &
            ' * pointer twice is reported instead of corrupting the heap.'//NL
        text = text// &
            ' * Open addressing, power-of-two capacity, grown before it is'//NL
        text = text// &
            ' * half full. Tombstones are not needed: a removed entry is'//NL
        text = text// &
            ' * refilled by rehashing its cluster. */'//NL
        text = text// &
            'static void **ffc_live;'//NL
        text = text// &
            'static size_t ffc_live_cap;'//NL
        text = text// &
            'static size_t ffc_live_count;'//NL
        text = text//NL
        text = text// &
            'static size_t ffc_live_slot(void **table, size_t cap, void *p) {'//NL
        text = text// &
            '    size_t mask = cap - 1;'//NL
        text = text// &
            '    size_t i = (size_t)((uintptr_t)p >> 4) & mask;'//NL
        text = text// &
            '    while (table[i] != NULL && table[i] != p) {'//NL
        text = text// &
            '        i = (i + 1) & mask;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    return i;'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            'static int ffc_live_grow(void) {'//NL
        text = text// &
            '    size_t new_cap = ffc_live_cap ? ffc_live_cap * 2 : 64;'//NL
        text = text// &
            '    void **fresh = calloc(new_cap, sizeof(*fresh));'//NL
        text = text// &
            '    size_t i;'//NL
        text = text// &
            '    if (fresh == NULL) {'//NL
        text = text// &
            '        return -1;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    for (i = 0; i < ffc_live_cap; i++) {'//NL
        text = text// &
            '        if (ffc_live[i] != NULL) {'//NL
        text = text// &
            '            fresh[ffc_live_slot(fresh, new_cap, ffc_live[i])]'//NL
        text = text// &
            '                = ffc_live[i];'//NL
        text = text// &
            '        }'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    free(ffc_live);'//NL
        text = text// &
            '    ffc_live = fresh;'//NL
        text = text// &
            '    ffc_live_cap = new_cap;'//NL
        text = text// &
            '    return 0;'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            'static int ffc_live_add(void *p) {'//NL
        text = text// &
            '    if (ffc_live_count * 2 + 1 >= ffc_live_cap) {'//NL
        text = text// &
            '        if (ffc_live_grow() != 0) {'//NL
        text = text// &
            '            return -1;'//NL
        text = text// &
            '        }'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    ffc_live[ffc_live_slot(ffc_live, ffc_live_cap, p)] = p;'//NL
        text = text// &
            '    ffc_live_count++;'//NL
        text = text// &
            '    return 0;'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            '/* Removes p and rehashes the rest of its cluster, so lookups'//NL
        text = text// &
            ' * that probed past p still find their entries. */'//NL
        text = text// &
            'static int ffc_live_remove(void *p) {'//NL
        text = text// &
            '    size_t i, j, mask;'//NL
        text = text// &
            '    if (ffc_live_cap == 0) {'//NL
        text = text// &
            '        return 0;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    mask = ffc_live_cap - 1;'//NL
        text = text// &
            '    i = ffc_live_slot(ffc_live, ffc_live_cap, p);'//NL
        text = text// &
            '    if (ffc_live[i] != p) {'//NL
        text = text// &
            '        return 0;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    ffc_live[i] = NULL;'//NL
        text = text// &
            '    ffc_live_count--;'//NL
        text = text// &
            '    j = (i + 1) & mask;'//NL
        text = text// &
            '    while (ffc_live[j] != NULL) {'//NL
        text = text// &
            '        void *moved = ffc_live[j];'//NL
        text = text// &
            '        ffc_live[j] = NULL;'//NL
        text = text// &
            '        ffc_live_count--;'//NL
        text = text// &
            '        ffc_live_add(moved);'//NL
        text = text// &
            '        j = (j + 1) & mask;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    return 1;'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            '/* Status of the most recent allocation operation. */'//NL
        text = text// &
            'int _ffc_alloc_status(void) {'//NL
        text = text// &
            '    return ffc_alloc_last_status;'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            '/* count elements of elem_size bytes each. Returns NULL and sets'//NL
        text = text// &
            ' * the status on any rejected request. */'//NL
        text = text// &
            'void *_ffc_alloc(long long count, long long elem_size) {'//NL
        text = text// &
            '    size_t bytes;'//NL
        text = text// &
            '    void *p;'//NL
        text = text// &
            '    if (count < 0 || elem_size < 0) {'//NL
        text = text// &
            '        ffc_alloc_last_status = FFC_ALLOC_NEGATIVE;'//NL
        text = text// &
            '        return NULL;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    if (elem_size != 0 &&'//NL
        text = text// &
            '        count > (long long)(SIZE_MAX / 2)'//NL
        text = text// &
            '                    / elem_size) {'//NL
        text = text// &
            '        ffc_alloc_last_status = FFC_ALLOC_OVERFLOW;'//NL
        text = text// &
            '        return NULL;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    bytes = (size_t)(count * elem_size);'//NL
        text = text// &
            '    /* A zero-sized array still needs a releasable pointer. */'//NL
        text = text// &
            '    p = malloc(bytes != 0 ? bytes : 1);'//NL
        text = text// &
            '    if (p == NULL) {'//NL
        text = text// &
            '        ffc_alloc_last_status = FFC_ALLOC_NOMEM;'//NL
        text = text// &
            '        return NULL;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    if (ffc_live_add(p) != 0) {'//NL
        text = text// &
            '        free(p);'//NL
        text = text// &
            '        ffc_alloc_last_status = FFC_ALLOC_NOMEM;'//NL
        text = text// &
            '        return NULL;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    ffc_alloc_last_status = 0;'//NL
        text = text// &
            '    return p;'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            '/* Like _ffc_alloc, with the storage zeroed. An allocatable'//NL
        text = text// &
            ' * array of a derived element type needs this: every element''s'//NL
        text = text// &
            ' * inline component descriptors must start null. */'//NL
        text = text// &
            'void *_ffc_calloc(long long count, long long elem_size) {'//NL
        text = text// &
            '    void *p = _ffc_alloc(count, elem_size);'//NL
        text = text// &
            '    if (p == NULL) {'//NL
        text = text// &
            '        return NULL;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    if (count > 0 && elem_size > 0) {'//NL
        text = text// &
            '        memset(p, 0, (size_t)(count * elem_size));'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    return p;'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            '/* Resizes an allocation, keeping min(old, new) bytes. old may'//NL
        text = text// &
            ' * be NULL, which makes this a plain allocation. On failure the'//NL
        text = text// &
            ' * old pointer is still live and unchanged. */'//NL
        text = text// &
            'void *_ffc_realloc(void *old, long long count,'//NL
        text = text// &
            '                   long long elem_size) {'//NL
        text = text// &
            '    size_t bytes;'//NL
        text = text// &
            '    void *p;'//NL
        text = text// &
            '    if (old == NULL) {'//NL
        text = text// &
            '        return _ffc_alloc(count, elem_size);'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    if (count < 0 || elem_size < 0) {'//NL
        text = text// &
            '        ffc_alloc_last_status = FFC_ALLOC_NEGATIVE;'//NL
        text = text// &
            '        return NULL;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    if (elem_size != 0 &&'//NL
        text = text// &
            '        count > (long long)(SIZE_MAX / 2)'//NL
        text = text// &
            '                    / elem_size) {'//NL
        text = text// &
            '        ffc_alloc_last_status = FFC_ALLOC_OVERFLOW;'//NL
        text = text// &
            '        return NULL;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    /* Drop the old key before realloc, which may free it: a'//NL
        text = text// &
            '     * freed pointer must not be read again, even as a hash'//NL
        text = text// &
            '     * key. A failed realloc leaves it valid, so it goes back. */'//NL
        text = text// &
            '    if (!ffc_live_remove(old)) {'//NL
        text = text// &
            '        ffc_alloc_last_status = FFC_ALLOC_DOUBLE_FREE;'//NL
        text = text// &
            '        return NULL;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    bytes = (size_t)(count * elem_size);'//NL
        text = text// &
            '    p = realloc(old, bytes != 0 ? bytes : 1);'//NL
        text = text// &
            '    if (p == NULL) {'//NL
        text = text// &
            '        ffc_live_add(old);'//NL
        text = text// &
            '        ffc_alloc_last_status = FFC_ALLOC_NOMEM;'//NL
        text = text// &
            '        return NULL;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    if (ffc_live_add(p) != 0) {'//NL
        text = text// &
            '        ffc_alloc_last_status = FFC_ALLOC_NOMEM;'//NL
        text = text// &
            '        return NULL;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    ffc_alloc_last_status = 0;'//NL
        text = text// &
            '    return p;'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            '/* Releases storage. owns is the descriptor''s ownership flag: a'//NL
        text = text// &
            ' * borrowed descriptor, such as a section view or a dummy'//NL
        text = text// &
            ' * argument, never frees, and says so rather than doing nothing'//NL
        text = text// &
            ' * silently.'//NL
        text = text// &
            ' *'//NL
        text = text// &
            ' * Releasing a null pointer succeeds, matching Fortran''s'//NL
        text = text// &
            ' * deallocate of an unallocated variable and free(NULL). */'//NL
        text = text// &
            'int _ffc_dealloc(void *p, int owns) {'//NL
        text = text// &
            '    if (p == NULL) {'//NL
        text = text// &
            '        ffc_alloc_last_status = 0;'//NL
        text = text// &
            '        return 0;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    if (!owns) {'//NL
        text = text// &
            '        ffc_alloc_last_status = FFC_ALLOC_BORROWED;'//NL
        text = text// &
            '        return FFC_ALLOC_BORROWED;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    if (!ffc_live_remove(p)) {'//NL
        text = text// &
            '        ffc_alloc_last_status = FFC_ALLOC_DOUBLE_FREE;'//NL
        text = text// &
            '        return FFC_ALLOC_DOUBLE_FREE;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    free(p);'//NL
        text = text// &
            '    ffc_alloc_last_status = 0;'//NL
        text = text// &
            '    return 0;'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            '/* ---- Elemental complex math intrinsics -------------------- */'//NL
        text = text//NL
        text = text// &
            '/* op selects SIN, COS, TAN, EXP, LOG, SQRT, SINH, COSH, TANH,'//NL
        text = text// &
            ' * ASIN, ACOS, ATAN, ASINH, ACOSH, ATANH (1..15), part selects'//NL
        text = text// &
            ' * the real (0) or imaginary (1) component of the result. The'//NL
        text = text// &
            ' * C99 functions are the ones gfortran calls, so results agree'//NL
        text = text// &
            ' * bit for bit. One component per call keeps the ABI to scalar'//NL
        text = text// &
            ' * floating-point arguments and results on every target. */'//NL
        text = text// &
            '#include <complex.h>'//NL
        text = text//NL
        text = text// &
            'static double complex ffc_cmath(int op, double complex z) {'//NL
        text = text// &
            '    switch (op) {'//NL
        text = text// &
            '    case 1: return csin(z);'//NL
        text = text// &
            '    case 2: return ccos(z);'//NL
        text = text// &
            '    case 3: return ctan(z);'//NL
        text = text// &
            '    case 4: return cexp(z);'//NL
        text = text// &
            '    case 5: return clog(z);'//NL
        text = text// &
            '    case 6: return csqrt(z);'//NL
        text = text// &
            '    case 7: return csinh(z);'//NL
        text = text// &
            '    case 8: return ccosh(z);'//NL
        text = text// &
            '    case 9: return ctanh(z);'//NL
        text = text// &
            '    case 10: return casin(z);'//NL
        text = text// &
            '    case 11: return cacos(z);'//NL
        text = text// &
            '    case 12: return catan(z);'//NL
        text = text// &
            '    case 13: return casinh(z);'//NL
        text = text// &
            '    case 14: return cacosh(z);'//NL
        text = text// &
            '    default: return catanh(z);'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            'static float complex ffc_cmathf(int op, float complex z) {'//NL
        text = text// &
            '    switch (op) {'//NL
        text = text// &
            '    case 1: return csinf(z);'//NL
        text = text// &
            '    case 2: return ccosf(z);'//NL
        text = text// &
            '    case 3: return ctanf(z);'//NL
        text = text// &
            '    case 4: return cexpf(z);'//NL
        text = text// &
            '    case 5: return clogf(z);'//NL
        text = text// &
            '    case 6: return csqrtf(z);'//NL
        text = text// &
            '    case 7: return csinhf(z);'//NL
        text = text// &
            '    case 8: return ccoshf(z);'//NL
        text = text// &
            '    case 9: return ctanhf(z);'//NL
        text = text// &
            '    case 10: return casinf(z);'//NL
        text = text// &
            '    case 11: return cacosf(z);'//NL
        text = text// &
            '    case 12: return catanf(z);'//NL
        text = text// &
            '    case 13: return casinhf(z);'//NL
        text = text// &
            '    case 14: return cacoshf(z);'//NL
        text = text// &
            '    default: return catanhf(z);'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            'double _ffc_cmath8(int op, int part, double re, double im) {'//NL
        text = text// &
            '    double complex w = ffc_cmath(op, CMPLX(re, im));'//NL
        text = text// &
            '    return part ? cimag(w) : creal(w);'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            'float _ffc_cmath4(int op, int part, float re, float im) {'//NL
        text = text// &
            '    float complex w = ffc_cmathf(op, CMPLXF(re, im));'//NL
        text = text// &
            '    return part ? cimagf(w) : crealf(w);'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            '/* ---- Integer exponentiation ------------------------------ */'//NL
        text = text//NL
        text = text// &
            '/* base**e for default integers (F2018 10.1.5.2.2). A negative'//NL
        text = text// &
            ' * exponent means 1/(base**|e|) in integer division, so only'//NL
        text = text// &
            ' * a base of 1 or -1 yields a nonzero result. Products wrap'//NL
        text = text// &
            ' * modulo 2**32 through unsigned arithmetic instead of being'//NL
        text = text// &
            ' * undefined, as gfortran''s results do. */'//NL
        text = text// &
            'int _ffc_ipow_i32(int base, int e) {'//NL
        text = text// &
            '    unsigned int result = 1u;'//NL
        text = text// &
            '    unsigned int factor = (unsigned int)base;'//NL
        text = text//NL
        text = text// &
            '    if (e < 0) {'//NL
        text = text// &
            '        if (base == 1) {'//NL
        text = text// &
            '            return 1;'//NL
        text = text// &
            '        }'//NL
        text = text// &
            '        if (base == -1) {'//NL
        text = text// &
            '            return (e % 2 == 0) ? 1 : -1;'//NL
        text = text// &
            '        }'//NL
        text = text// &
            '        return 0;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    while (e > 0) {'//NL
        text = text// &
            '        if (e & 1) {'//NL
        text = text// &
            '            result *= factor;'//NL
        text = text// &
            '        }'//NL
        text = text// &
            '        factor *= factor;'//NL
        text = text// &
            '        e >>= 1;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    return (int)result;'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            '/* The same for integer(8), with products modulo 2**64. */'//NL
        text = text// &
            'long long _ffc_ipow_i64(long long base, long long e) {'//NL
        text = text// &
            '    unsigned long long result = 1ull;'//NL
        text = text// &
            '    unsigned long long factor = (unsigned long long)base;'//NL
        text = text//NL
        text = text// &
            '    if (e < 0) {'//NL
        text = text// &
            '        if (base == 1) {'//NL
        text = text// &
            '            return 1;'//NL
        text = text// &
            '        }'//NL
        text = text// &
            '        if (base == -1) {'//NL
        text = text// &
            '            return (e % 2 == 0) ? 1 : -1;'//NL
        text = text// &
            '        }'//NL
        text = text// &
            '        return 0;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    while (e > 0) {'//NL
        text = text// &
            '        if (e & 1) {'//NL
        text = text// &
            '            result *= factor;'//NL
        text = text// &
            '        }'//NL
        text = text// &
            '        factor *= factor;'//NL
        text = text// &
            '        e >>= 1;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    return (long long)result;'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            '/* ---- Formatted output transfer ----------------------------- */'//NL
        text = text//NL
        text = text// &
            '/* Formatted WRITE and PRINT interpret their format at run time'//NL
        text = text// &
            ' * (F2018 13), so a format held in a character variable, a'//NL
        text = text// &
            ' * FORMAT statement, array items of run-time size and format'//NL
        text = text// &
            ' * reversion all share one implementation. A statement runs as'//NL
        text = text// &
            ' * _ffc_fmt_begin*, one call per output item, _ffc_fmt_end.'//NL
        text = text// &
            ' * Transfers nest because an output item may call a function'//NL
        text = text// &
            ' * that performs its own internal WRITE. */'//NL
        text = text//NL
        text = text// &
            '/* The runtime links without libm, so these stand in for the'//NL
        text = text// &
            ' * <math.h> classification and magnitude helpers. */'//NL
        text = text// &
            'static int ffc_signbit(double v) {'//NL
        text = text// &
            '    unsigned long long bits;'//NL
        text = text// &
            '    memcpy(&bits, &v, sizeof bits);'//NL
        text = text// &
            '    return (int)(bits >> 63);'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            'static int ffc_isnan(double v) {'//NL
        text = text// &
            '    return v != v;'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            'static int ffc_isinf(double v) {'//NL
        text = text// &
            '    return v == v && v - v != v - v;'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            'static double ffc_fabs(double v) {'//NL
        text = text// &
            '    return ffc_signbit(v) ? -v : v;'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            'static double ffc_pow10(int k) {'//NL
        text = text// &
            '    double r = 1.0;'//NL
        text = text// &
            '    while (k > 0) {'//NL
        text = text// &
            '        r *= 10.0;'//NL
        text = text// &
            '        k--;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    while (k < 0) {'//NL
        text = text// &
            '        r /= 10.0;'//NL
        text = text// &
            '        k++;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    return r;'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            'enum {'//NL
        text = text// &
            '    FFC_FK_END, FFC_FK_GSTART, FFC_FK_GEND, FFC_FK_I,'//NL
        text = text// &
            '    FFC_FK_B, FFC_FK_O, FFC_FK_Z, FFC_FK_F, FFC_FK_E,'//NL
        text = text// &
            '    FFC_FK_EN, FFC_FK_ES, FFC_FK_D, FFC_FK_G, FFC_FK_L,'//NL
        text = text// &
            '    FFC_FK_A, FFC_FK_STR, FFC_FK_X, FFC_FK_T, FFC_FK_TL,'//NL
        text = text// &
            '    FFC_FK_TR, FFC_FK_SLASH, FFC_FK_COLON, FFC_FK_S,'//NL
        text = text// &
            '    FFC_FK_SP, FFC_FK_SS, FFC_FK_P, FFC_FK_BN, FFC_FK_BZ,'//NL
        text = text// &
            '    FFC_FK_DC, FFC_FK_DP'//NL
        text = text// &
            '};'//NL
        text = text//NL
        text = text// &
            'struct ffc_fnode {'//NL
        text = text// &
            '    int kind;'//NL
        text = text// &
            '    int rep;'//NL
        text = text// &
            '    int w;'//NL
        text = text// &
            '    int d;'//NL
        text = text// &
            '    int e;'//NL
        text = text// &
            '    int str;'//NL
        text = text// &
            '    int len;'//NL
        text = text// &
            '};'//NL
        text = text//NL
        text = text// &
            '#define FFC_FMT_DEPTH 16'//NL
        text = text// &
            '#define FFC_GROUP_DEPTH 64'//NL
        text = text//NL
        text = text// &
            'struct ffc_xfer {'//NL
        text = text// &
            '    FILE *fp;'//NL
        text = text// &
            '    char *ibuf;'//NL
        text = text// &
            '    long long ilen;'//NL
        text = text// &
            '    long long nrec;'//NL
        text = text// &
            '    long long irec;'//NL
        text = text// &
            '    struct ffc_fnode *nodes;'//NL
        text = text// &
            '    int nnodes;'//NL
        text = text// &
            '    int cap;'//NL
        text = text// &
            '    char *pool;'//NL
        text = text// &
            '    int pool_len;'//NL
        text = text// &
            '    int pool_cap;'//NL
        text = text// &
            '    int pc;'//NL
        text = text// &
            '    int rep_left;'//NL
        text = text// &
            '    int gpc[FFC_GROUP_DEPTH];'//NL
        text = text// &
            '    int gcnt[FFC_GROUP_DEPTH];'//NL
        text = text// &
            '    int gdepth;'//NL
        text = text// &
            '    int rev;'//NL
        text = text// &
            '    int pass_items;'//NL
        text = text// &
            '    int item;'//NL
        text = text// &
            '    int sign_plus;'//NL
        text = text// &
            '    int scale;'//NL
        text = text// &
            '    int dec_comma;'//NL
        text = text// &
            '    int advance;'//NL
        text = text// &
            '    char *rec;'//NL
        text = text// &
            '    long long rlen;'//NL
        text = text// &
            '    long long rcap;'//NL
        text = text// &
            '    long long rpos;'//NL
        text = text// &
            '    int input;'//NL
        text = text// &
            '    int unit;'//NL
        text = text// &
            '    int list;'//NL
        text = text// &
            '    int handles;'//NL
        text = text// &
            '    int status;'//NL
        text = text// &
            '    int blank_zero;'//NL
        text = text// &
            '    int ld_slash;'//NL
        text = text// &
            '    int ld_repeat;'//NL
        text = text// &
            '    int ld_rep_null;'//NL
        text = text// &
            '    int ld_rep_quoted;'//NL
        text = text// &
            '    int lo_char;'//NL
        text = text// &
            '    char *tok;'//NL
        text = text// &
            '    long long tlen;'//NL
        text = text// &
            '    long long tcap;'//NL
        text = text// &
            '};'//NL
        text = text//NL
        text = text// &
            'static struct ffc_xfer ffc_xfers[FFC_FMT_DEPTH];'//NL
        text = text// &
            'static int ffc_xfer_depth = 0;'//NL
        text = text//NL
        text = text// &
            'static void ffc_fmt_fatal(const char *what) {'//NL
        text = text// &
            '    fflush(stdout);'//NL
        text = text// &
            '    fputs("Fortran runtime error: ", stderr);'//NL
        text = text// &
            '    fputs(what, stderr);'//NL
        text = text// &
            '    fputc(''\n'', stderr);'//NL
        text = text// &
            '    exit(2);'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            'static struct ffc_xfer *ffc_xfer_top(void) {'//NL
        text = text// &
            '    if (ffc_xfer_depth <= 0) {'//NL
        text = text// &
            '        ffc_fmt_fatal("formatted transfer item outside I/O");'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    return &ffc_xfers[ffc_xfer_depth - 1];'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            'static void ffc_fmt_add(struct ffc_xfer *x, int kind, int rep,'//NL
        text = text// &
            '                        int w, int d, int e) {'//NL
        text = text// &
            '    struct ffc_fnode *n;'//NL
        text = text// &
            '    if (x->nnodes == x->cap) {'//NL
        text = text// &
            '        x->cap = x->cap ? 2 * x->cap : 32;'//NL
        text = text// &
            '        x->nodes = realloc(x->nodes,'//NL
        text = text// &
            '                           (size_t)x->cap * sizeof(*x->nodes));'//NL
        text = text// &
            '        if (x->nodes == NULL) {'//NL
        text = text// &
            '            ffc_fmt_fatal("out of memory");'//NL
        text = text// &
            '        }'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    n = &x->nodes[x->nnodes++];'//NL
        text = text// &
            '    n->kind = kind;'//NL
        text = text// &
            '    n->rep = rep;'//NL
        text = text// &
            '    n->w = w;'//NL
        text = text// &
            '    n->d = d;'//NL
        text = text// &
            '    n->e = e;'//NL
        text = text// &
            '    n->str = 0;'//NL
        text = text// &
            '    n->len = 0;'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            'static void ffc_fmt_pool(struct ffc_xfer *x, char c) {'//NL
        text = text// &
            '    if (x->pool_len == x->pool_cap) {'//NL
        text = text// &
            '        x->pool_cap = x->pool_cap ? 2 * x->pool_cap : 64;'//NL
        text = text// &
            '        x->pool = realloc(x->pool, (size_t)x->pool_cap);'//NL
        text = text// &
            '        if (x->pool == NULL) {'//NL
        text = text// &
            '            ffc_fmt_fatal("out of memory");'//NL
        text = text// &
            '        }'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    x->pool[x->pool_len++] = c;'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            'struct ffc_fmt_src {'//NL
        text = text// &
            '    const char *s;'//NL
        text = text// &
            '    long long n;'//NL
        text = text// &
            '    long long i;'//NL
        text = text// &
            '};'//NL
        text = text//NL
        text = text// &
            'static int ffc_fmt_peek(struct ffc_fmt_src *f) {'//NL
        text = text// &
            '    while (f->i < f->n && f->s[f->i] == '' '') {'//NL
        text = text// &
            '        f->i++;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    if (f->i >= f->n) {'//NL
        text = text// &
            '        return -1;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    return toupper((unsigned char)f->s[f->i]);'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            'static int ffc_fmt_int(struct ffc_fmt_src *f) {'//NL
        text = text// &
            '    int v = -1;'//NL
        text = text// &
            '    while (ffc_fmt_peek(f) >= ''0'' && ffc_fmt_peek(f) <= ''9'') {'//NL
        text = text// &
            '        if (v < 0) {'//NL
        text = text// &
            '            v = 0;'//NL
        text = text// &
            '        }'//NL
        text = text// &
            '        v = 10 * v + (f->s[f->i] - ''0'');'//NL
        text = text// &
            '        f->i++;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    return v;'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            'static void ffc_fmt_bad(const char *why) {'//NL
        text = text// &
            '    char msg[128];'//NL
        text = text// &
            '    snprintf(msg, sizeof msg, "%s in format", why);'//NL
        text = text// &
            '    ffc_fmt_fatal(msg);'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            '/* w, w.d and w.dEe of a data edit descriptor. need_w and'//NL
        text = text// &
            ' * need_d say which parts the descriptor requires. */'//NL
        text = text// &
            'static void ffc_fmt_wde(struct ffc_xfer *x,'//NL
        text = text// &
            '                        struct ffc_fmt_src *f, int kind,'//NL
        text = text// &
            '                        int rep, int need_w, int need_d,'//NL
        text = text// &
            '                        int allow_e) {'//NL
        text = text// &
            '    int w = ffc_fmt_int(f);'//NL
        text = text// &
            '    int d = -1;'//NL
        text = text// &
            '    int e = -1;'//NL
        text = text// &
            '    if (w < 0 && need_w) {'//NL
        text = text// &
            '        ffc_fmt_bad("Nonnegative width required");'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    if (ffc_fmt_peek(f) == ''.'') {'//NL
        text = text// &
            '        f->i++;'//NL
        text = text// &
            '        d = ffc_fmt_int(f);'//NL
        text = text// &
            '        if (d < 0) {'//NL
        text = text// &
            '            ffc_fmt_bad("Nonnegative digit count required");'//NL
        text = text// &
            '        }'//NL
        text = text// &
            '        if (allow_e && ffc_fmt_peek(f) == ''E'') {'//NL
        text = text// &
            '            f->i++;'//NL
        text = text// &
            '            e = ffc_fmt_int(f);'//NL
        text = text// &
            '            if (e <= 0) {'//NL
        text = text// &
            '                ffc_fmt_bad("Positive exponent width required");'//NL
        text = text// &
            '            }'//NL
        text = text// &
            '        }'//NL
        text = text// &
            '    } else if (need_d && w != 0) {'//NL
        text = text// &
            '        ffc_fmt_bad("Period required");'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    ffc_fmt_add(x, kind, rep, w, d, e);'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            'static void ffc_fmt_parse_list(struct ffc_xfer *x,'//NL
        text = text// &
            '                               struct ffc_fmt_src *f,'//NL
        text = text// &
            '                               int depth) {'//NL
        text = text// &
            '    for (;;) {'//NL
        text = text// &
            '        int c = ffc_fmt_peek(f);'//NL
        text = text// &
            '        int rep = -1;'//NL
        text = text// &
            '        int neg = 0;'//NL
        text = text// &
            '        if (c == '','') {'//NL
        text = text// &
            '            f->i++;'//NL
        text = text// &
            '            continue;'//NL
        text = text// &
            '        }'//NL
        text = text// &
            '        if (c < 0) {'//NL
        text = text// &
            '            ffc_fmt_bad("Missing closing parenthesis");'//NL
        text = text// &
            '        }'//NL
        text = text// &
            '        if (c == '')'') {'//NL
        text = text// &
            '            f->i++;'//NL
        text = text// &
            '            return;'//NL
        text = text// &
            '        }'//NL
        text = text// &
            '        if (c == ''-'' || c == ''+'') {'//NL
        text = text// &
            '            neg = c == ''-'';'//NL
        text = text// &
            '            f->i++;'//NL
        text = text// &
            '            rep = ffc_fmt_int(f);'//NL
        text = text// &
            '            if (rep < 0 || ffc_fmt_peek(f) != ''P'') {'//NL
        text = text// &
            '                ffc_fmt_bad("Expected P edit descriptor");'//NL
        text = text// &
            '            }'//NL
        text = text// &
            '        } else if (c == ''*'') {'//NL
        text = text// &
            '            f->i++;'//NL
        text = text// &
            '            if (ffc_fmt_peek(f) != ''('') {'//NL
        text = text// &
            '                ffc_fmt_bad("Expected ''('' after ''*''");'//NL
        text = text// &
            '            }'//NL
        text = text// &
            '            rep = -2;'//NL
        text = text// &
            '        } else {'//NL
        text = text// &
            '            rep = ffc_fmt_int(f);'//NL
        text = text// &
            '        }'//NL
        text = text// &
            '        c = ffc_fmt_peek(f);'//NL
        text = text// &
            '        if (c < 0) {'//NL
        text = text// &
            '            ffc_fmt_bad("Missing closing parenthesis");'//NL
        text = text// &
            '        }'//NL
        text = text// &
            '        f->i++;'//NL
        text = text// &
            '        if (c == ''('') {'//NL
        text = text// &
            '            int start = x->nnodes;'//NL
        text = text// &
            '            if (depth + 1 >= FFC_GROUP_DEPTH) {'//NL
        text = text// &
            '                ffc_fmt_bad("Format nested too deeply");'//NL
        text = text// &
            '            }'//NL
        text = text// &
            '            /* An unlimited group counts down from -1, so it'//NL
        text = text// &
            '             * never reaches zero. */'//NL
        text = text// &
            '            ffc_fmt_add(x, FFC_FK_GSTART,'//NL
        text = text// &
            '                        rep == -2 ? -1 : rep < 0 ? 1 : rep,'//NL
        text = text// &
            '                        0, 0, 0);'//NL
        text = text// &
            '            ffc_fmt_parse_list(x, f, depth + 1);'//NL
        text = text// &
            '            ffc_fmt_add(x, FFC_FK_GEND, 0, 0, 0, 0);'//NL
        text = text// &
            '            if (depth == 0) {'//NL
        text = text// &
            '                x->rev = start;'//NL
        text = text// &
            '            }'//NL
        text = text// &
            '            continue;'//NL
        text = text// &
            '        }'//NL
        text = text// &
            '        if (c == ''\'''' || c == ''"'') {'//NL
        text = text// &
            '            int q = c;'//NL
        text = text// &
            '            int start = x->pool_len;'//NL
        text = text// &
            '            for (;;) {'//NL
        text = text// &
            '                if (f->i >= f->n) {'//NL
        text = text// &
            '                    ffc_fmt_bad("Unterminated string");'//NL
        text = text// &
            '                }'//NL
        text = text// &
            '                if (f->s[f->i] == q) {'//NL
        text = text// &
            '                    if (f->i + 1 < f->n && f->s[f->i + 1] == q) {'//NL
        text = text// &
            '                        ffc_fmt_pool(x, (char)q);'//NL
        text = text// &
            '                        f->i += 2;'//NL
        text = text// &
            '                        continue;'//NL
        text = text// &
            '                    }'//NL
        text = text// &
            '                    f->i++;'//NL
        text = text// &
            '                    break;'//NL
        text = text// &
            '                }'//NL
        text = text// &
            '                ffc_fmt_pool(x, f->s[f->i++]);'//NL
        text = text// &
            '            }'//NL
        text = text// &
            '            ffc_fmt_add(x, FFC_FK_STR, 1, 0, 0, 0);'//NL
        text = text// &
            '            x->nodes[x->nnodes - 1].str = start;'//NL
        text = text// &
            '            x->nodes[x->nnodes - 1].len = x->pool_len - start;'//NL
        text = text// &
            '            continue;'//NL
        text = text// &
            '        }'//NL
        text = text// &
            '        switch (c) {'//NL
        text = text// &
            '        case ''H'': {'//NL
        text = text// &
            '            int start = x->pool_len;'//NL
        text = text// &
            '            int k;'//NL
        text = text// &
            '            if (rep <= 0) {'//NL
        text = text// &
            '                ffc_fmt_bad("Positive count required before H");'//NL
        text = text// &
            '            }'//NL
        text = text// &
            '            for (k = 0; k < rep; k++) {'//NL
        text = text// &
            '                if (f->i >= f->n) {'//NL
        text = text// &
            '                    ffc_fmt_bad("H edit descriptor too long");'//NL
        text = text// &
            '                }'//NL
        text = text// &
            '                ffc_fmt_pool(x, f->s[f->i++]);'//NL
        text = text// &
            '            }'//NL
        text = text// &
            '            ffc_fmt_add(x, FFC_FK_STR, 1, 0, 0, 0);'//NL
        text = text// &
            '            x->nodes[x->nnodes - 1].str = start;'//NL
        text = text// &
            '            x->nodes[x->nnodes - 1].len = rep;'//NL
        text = text// &
            '            continue;'//NL
        text = text// &
            '        }'//NL
        text = text// &
            '        case ''P'':'//NL
        text = text// &
            '            if (rep < 0) {'//NL
        text = text// &
            '                ffc_fmt_bad("Scale factor required before P");'//NL
        text = text// &
            '            }'//NL
        text = text// &
            '            ffc_fmt_add(x, FFC_FK_P, 1, neg ? -rep : rep, 0, 0);'//NL
        text = text// &
            '            continue;'//NL
        text = text// &
            '        case ''X'':'//NL
        text = text// &
            '            ffc_fmt_add(x, FFC_FK_X, 1, rep < 0 ? 1 : rep, 0, 0);'//NL
        text = text// &
            '            continue;'//NL
        text = text// &
            '        case ''/'':'//NL
        text = text// &
            '            ffc_fmt_add(x, FFC_FK_SLASH, rep < 0 ? 1 : rep,'//NL
        text = text// &
            '                        0, 0, 0);'//NL
        text = text// &
            '            continue;'//NL
        text = text// &
            '        case '':'':'//NL
        text = text// &
            '            ffc_fmt_add(x, FFC_FK_COLON, 1, 0, 0, 0);'//NL
        text = text// &
            '            continue;'//NL
        text = text// &
            '        }'//NL
        text = text// &
            '        if (rep == 0) {'//NL
        text = text// &
            '            ffc_fmt_bad("Zero repeat count");'//NL
        text = text// &
            '        }'//NL
        text = text// &
            '        if (rep < 0) {'//NL
        text = text// &
            '            rep = 1;'//NL
        text = text// &
            '        }'//NL
        text = text// &
            '        switch (c) {'//NL
        text = text// &
            '        case ''I'':'//NL
        text = text// &
            '            ffc_fmt_wde(x, f, FFC_FK_I, rep, 1, 0, 0);'//NL
        text = text// &
            '            break;'//NL
        text = text// &
            '        case ''O'':'//NL
        text = text// &
            '            ffc_fmt_wde(x, f, FFC_FK_O, rep, 1, 0, 0);'//NL
        text = text// &
            '            break;'//NL
        text = text// &
            '        case ''Z'':'//NL
        text = text// &
            '            ffc_fmt_wde(x, f, FFC_FK_Z, rep, 1, 0, 0);'//NL
        text = text// &
            '            break;'//NL
        text = text// &
            '        case ''B'':'//NL
        text = text// &
            '            c = ffc_fmt_peek(f);'//NL
        text = text// &
            '            if (c == ''N'' || c == ''Z'') {'//NL
        text = text// &
            '                f->i++;'//NL
        text = text// &
            '                ffc_fmt_add(x, c == ''N'' ? FFC_FK_BN : FFC_FK_BZ,'//NL
        text = text// &
            '                            1, 0, 0, 0);'//NL
        text = text// &
            '            } else {'//NL
        text = text// &
            '                ffc_fmt_wde(x, f, FFC_FK_B, rep, 1, 0, 0);'//NL
        text = text// &
            '            }'//NL
        text = text// &
            '            break;'//NL
        text = text// &
            '        case ''F'':'//NL
        text = text// &
            '            ffc_fmt_wde(x, f, FFC_FK_F, rep, 1, 1, 0);'//NL
        text = text// &
            '            break;'//NL
        text = text// &
            '        case ''E'':'//NL
        text = text// &
            '            c = ffc_fmt_peek(f);'//NL
        text = text// &
            '            if (c == ''N'' || c == ''S'') {'//NL
        text = text// &
            '                f->i++;'//NL
        text = text// &
            '                ffc_fmt_wde(x, f,'//NL
        text = text// &
            '                            c == ''N'' ? FFC_FK_EN : FFC_FK_ES,'//NL
        text = text// &
            '                            rep, 1, 1, 1);'//NL
        text = text// &
            '            } else if (c == ''X'') {'//NL
        text = text// &
            '                ffc_fmt_bad("EX edit descriptor not supported");'//NL
        text = text// &
            '            } else {'//NL
        text = text// &
            '                ffc_fmt_wde(x, f, FFC_FK_E, rep, 1, 1, 1);'//NL
        text = text// &
            '            }'//NL
        text = text// &
            '            break;'//NL
        text = text// &
            '        case ''D'':'//NL
        text = text// &
            '            c = ffc_fmt_peek(f);'//NL
        text = text// &
            '            if (c == ''C'' || c == ''P'') {'//NL
        text = text// &
            '                f->i++;'//NL
        text = text// &
            '                ffc_fmt_add(x, c == ''C'' ? FFC_FK_DC : FFC_FK_DP,'//NL
        text = text// &
            '                            1, 0, 0, 0);'//NL
        text = text// &
            '            } else if (c == ''T'') {'//NL
        text = text// &
            '                ffc_fmt_bad("DT edit descriptor not supported");'//NL
        text = text// &
            '            } else {'//NL
        text = text// &
            '                ffc_fmt_wde(x, f, FFC_FK_D, rep, 1, 1, 0);'//NL
        text = text// &
            '            }'//NL
        text = text// &
            '            break;'//NL
        text = text// &
            '        case ''G'':'//NL
        text = text// &
            '            ffc_fmt_wde(x, f, FFC_FK_G, rep, 1, 0, 1);'//NL
        text = text// &
            '            break;'//NL
        text = text// &
            '        case ''L'':'//NL
        text = text// &
            '            ffc_fmt_wde(x, f, FFC_FK_L, rep, 0, 0, 0);'//NL
        text = text// &
            '            break;'//NL
        text = text// &
            '        case ''A'':'//NL
        text = text// &
            '            ffc_fmt_wde(x, f, FFC_FK_A, rep, 0, 0, 0);'//NL
        text = text// &
            '            break;'//NL
        text = text// &
            '        case ''T'': {'//NL
        text = text// &
            '            int k;'//NL
        text = text// &
            '            c = ffc_fmt_peek(f);'//NL
        text = text// &
            '            k = FFC_FK_T;'//NL
        text = text// &
            '            if (c == ''L'' || c == ''R'') {'//NL
        text = text// &
            '                f->i++;'//NL
        text = text// &
            '                k = c == ''L'' ? FFC_FK_TL : FFC_FK_TR;'//NL
        text = text// &
            '            }'//NL
        text = text// &
            '            ffc_fmt_add(x, k, 1, ffc_fmt_int(f), 0, 0);'//NL
        text = text// &
            '            if (x->nodes[x->nnodes - 1].w < 0 ||'//NL
        text = text// &
            '                (k == FFC_FK_T &&'//NL
        text = text// &
            '                 x->nodes[x->nnodes - 1].w == 0)) {'//NL
        text = text// &
            '                ffc_fmt_bad("Positive width required with T");'//NL
        text = text// &
            '            }'//NL
        text = text// &
            '            break;'//NL
        text = text// &
            '        }'//NL
        text = text// &
            '        case ''S'':'//NL
        text = text// &
            '            c = ffc_fmt_peek(f);'//NL
        text = text// &
            '            if (c == ''P'') {'//NL
        text = text// &
            '                f->i++;'//NL
        text = text// &
            '                ffc_fmt_add(x, FFC_FK_SP, 1, 0, 0, 0);'//NL
        text = text// &
            '            } else if (c == ''S'') {'//NL
        text = text// &
            '                f->i++;'//NL
        text = text// &
            '                ffc_fmt_add(x, FFC_FK_SS, 1, 0, 0, 0);'//NL
        text = text// &
            '            } else {'//NL
        text = text// &
            '                ffc_fmt_add(x, FFC_FK_S, 1, 0, 0, 0);'//NL
        text = text// &
            '            }'//NL
        text = text// &
            '            break;'//NL
        text = text// &
            '        case ''R'':'//NL
        text = text// &
            '            ffc_fmt_bad("Rounding edit descriptor not supported");'//NL
        text = text// &
            '            break;'//NL
        text = text// &
            '        default:'//NL
        text = text// &
            '            ffc_fmt_bad("Unexpected element");'//NL
        text = text// &
            '        }'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            'static void ffc_fmt_parse(struct ffc_xfer *x, const char *s,'//NL
        text = text// &
            '                          long long n) {'//NL
        text = text// &
            '    struct ffc_fmt_src f;'//NL
        text = text// &
            '    f.s = s;'//NL
        text = text// &
            '    f.n = n;'//NL
        text = text// &
            '    f.i = 0;'//NL
        text = text// &
            '    x->nnodes = 0;'//NL
        text = text// &
            '    x->pool_len = 0;'//NL
        text = text// &
            '    x->rev = 0;'//NL
        text = text// &
            '    if (ffc_fmt_peek(&f) != ''('') {'//NL
        text = text// &
            '        ffc_fmt_bad("Missing initial left parenthesis");'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    f.i++;'//NL
        text = text// &
            '    ffc_fmt_parse_list(x, &f, 0);'//NL
        text = text// &
            '    ffc_fmt_add(x, FFC_FK_END, 0, 0, 0, 0);'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            'static void ffc_rec_reserve(struct ffc_xfer *x, long long n) {'//NL
        text = text// &
            '    if (n <= x->rcap) {'//NL
        text = text// &
            '        return;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    while (x->rcap < n) {'//NL
        text = text// &
            '        x->rcap = x->rcap ? 2 * x->rcap : 256;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    x->rec = realloc(x->rec, (size_t)x->rcap);'//NL
        text = text// &
            '    if (x->rec == NULL) {'//NL
        text = text// &
            '        ffc_fmt_fatal("out of memory");'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            'static void ffc_rec_put(struct ffc_xfer *x, const char *s,'//NL
        text = text// &
            '                        long long n) {'//NL
        text = text// &
            '    long long end = x->rpos + n;'//NL
        text = text// &
            '    if (x->ibuf != NULL && end > x->ilen) {'//NL
        text = text// &
            '        ffc_fmt_fatal("End of record");'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    ffc_rec_reserve(x, end);'//NL
        text = text// &
            '    if (x->rpos > x->rlen) {'//NL
        text = text// &
            '        memset(x->rec + x->rlen, '' '','//NL
        text = text// &
            '               (size_t)(x->rpos - x->rlen));'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    memcpy(x->rec + x->rpos, s, (size_t)n);'//NL
        text = text// &
            '    x->rpos = end;'//NL
        text = text// &
            '    if (end > x->rlen) {'//NL
        text = text// &
            '        x->rlen = end;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            'static void ffc_rec_fill(struct ffc_xfer *x, char c,'//NL
        text = text// &
            '                         long long n) {'//NL
        text = text// &
            '    char buf[64];'//NL
        text = text// &
            '    memset(buf, c, sizeof buf);'//NL
        text = text// &
            '    while (n > 0) {'//NL
        text = text// &
            '        long long k = n < 64 ? n : 64;'//NL
        text = text// &
            '        ffc_rec_put(x, buf, k);'//NL
        text = text// &
            '        n -= k;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            '/* Ends the current record. newline is 0 only for the record a'//NL
        text = text// &
            ' * nonadvancing WRITE leaves open. */'//NL
        text = text// &
            'static void ffc_rd_record(struct ffc_xfer *x);'//NL
        text = text//NL
        text = text// &
            'static void ffc_rec_emit(struct ffc_xfer *x, int newline) {'//NL
        text = text// &
            '    if (x->input) {'//NL
        text = text// &
            '        ffc_rd_record(x);'//NL
        text = text// &
            '        return;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    if (x->ibuf != NULL) {'//NL
        text = text// &
            '        char *dst;'//NL
        text = text// &
            '        if (x->irec >= x->nrec) {'//NL
        text = text// &
            '            ffc_fmt_fatal("End of file");'//NL
        text = text// &
            '        }'//NL
        text = text// &
            '        dst = x->ibuf + x->irec * x->ilen;'//NL
        text = text// &
            '        memcpy(dst, x->rec, (size_t)x->rlen);'//NL
        text = text// &
            '        memset(dst + x->rlen, '' '', (size_t)(x->ilen - x->rlen));'//NL
        text = text// &
            '        x->irec++;'//NL
        text = text// &
            '    } else if (x->fp != NULL) {'//NL
        text = text// &
            '        if (x->rlen > 0) {'//NL
        text = text// &
            '            fwrite(x->rec, 1, (size_t)x->rlen, x->fp);'//NL
        text = text// &
            '        }'//NL
        text = text// &
            '        if (newline) {'//NL
        text = text// &
            '            fputc(''\n'', x->fp);'//NL
        text = text// &
            '        }'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    x->rlen = 0;'//NL
        text = text// &
            '    x->rpos = 0;'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            '/* Runs control edit descriptors up to the next data edit'//NL
        text = text// &
            ' * descriptor. at_end is set when no output item remains, and'//NL
        text = text// &
            ' * then a colon or the end of the format also stops. Returns'//NL
        text = text// &
            ' * the data node, or NULL at a stop. */'//NL
        text = text// &
            'static struct ffc_fnode *ffc_fmt_advance(struct ffc_xfer *x,'//NL
        text = text// &
            '                                         int at_end) {'//NL
        text = text// &
            '    for (;;) {'//NL
        text = text// &
            '        struct ffc_fnode *n = &x->nodes[x->pc];'//NL
        text = text// &
            '        switch (n->kind) {'//NL
        text = text// &
            '        case FFC_FK_END:'//NL
        text = text// &
            '            if (at_end) {'//NL
        text = text// &
            '                return NULL;'//NL
        text = text// &
            '            }'//NL
        text = text// &
            '            if (x->pass_items == 0) {'//NL
        text = text// &
            '                ffc_fmt_fatal("Insufficient data descriptors in "'//NL
        text = text// &
            '                              "format after reversion");'//NL
        text = text// &
            '            }'//NL
        text = text// &
            '            ffc_rec_emit(x, 1);'//NL
        text = text// &
            '            x->pc = x->rev;'//NL
        text = text// &
            '            x->gdepth = 0;'//NL
        text = text// &
            '            x->pass_items = 0;'//NL
        text = text// &
            '            continue;'//NL
        text = text// &
            '        case FFC_FK_GSTART:'//NL
        text = text// &
            '            x->gpc[x->gdepth] = x->pc;'//NL
        text = text// &
            '            x->gcnt[x->gdepth] = n->rep;'//NL
        text = text// &
            '            x->gdepth++;'//NL
        text = text// &
            '            x->pc++;'//NL
        text = text// &
            '            continue;'//NL
        text = text// &
            '        case FFC_FK_GEND: {'//NL
        text = text// &
            '            int g = x->gdepth - 1;'//NL
        text = text// &
            '            if (x->gcnt[g] > 0) {'//NL
        text = text// &
            '                x->gcnt[g]--;'//NL
        text = text// &
            '            }'//NL
        text = text// &
            '            if (x->gcnt[g] != 0) {'//NL
        text = text// &
            '                if (at_end && x->gcnt[g] < 0) {'//NL
        text = text// &
            '                    return NULL;'//NL
        text = text// &
            '                }'//NL
        text = text// &
            '                x->pc = x->gpc[g] + 1;'//NL
        text = text// &
            '            } else {'//NL
        text = text// &
            '                x->gdepth--;'//NL
        text = text// &
            '                x->pc++;'//NL
        text = text// &
            '            }'//NL
        text = text// &
            '            continue;'//NL
        text = text// &
            '        }'//NL
        text = text// &
            '        case FFC_FK_STR:'//NL
        text = text// &
            '            if (x->input) {'//NL
        text = text// &
            '                x->rpos += n->len;'//NL
        text = text// &
            '            } else {'//NL
        text = text// &
            '                ffc_rec_put(x, x->pool + n->str, n->len);'//NL
        text = text// &
            '            }'//NL
        text = text// &
            '            break;'//NL
        text = text// &
            '        case FFC_FK_X:'//NL
        text = text// &
            '        case FFC_FK_TR:'//NL
        text = text// &
            '            x->rpos += n->w;'//NL
        text = text// &
            '            break;'//NL
        text = text// &
            '        case FFC_FK_TL:'//NL
        text = text// &
            '            x->rpos = x->rpos > n->w ? x->rpos - n->w : 0;'//NL
        text = text// &
            '            break;'//NL
        text = text// &
            '        case FFC_FK_T:'//NL
        text = text// &
            '            x->rpos = n->w - 1;'//NL
        text = text// &
            '            break;'//NL
        text = text// &
            '        case FFC_FK_SLASH: {'//NL
        text = text// &
            '            int k;'//NL
        text = text// &
            '            for (k = 0; k < n->rep; k++) {'//NL
        text = text// &
            '                ffc_rec_emit(x, 1);'//NL
        text = text// &
            '            }'//NL
        text = text// &
            '            break;'//NL
        text = text// &
            '        }'//NL
        text = text// &
            '        case FFC_FK_COLON:'//NL
        text = text// &
            '            if (at_end) {'//NL
        text = text// &
            '                return NULL;'//NL
        text = text// &
            '            }'//NL
        text = text// &
            '            break;'//NL
        text = text// &
            '        case FFC_FK_S:'//NL
        text = text// &
            '        case FFC_FK_SS:'//NL
        text = text// &
            '            x->sign_plus = 0;'//NL
        text = text// &
            '            break;'//NL
        text = text// &
            '        case FFC_FK_SP:'//NL
        text = text// &
            '            x->sign_plus = 1;'//NL
        text = text// &
            '            break;'//NL
        text = text// &
            '        case FFC_FK_P:'//NL
        text = text// &
            '            x->scale = n->w;'//NL
        text = text// &
            '            break;'//NL
        text = text// &
            '        case FFC_FK_BN:'//NL
        text = text// &
            '            x->blank_zero = 0;'//NL
        text = text// &
            '            break;'//NL
        text = text// &
            '        case FFC_FK_BZ:'//NL
        text = text// &
            '            x->blank_zero = 1;'//NL
        text = text// &
            '            break;'//NL
        text = text// &
            '        case FFC_FK_DC:'//NL
        text = text// &
            '            x->dec_comma = 1;'//NL
        text = text// &
            '            break;'//NL
        text = text// &
            '        case FFC_FK_DP:'//NL
        text = text// &
            '            x->dec_comma = 0;'//NL
        text = text// &
            '            break;'//NL
        text = text// &
            '        default:'//NL
        text = text// &
            '            if (at_end) {'//NL
        text = text// &
            '                return NULL;'//NL
        text = text// &
            '            }'//NL
        text = text// &
            '            if (x->rep_left == 0) {'//NL
        text = text// &
            '                x->rep_left = n->rep;'//NL
        text = text// &
            '            }'//NL
        text = text// &
            '            x->rep_left--;'//NL
        text = text// &
            '            if (x->rep_left == 0) {'//NL
        text = text// &
            '                x->pc++;'//NL
        text = text// &
            '            }'//NL
        text = text// &
            '            x->pass_items++;'//NL
        text = text// &
            '            return n;'//NL
        text = text// &
            '        }'//NL
        text = text// &
            '        x->pc++;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            '/* A NULL format, or a negative length, selects list-directed'//NL
        text = text// &
            ' * editing. */'//NL
        text = text// &
            'static void ffc_xfer_start(struct ffc_xfer *x, const char *fmt,'//NL
        text = text// &
            '                           long long fmt_len) {'//NL
        text = text// &
            '    x->list = fmt == NULL || fmt_len < 0;'//NL
        text = text// &
            '    if (x->list) {'//NL
        text = text// &
            '        x->nnodes = 0;'//NL
        text = text// &
            '        x->pool_len = 0;'//NL
        text = text// &
            '    } else {'//NL
        text = text// &
            '        ffc_fmt_parse(x, fmt, fmt_len);'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    x->pc = 0;'//NL
        text = text// &
            '    x->rep_left = 0;'//NL
        text = text// &
            '    x->gdepth = 0;'//NL
        text = text// &
            '    x->pass_items = 0;'//NL
        text = text// &
            '    x->item = 0;'//NL
        text = text// &
            '    x->sign_plus = 0;'//NL
        text = text// &
            '    x->scale = 0;'//NL
        text = text// &
            '    x->dec_comma = 0;'//NL
        text = text// &
            '    x->rlen = 0;'//NL
        text = text// &
            '    x->rpos = 0;'//NL
        text = text// &
            '    x->input = 0;'//NL
        text = text// &
            '    x->status = 0;'//NL
        text = text// &
            '    x->lo_char = 0;'//NL
        text = text// &
            '    x->blank_zero = 0;'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            'static struct ffc_xfer *ffc_xfer_push(void) {'//NL
        text = text// &
            '    if (ffc_xfer_depth >= FFC_FMT_DEPTH) {'//NL
        text = text// &
            '        ffc_fmt_fatal("formatted transfers nested too deeply");'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    return &ffc_xfers[ffc_xfer_depth++];'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            '/* SIGN= of an OPEN: plus 1 is SIGN=''PLUS'', 0 SUPPRESS or'//NL
        text = text// &
            ' * PROCESSOR_DEFINED, which print no optional plus sign. */'//NL
        text = text// &
            'void _ffc_unit_set_sign(int unit, int plus) {'//NL
        text = text// &
            '    if (ffc_unit_valid(unit)) {'//NL
        text = text// &
            '        ffc_units[unit].sign_plus = plus;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            '/* Begins a formatted WRITE or PRINT on an external unit. A'//NL
        text = text// &
            ' * nonadvancing transfer (advance 0) leaves its last record'//NL
        text = text// &
            ' * open. */'//NL
        text = text// &
            'void _ffc_fmt_begin(int unit, const char *fmt,'//NL
        text = text// &
            '                    long long fmt_len, int advance) {'//NL
        text = text// &
            '    struct ffc_xfer *x = ffc_xfer_push();'//NL
        text = text// &
            '    x->fp = _ffc_unit_file(unit);'//NL
        text = text// &
            '    x->ibuf = NULL;'//NL
        text = text// &
            '    x->advance = advance;'//NL
        text = text// &
            '    ffc_xfer_start(x, fmt, fmt_len);'//NL
        text = text// &
            '    if (ffc_unit_valid(unit)) {'//NL
        text = text// &
            '        x->sign_plus = ffc_units[unit].sign_plus;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    ffc_unit_last_status = x->fp == NULL ? FFC_IOSTAT_NOUNIT : 0;'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            '/* Begins a formatted WRITE to an internal file of nrec records'//NL
        text = text// &
            ' * of reclen characters each, the elements of a character array'//NL
        text = text// &
            ' * or a single character variable (nrec 1). */'//NL
        text = text// &
            'void _ffc_fmt_begin_internal(char *buf, long long reclen,'//NL
        text = text// &
            '                             long long nrec, const char *fmt,'//NL
        text = text// &
            '                             long long fmt_len) {'//NL
        text = text// &
            '    struct ffc_xfer *x = ffc_xfer_push();'//NL
        text = text// &
            '    x->fp = NULL;'//NL
        text = text// &
            '    x->ibuf = buf;'//NL
        text = text// &
            '    x->ilen = reclen;'//NL
        text = text// &
            '    x->nrec = nrec;'//NL
        text = text// &
            '    x->irec = 0;'//NL
        text = text// &
            '    x->advance = 1;'//NL
        text = text// &
            '    ffc_xfer_start(x, fmt, fmt_len);'//NL
        text = text// &
            '    ffc_unit_last_status = 0;'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            'int _ffc_fmt_end(void) {'//NL
        text = text// &
            '    struct ffc_xfer *x = ffc_xfer_top();'//NL
        text = text// &
            '    if (!x->list) {'//NL
        text = text// &
            '        ffc_fmt_advance(x, 1);'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    if (x->ibuf != NULL) {'//NL
        text = text// &
            '        if (x->rlen > 0 || x->irec == 0) {'//NL
        text = text// &
            '            ffc_rec_emit(x, 1);'//NL
        text = text// &
            '        }'//NL
        text = text// &
            '    } else {'//NL
        text = text// &
            '        /* A nonadvancing record keeps trailing positioning'//NL
        text = text// &
            '         * blanks, since later output continues after them. */'//NL
        text = text// &
            '        if (!x->advance && x->rpos > x->rlen) {'//NL
        text = text// &
            '            ffc_rec_fill(x, '' '', 0);'//NL
        text = text// &
            '            ffc_rec_put(x, "", 0);'//NL
        text = text// &
            '        }'//NL
        text = text// &
            '        ffc_rec_emit(x, x->advance);'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    ffc_xfer_depth--;'//NL
        text = text// &
            '    return ffc_unit_last_status;'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            'static void ffc_fmt_type_error(struct ffc_xfer *x,'//NL
        text = text// &
            '                               const char *want,'//NL
        text = text// &
            '                               const char *got) {'//NL
        text = text// &
            '    char msg[160];'//NL
        text = text// &
            '    snprintf(msg, sizeof msg,'//NL
        text = text// &
            '             "Expected %s for item %d in formatted transfer, "'//NL
        text = text// &
            '             "got %s", want, x->item, got);'//NL
        text = text// &
            '    ffc_fmt_fatal(msg);'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            '/* Right-justifies text in a field of width w, or fills it with'//NL
        text = text// &
            ' * asterisks when the text does not fit. w 0 is the minimal'//NL
        text = text// &
            ' * width. */'//NL
        text = text// &
            'static void ffc_put_field(struct ffc_xfer *x, const char *s,'//NL
        text = text// &
            '                          int n, int w) {'//NL
        text = text// &
            '    if (w == 0) {'//NL
        text = text// &
            '        ffc_rec_put(x, s, n);'//NL
        text = text// &
            '    } else if (n > w) {'//NL
        text = text// &
            '        ffc_rec_fill(x, ''*'', w);'//NL
        text = text// &
            '    } else {'//NL
        text = text// &
            '        ffc_rec_fill(x, '' '', w - n);'//NL
        text = text// &
            '        ffc_rec_put(x, s, n);'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            'static void ffc_put_int(struct ffc_xfer *x, struct ffc_fnode *n,'//NL
        text = text// &
            '                        long long v, int bits) {'//NL
        text = text// &
            '    char digits[80];'//NL
        text = text// &
            '    char out[96];'//NL
        text = text// &
            '    unsigned long long u;'//NL
        text = text// &
            '    int nd = 0;'//NL
        text = text// &
            '    int len = 0;'//NL
        text = text// &
            '    int k;'//NL
        text = text// &
            '    int radix = 10;'//NL
        text = text// &
            '    if (n->kind == FFC_FK_B) {'//NL
        text = text// &
            '        radix = 2;'//NL
        text = text// &
            '    } else if (n->kind == FFC_FK_O) {'//NL
        text = text// &
            '        radix = 8;'//NL
        text = text// &
            '    } else if (n->kind == FFC_FK_Z) {'//NL
        text = text// &
            '        radix = 16;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    if (radix == 10) {'//NL
        text = text// &
            '        u = v < 0 ? 0ULL - (unsigned long long)v'//NL
        text = text// &
            '                  : (unsigned long long)v;'//NL
        text = text// &
            '    } else {'//NL
        text = text// &
            '        u = (unsigned long long)v;'//NL
        text = text// &
            '        if (bits < 64) {'//NL
        text = text// &
            '            u &= (1ULL << bits) - 1ULL;'//NL
        text = text// &
            '        }'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    while (u != 0) {'//NL
        text = text// &
            '        digits[nd++] = "0123456789ABCDEF"[u % radix];'//NL
        text = text// &
            '        u /= radix;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    if (n->d < 0 && nd == 0) {'//NL
        text = text// &
            '        digits[nd++] = ''0'';'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    /* Zero under Iw.0 has no digits, and a field of width 0'//NL
        text = text// &
            '     * then still holds one blank (13.7.2.2). */'//NL
        text = text// &
            '    if (nd == 0 && n->d <= 0 && n->w == 0 &&'//NL
        text = text// &
            '        !(radix == 10 && x->sign_plus)) {'//NL
        text = text// &
            '        ffc_rec_put(x, " ", 1);'//NL
        text = text// &
            '        return;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    if (radix == 10 && v < 0) {'//NL
        text = text// &
            '        out[len++] = ''-'';'//NL
        text = text// &
            '    } else if (radix == 10 && x->sign_plus) {'//NL
        text = text// &
            '        out[len++] = ''+'';'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    for (k = nd; k < n->d && len < 90; k++) {'//NL
        text = text// &
            '        out[len++] = ''0'';'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    while (nd > 0) {'//NL
        text = text// &
            '        out[len++] = digits[--nd];'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    ffc_put_field(x, out, len, n->w);'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            'static void ffc_put_special(struct ffc_xfer *x, double v, int w) {'//NL
        text = text// &
            '    char out[16];'//NL
        text = text// &
            '    int len = 0;'//NL
        text = text// &
            '    if (ffc_isnan(v)) {'//NL
        text = text// &
            '        ffc_put_field(x, "NaN", 3, w);'//NL
        text = text// &
            '        return;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    if (ffc_signbit(v)) {'//NL
        text = text// &
            '        out[len++] = ''-'';'//NL
        text = text// &
            '    } else if (x->sign_plus) {'//NL
        text = text// &
            '        out[len++] = ''+'';'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    if (w == 0 || w - len >= 8) {'//NL
        text = text// &
            '        memcpy(out + len, "Infinity", 8);'//NL
        text = text// &
            '        len += 8;'//NL
        text = text// &
            '    } else {'//NL
        text = text// &
            '        memcpy(out + len, "Inf", 3);'//NL
        text = text// &
            '        len += 3;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    ffc_put_field(x, out, len, w);'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            '/* Builds the sign prefix and returns its length. */'//NL
        text = text// &
            'static int ffc_sign(struct ffc_xfer *x, int neg, char *out) {'//NL
        text = text// &
            '    if (neg) {'//NL
        text = text// &
            '        out[0] = ''-'';'//NL
        text = text// &
            '        return 1;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    if (x->sign_plus) {'//NL
        text = text// &
            '        out[0] = ''+'';'//NL
        text = text// &
            '        return 1;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    return 0;'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            '/* Puts digits and a decimal point, dropping an optional leading'//NL
        text = text// &
            ' * zero when the field is one character short. */'//NL
        text = text// &
            'static void ffc_put_number(struct ffc_xfer *x, char *body,'//NL
        text = text// &
            '                           int len, int w) {'//NL
        text = text// &
            '    int k;'//NL
        text = text// &
            '    if (x->dec_comma) {'//NL
        text = text// &
            '        for (k = 0; k < len; k++) {'//NL
        text = text// &
            '            if (body[k] == ''.'') {'//NL
        text = text// &
            '                body[k] = '','';'//NL
        text = text// &
            '            }'//NL
        text = text// &
            '        }'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    if (w > 0 && len > w) {'//NL
        text = text// &
            '        for (k = 0; k + 1 < len; k++) {'//NL
        text = text// &
            '            if (body[k] == ''0'' &&'//NL
        text = text// &
            '                (body[k + 1] == ''.'' || body[k + 1] == '','')) {'//NL
        text = text// &
            '                memmove(body + k, body + k + 1,'//NL
        text = text// &
            '                        (size_t)(len - k - 1));'//NL
        text = text// &
            '                len--;'//NL
        text = text// &
            '                break;'//NL
        text = text// &
            '            }'//NL
        text = text// &
            '            if (body[k] != ''+'' && body[k] != ''-'') {'//NL
        text = text// &
            '                break;'//NL
        text = text// &
            '            }'//NL
        text = text// &
            '        }'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    ffc_put_field(x, body, len, w);'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            'static void ffc_put_f(struct ffc_xfer *x, double v, int w, int d,'//NL
        text = text// &
            '                      int scale) {'//NL
        text = text// &
            '    char tmp[400];'//NL
        text = text// &
            '    char out[420];'//NL
        text = text// &
            '    int neg = ffc_signbit(v) != 0;'//NL
        text = text// &
            '    int len;'//NL
        text = text// &
            '    int k;'//NL
        text = text// &
            '    double a = ffc_fabs(v);'//NL
        text = text// &
            '    if (scale != 0) {'//NL
        text = text// &
            '        a *= ffc_pow10(scale);'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    snprintf(tmp, sizeof tmp, "%.*f", d, a);'//NL
        text = text// &
            '    len = ffc_sign(x, neg, out);'//NL
        text = text// &
            '    for (k = 0; tmp[k] != ''\0'' && len < 410; k++) {'//NL
        text = text// &
            '        out[len++] = tmp[k];'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    if (d == 0) {'//NL
        text = text// &
            '        out[len++] = ''.'';'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    ffc_put_number(x, out, len, w);'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            '/* Mantissa digits and decimal exponent of |v| rounded to nd'//NL
        text = text// &
            ' * significant digits, so that |v| ~ 0.d1d2... * 10**exp. */'//NL
        text = text// &
            'static int ffc_sig_digits(double a, int nd, char *digits) {'//NL
        text = text// &
            '    char tmp[64];'//NL
        text = text// &
            '    int k;'//NL
        text = text// &
            '    int j = 0;'//NL
        text = text// &
            '    if (nd < 1) {'//NL
        text = text// &
            '        nd = 1;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    if (nd > 40) {'//NL
        text = text// &
            '        nd = 40;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    snprintf(tmp, sizeof tmp, "%.*e", nd - 1, a);'//NL
        text = text// &
            '    for (k = 0; tmp[k] != ''e''; k++) {'//NL
        text = text// &
            '        if (tmp[k] != ''.'') {'//NL
        text = text// &
            '            digits[j++] = tmp[k];'//NL
        text = text// &
            '        }'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    digits[j] = ''\0'';'//NL
        text = text// &
            '    if (a == 0.0) {'//NL
        text = text// &
            '        return 0;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    return atoi(tmp + k + 1) + 1;'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            'static void ffc_put_exp_field(struct ffc_xfer *x, char *out,'//NL
        text = text// &
            '                              int len, int exp, int e,'//NL
        text = text// &
            '                              char letter, int w) {'//NL
        text = text// &
            '    char ebuf[16];'//NL
        text = text// &
            '    int ae = exp < 0 ? -exp : exp;'//NL
        text = text// &
            '    int ed = e < 0 ? 2 : e;'//NL
        text = text// &
            '    int k;'//NL
        text = text// &
            '    int fits = 1;'//NL
        text = text// &
            '    snprintf(ebuf, sizeof ebuf, "%d", ae);'//NL
        text = text// &
            '    if ((int)strlen(ebuf) > ed) {'//NL
        text = text// &
            '        if (e < 0 && ae <= 999) {'//NL
        text = text// &
            '            ed = 3;'//NL
        text = text// &
            '            letter = 0;'//NL
        text = text// &
            '        } else {'//NL
        text = text// &
            '            fits = 0;'//NL
        text = text// &
            '        }'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    if (!fits) {'//NL
        text = text// &
            '        ffc_rec_fill(x, ''*'', w > 0 ? w : len + ed + 2);'//NL
        text = text// &
            '        return;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    if (letter) {'//NL
        text = text// &
            '        out[len++] = letter;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    out[len++] = exp < 0 ? ''-'' : ''+'';'//NL
        text = text// &
            '    for (k = (int)strlen(ebuf); k < ed; k++) {'//NL
        text = text// &
            '        out[len++] = ''0'';'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    for (k = 0; ebuf[k] != ''\0''; k++) {'//NL
        text = text// &
            '        out[len++] = ebuf[k];'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    ffc_put_number(x, out, len, w);'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            'static void ffc_put_e(struct ffc_xfer *x, double v, int w, int d,'//NL
        text = text// &
            '                      int e, char letter, int scale) {'//NL
        text = text// &
            '    char digits[64];'//NL
        text = text// &
            '    char out[128];'//NL
        text = text// &
            '    int neg = ffc_signbit(v) != 0;'//NL
        text = text// &
            '    double a = ffc_fabs(v);'//NL
        text = text// &
            '    int len;'//NL
        text = text// &
            '    int nd;'//NL
        text = text// &
            '    int exp;'//NL
        text = text// &
            '    int k;'//NL
        text = text// &
            '    int j = 0;'//NL
        text = text// &
            '    if (scale <= -d || scale >= d + 2) {'//NL
        text = text// &
            '        ffc_fmt_fatal("Scale factor out of range in format");'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    nd = scale > 0 ? d + 1 : d + scale;'//NL
        text = text// &
            '    exp = ffc_sig_digits(a, nd, digits);'//NL
        text = text// &
            '    if (a == 0.0) {'//NL
        text = text// &
            '        exp = 0;'//NL
        text = text// &
            '    } else {'//NL
        text = text// &
            '        exp -= scale;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    len = ffc_sign(x, neg, out);'//NL
        text = text// &
            '    if (scale > 0) {'//NL
        text = text// &
            '        for (k = 0; k < scale; k++) {'//NL
        text = text// &
            '            out[len++] = digits[j++];'//NL
        text = text// &
            '        }'//NL
        text = text// &
            '        out[len++] = ''.'';'//NL
        text = text// &
            '        while (digits[j] != ''\0'') {'//NL
        text = text// &
            '            out[len++] = digits[j++];'//NL
        text = text// &
            '        }'//NL
        text = text// &
            '    } else {'//NL
        text = text// &
            '        out[len++] = ''0'';'//NL
        text = text// &
            '        out[len++] = ''.'';'//NL
        text = text// &
            '        for (k = 0; k < -scale; k++) {'//NL
        text = text// &
            '            out[len++] = ''0'';'//NL
        text = text// &
            '        }'//NL
        text = text// &
            '        while (digits[j] != ''\0'' && d + scale > 0) {'//NL
        text = text// &
            '            out[len++] = digits[j++];'//NL
        text = text// &
            '        }'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    ffc_put_exp_field(x, out, len, exp, e, letter, w);'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            'static void ffc_put_es(struct ffc_xfer *x, double v, int w, int d,'//NL
        text = text// &
            '                       int e) {'//NL
        text = text// &
            '    char digits[64];'//NL
        text = text// &
            '    char out[128];'//NL
        text = text// &
            '    int neg = ffc_signbit(v) != 0;'//NL
        text = text// &
            '    int len;'//NL
        text = text// &
            '    int exp;'//NL
        text = text// &
            '    int j = 1;'//NL
        text = text// &
            '    exp = ffc_sig_digits(ffc_fabs(v), d + 1, digits) - 1;'//NL
        text = text// &
            '    if (v == 0.0) {'//NL
        text = text// &
            '        exp = 0;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    len = ffc_sign(x, neg, out);'//NL
        text = text// &
            '    out[len++] = digits[0];'//NL
        text = text// &
            '    out[len++] = ''.'';'//NL
        text = text// &
            '    while (digits[j] != ''\0'') {'//NL
        text = text// &
            '        out[len++] = digits[j++];'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    ffc_put_exp_field(x, out, len, exp, e, ''E'', w);'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            'static void ffc_put_en(struct ffc_xfer *x, double v, int w, int d,'//NL
        text = text// &
            '                       int e) {'//NL
        text = text// &
            '    char digits[64];'//NL
        text = text// &
            '    char out[128];'//NL
        text = text// &
            '    int neg = ffc_signbit(v) != 0;'//NL
        text = text// &
            '    double a = ffc_fabs(v);'//NL
        text = text// &
            '    int len;'//NL
        text = text// &
            '    int exp;'//NL
        text = text// &
            '    int lead;'//NL
        text = text// &
            '    int j = 0;'//NL
        text = text// &
            '    int k;'//NL
        text = text// &
            '    exp = ffc_sig_digits(a, d + 3, digits) - 1;'//NL
        text = text// &
            '    if (a == 0.0) {'//NL
        text = text// &
            '        exp = 0;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    lead = ((exp % 3) + 3) % 3 + 1;'//NL
        text = text// &
            '    if (ffc_sig_digits(a, lead + d, digits) - 1 != exp &&'//NL
        text = text// &
            '        a != 0.0) {'//NL
        text = text// &
            '        exp++;'//NL
        text = text// &
            '        lead = ((exp % 3) + 3) % 3 + 1;'//NL
        text = text// &
            '        ffc_sig_digits(a, lead + d, digits);'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    len = ffc_sign(x, neg, out);'//NL
        text = text// &
            '    for (k = 0; k < lead; k++) {'//NL
        text = text// &
            '        out[len++] = digits[j] != ''\0'' ? digits[j++] : ''0'';'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    out[len++] = ''.'';'//NL
        text = text// &
            '    while (digits[j] != ''\0'') {'//NL
        text = text// &
            '        out[len++] = digits[j++];'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    ffc_put_exp_field(x, out, len, exp - lead + 1, e, ''E'', w);'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            '/* Gw.d for a real value (13.7.5.2.3): F editing with n trailing'//NL
        text = text// &
            ' * blanks when the value rounded to d digits lies in'//NL
        text = text// &
            ' * [0.1, 10**d), E editing otherwise. */'//NL
        text = text// &
            'static void ffc_put_g(struct ffc_xfer *x, double v, int w, int d,'//NL
        text = text// &
            '                      int e) {'//NL
        text = text// &
            '    char digits[64];'//NL
        text = text// &
            '    int n = e < 0 ? 4 : e + 2;'//NL
        text = text// &
            '    int exp;'//NL
        text = text// &
            '    int width = w;'//NL
        text = text// &
            '    if (d < 0) {'//NL
        text = text// &
            '        d = w == 0 ? 9 : 0;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    if (v == 0.0) {'//NL
        text = text// &
            '        exp = 1;'//NL
        text = text// &
            '    } else {'//NL
        text = text// &
            '        exp = ffc_sig_digits(ffc_fabs(v), d, digits);'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    if (exp >= 0 && exp <= d) {'//NL
        text = text// &
            '        int fw = w == 0 ? 0 : w - n;'//NL
        text = text// &
            '        int fd = d - exp;'//NL
        text = text// &
            '        if (v == 0.0) {'//NL
        text = text// &
            '            fd = d - 1;'//NL
        text = text// &
            '        }'//NL
        text = text// &
            '        ffc_put_f(x, v, fw, fd, 0);'//NL
        text = text// &
            '        if (w > 0) {'//NL
        text = text// &
            '            ffc_rec_fill(x, '' '', n);'//NL
        text = text// &
            '        }'//NL
        text = text// &
            '        return;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    (void)width;'//NL
        text = text// &
            '    ffc_put_e(x, v, w, d, e, ''E'', x->scale);'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            'static void ffc_put_real(struct ffc_xfer *x, struct ffc_fnode *n,'//NL
        text = text// &
            '                         double v, int kind) {'//NL
        text = text// &
            '    int w = n->w;'//NL
        text = text// &
            '    if (ffc_isnan(v) || ffc_isinf(v)) {'//NL
        text = text// &
            '        ffc_put_special(x, v, w);'//NL
        text = text// &
            '        return;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    switch (n->kind) {'//NL
        text = text// &
            '    case FFC_FK_F:'//NL
        text = text// &
            '        ffc_put_f(x, v, w, n->d, x->scale);'//NL
        text = text// &
            '        break;'//NL
        text = text// &
            '    case FFC_FK_E:'//NL
        text = text// &
            '        ffc_put_e(x, v, w, n->d, n->e, ''E'', x->scale);'//NL
        text = text// &
            '        break;'//NL
        text = text// &
            '    case FFC_FK_D:'//NL
        text = text// &
            '        ffc_put_e(x, v, w, n->d, -1, ''D'', x->scale);'//NL
        text = text// &
            '        break;'//NL
        text = text// &
            '    case FFC_FK_ES:'//NL
        text = text// &
            '        ffc_put_es(x, v, w, n->d, n->e);'//NL
        text = text// &
            '        break;'//NL
        text = text// &
            '    case FFC_FK_EN:'//NL
        text = text// &
            '        ffc_put_en(x, v, w, n->d, n->e);'//NL
        text = text// &
            '        break;'//NL
        text = text// &
            '    case FFC_FK_G:'//NL
        text = text// &
            '        if (w == 0) {'//NL
        text = text// &
            '            ffc_put_g(x, v, 0, kind == 8 ? 17 : 9, -1);'//NL
        text = text// &
            '        } else {'//NL
        text = text// &
            '            ffc_put_g(x, v, w, n->d, n->e);'//NL
        text = text// &
            '        }'//NL
        text = text// &
            '        break;'//NL
        text = text// &
            '    default:'//NL
        text = text// &
            '        ffc_fmt_type_error(x, n->kind == FFC_FK_L ? "LOGICAL"'//NL
        text = text// &
            '                           : n->kind == FFC_FK_A ? "CHARACTER"'//NL
        text = text// &
            '                           : "INTEGER", "REAL");'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            '/* List-directed output (F2018 13.10.4) in gfortran''s layout:'//NL
        text = text// &
            ' * a blank starts each record and separates items, except'//NL
        text = text// &
            ' * between two character items. Integers are right-justified'//NL
        text = text// &
            ' * in 4, 6, 11 or 20 columns by kind, and reals take 9 or 17'//NL
        text = text// &
            ' * significant digits under G editing with a 1P exponent form,'//NL
        text = text// &
            ' * in 16 or 25 columns. */'//NL
        text = text// &
            'static void ffc_lo_sep(struct ffc_xfer *x, int is_char) {'//NL
        text = text// &
            '    if (x->item == 1 || !(is_char && x->lo_char)) {'//NL
        text = text// &
            '        ffc_rec_put(x, " ", 1);'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    x->lo_char = is_char;'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            'static void ffc_lo_int(struct ffc_xfer *x, long long v,'//NL
        text = text// &
            '                       int kind) {'//NL
        text = text// &
            '    char buf[32];'//NL
        text = text// &
            '    int w = kind == 1 ? 4 : kind == 2 ? 6 : kind == 8 ? 20 : 11;'//NL
        text = text// &
            '    int n = snprintf(buf, sizeof buf, "%lld", v);'//NL
        text = text// &
            '    ffc_lo_sep(x, 0);'//NL
        text = text// &
            '    ffc_put_field(x, buf, n, w);'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            'static void ffc_lo_real(struct ffc_xfer *x, double v,'//NL
        text = text// &
            '                        int kind) {'//NL
        text = text// &
            '    int d = kind == 8 ? 17 : 9;'//NL
        text = text// &
            '    int w = kind == 8 ? 25 : 16;'//NL
        text = text// &
            '    int e = kind == 8 ? 3 : 2;'//NL
        text = text// &
            '    char digits[64];'//NL
        text = text// &
            '    int exp;'//NL
        text = text// &
            '    ffc_lo_sep(x, 0);'//NL
        text = text// &
            '    if (ffc_isnan(v) || ffc_isinf(v)) {'//NL
        text = text// &
            '        ffc_put_special(x, v, w);'//NL
        text = text// &
            '        return;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    exp = v == 0.0 ? 1 : ffc_sig_digits(ffc_fabs(v), d, digits);'//NL
        text = text// &
            '    if (exp >= 0 && exp <= d) {'//NL
        text = text// &
            '        ffc_put_g(x, v, w, d, e);'//NL
        text = text// &
            '    } else {'//NL
        text = text// &
            '        ffc_put_e(x, v, w, d - 1, e, ''E'', 1);'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            'void _ffc_fmt_int(long long v, int kind) {'//NL
        text = text// &
            '    struct ffc_xfer *x = ffc_xfer_top();'//NL
        text = text// &
            '    struct ffc_fnode *n;'//NL
        text = text// &
            '    x->item++;'//NL
        text = text// &
            '    if (x->list) {'//NL
        text = text// &
            '        ffc_lo_int(x, v, kind);'//NL
        text = text// &
            '        return;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    n = ffc_fmt_advance(x, 0);'//NL
        text = text// &
            '    switch (n->kind) {'//NL
        text = text// &
            '    case FFC_FK_I:'//NL
        text = text// &
            '    case FFC_FK_B:'//NL
        text = text// &
            '    case FFC_FK_O:'//NL
        text = text// &
            '    case FFC_FK_Z:'//NL
        text = text// &
            '        ffc_put_int(x, n, v, 8 * kind);'//NL
        text = text// &
            '        break;'//NL
        text = text// &
            '    case FFC_FK_G: {'//NL
        text = text// &
            '        struct ffc_fnode in = *n;'//NL
        text = text// &
            '        in.kind = FFC_FK_I;'//NL
        text = text// &
            '        in.d = -1;'//NL
        text = text// &
            '        ffc_put_int(x, &in, v, 8 * kind);'//NL
        text = text// &
            '        break;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    default:'//NL
        text = text// &
            '        ffc_fmt_type_error(x, n->kind == FFC_FK_L ? "LOGICAL"'//NL
        text = text// &
            '                           : n->kind == FFC_FK_A ? "CHARACTER"'//NL
        text = text// &
            '                           : "REAL", "INTEGER");'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            'void _ffc_fmt_real(double v, int kind) {'//NL
        text = text// &
            '    struct ffc_xfer *x = ffc_xfer_top();'//NL
        text = text// &
            '    struct ffc_fnode *n;'//NL
        text = text// &
            '    x->item++;'//NL
        text = text// &
            '    if (x->list) {'//NL
        text = text// &
            '        ffc_lo_real(x, v, kind);'//NL
        text = text// &
            '        return;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    n = ffc_fmt_advance(x, 0);'//NL
        text = text// &
            '    if (n->kind == FFC_FK_B || n->kind == FFC_FK_O ||'//NL
        text = text// &
            '        n->kind == FFC_FK_Z) {'//NL
        text = text// &
            '        long long bits;'//NL
        text = text// &
            '        if (kind == 4) {'//NL
        text = text// &
            '            float f = (float)v;'//NL
        text = text// &
            '            int i;'//NL
        text = text// &
            '            memcpy(&i, &f, sizeof i);'//NL
        text = text// &
            '            bits = (unsigned int)i;'//NL
        text = text// &
            '        } else {'//NL
        text = text// &
            '            memcpy(&bits, &v, sizeof bits);'//NL
        text = text// &
            '        }'//NL
        text = text// &
            '        ffc_put_int(x, n, bits, 8 * kind);'//NL
        text = text// &
            '        return;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    ffc_put_real(x, n, v, kind);'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            'void _ffc_fmt_complex(double re, double im, int kind) {'//NL
        text = text// &
            '    _ffc_fmt_real(re, kind);'//NL
        text = text// &
            '    _ffc_fmt_real(im, kind);'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            'void _ffc_fmt_logical(int v) {'//NL
        text = text// &
            '    struct ffc_xfer *x = ffc_xfer_top();'//NL
        text = text// &
            '    struct ffc_fnode *n;'//NL
        text = text// &
            '    int w;'//NL
        text = text// &
            '    x->item++;'//NL
        text = text// &
            '    if (x->list) {'//NL
        text = text// &
            '        ffc_lo_sep(x, 0);'//NL
        text = text// &
            '        ffc_rec_put(x, v ? "T" : "F", 1);'//NL
        text = text// &
            '        return;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    n = ffc_fmt_advance(x, 0);'//NL
        text = text// &
            '    if (n->kind != FFC_FK_L && n->kind != FFC_FK_G) {'//NL
        text = text// &
            '        ffc_fmt_type_error(x, n->kind == FFC_FK_A ? "CHARACTER"'//NL
        text = text// &
            '                           : n->kind == FFC_FK_I ? "INTEGER"'//NL
        text = text// &
            '                           : "REAL", "LOGICAL");'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    w = n->w <= 0 ? 1 : n->w;'//NL
        text = text// &
            '    ffc_rec_fill(x, '' '', w - 1);'//NL
        text = text// &
            '    ffc_rec_put(x, v ? "T" : "F", 1);'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            'void _ffc_fmt_char(const char *s, long long len) {'//NL
        text = text// &
            '    struct ffc_xfer *x = ffc_xfer_top();'//NL
        text = text// &
            '    struct ffc_fnode *n;'//NL
        text = text// &
            '    long long w;'//NL
        text = text// &
            '    x->item++;'//NL
        text = text// &
            '    if (x->list) {'//NL
        text = text// &
            '        ffc_lo_sep(x, 1);'//NL
        text = text// &
            '        ffc_rec_put(x, s, len);'//NL
        text = text// &
            '        return;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    n = ffc_fmt_advance(x, 0);'//NL
        text = text// &
            '    if (n->kind != FFC_FK_A && n->kind != FFC_FK_G) {'//NL
        text = text// &
            '        ffc_fmt_type_error(x, n->kind == FFC_FK_L ? "LOGICAL"'//NL
        text = text// &
            '                           : n->kind == FFC_FK_I ? "INTEGER"'//NL
        text = text// &
            '                           : "REAL", "CHARACTER");'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    w = n->w <= 0 ? len : n->w;'//NL
        text = text// &
            '    if (w > len) {'//NL
        text = text// &
            '        ffc_rec_fill(x, '' '', w - len);'//NL
        text = text// &
            '        ffc_rec_put(x, s, len);'//NL
        text = text// &
            '    } else {'//NL
        text = text// &
            '        ffc_rec_put(x, s, w);'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            '/* ---- Bit model intrinsics -------------------------------- */'//NL
        text = text//NL
        text = text// &
            '/* POPCNT, POPPAR, LEADZ, TRAILZ, SHIFTL, SHIFTR, SHIFTA, MASKL'//NL
        text = text// &
            ' * and MASKR (F2018 16.3, 16.9) of an integer of `bits` bits'//NL
        text = text// &
            ' * that i holds sign-extended. Op codes follow that order from'//NL
        text = text// &
            ' * 0. The result is sign-extended from `bits` again, so it is'//NL
        text = text// &
            ' * the Fortran value of that kind. Shifts by `bits` or more'//NL
        text = text// &
            ' * are defined here although the standard forbids them, the'//NL
        text = text// &
            ' * same way gfortran folds them. */'//NL
        text = text// &
            'long long _ffc_bits(int op, long long i, long long n, int bits) {'//NL
        text = text// &
            '    unsigned long long width ='//NL
        text = text// &
            '        bits >= 64 ? ~0ull : (1ull << bits) - 1ull;'//NL
        text = text// &
            '    unsigned long long u = (unsigned long long)i & width;'//NL
        text = text// &
            '    unsigned long long r;'//NL
        text = text//NL
        text = text// &
            '    switch (op) {'//NL
        text = text// &
            '    case 0:'//NL
        text = text// &
            '        return __builtin_popcountll(u);'//NL
        text = text// &
            '    case 1:'//NL
        text = text// &
            '        return __builtin_popcountll(u) & 1;'//NL
        text = text// &
            '    case 2:'//NL
        text = text// &
            '        return u ? __builtin_clzll(u) - (64 - bits) : bits;'//NL
        text = text// &
            '    case 3:'//NL
        text = text// &
            '        return u ? __builtin_ctzll(u) : bits;'//NL
        text = text// &
            '    case 4:'//NL
        text = text// &
            '        r = n >= bits ? 0ull : u << n;'//NL
        text = text// &
            '        break;'//NL
        text = text// &
            '    case 5:'//NL
        text = text// &
            '        r = n >= bits ? 0ull : u >> n;'//NL
        text = text// &
            '        break;'//NL
        text = text// &
            '    case 6:'//NL
        text = text// &
            '        r = (unsigned long long)(i >> (n < bits ? n : bits - 1));'//NL
        text = text// &
            '        break;'//NL
        text = text// &
            '    case 7:'//NL
        text = text// &
            '        r = i <= 0 ? 0ull : (width << (bits - i)) & width;'//NL
        text = text// &
            '        break;'//NL
        text = text// &
            '    default:'//NL
        text = text// &
            '        r = i >= bits ? width : (1ull << i) - 1ull;'//NL
        text = text// &
            '        break;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    r &= width;'//NL
        text = text// &
            '    if (bits < 64 && (r >> (bits - 1)) & 1ull) {'//NL
        text = text// &
            '        r |= ~width;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    return (long long)r;'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            '/* ---- Formatted and list-directed input transfer ------------ */'//NL
        text = text//NL
        text = text// &
            '/* READ interprets its format, or the list-directed rules of'//NL
        text = text// &
            ' * F2018 13.10.3, at run time on whole records, the input mirror'//NL
        text = text// &
            ' * of the output transfer above. A statement runs as'//NL
        text = text// &
            ' * _ffc_rd_begin*, one _ffc_rd_<type> call per input item and'//NL
        text = text// &
            ' * _ffc_rd_end, which returns the IOSTAT= value. After the first'//NL
        text = text// &
            ' * error or end-of-file condition the remaining items are left'//NL
        text = text// &
            ' * unchanged. Records shorter than a field are blank padded,'//NL
        text = text// &
            ' * which is PAD=''YES''. */'//NL
        text = text//NL
        text = text//NL
        text = text// &
            'static void ffc_rd_fail(struct ffc_xfer *x, int status) {'//NL
        text = text// &
            '    if (x->status == 0) {'//NL
        text = text// &
            '        x->status = status;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            '/* A value that does not convert, with gfortran''s message for'//NL
        text = text// &
            ' * IOMSG= and for the error stop. what is "integer", "real",'//NL
        text = text// &
            ' * "logical" or "complex". */'//NL
        text = text// &
            'static void ffc_rd_bad(struct ffc_xfer *x, const char *what) {'//NL
        text = text// &
            '    if (x->status != 0) {'//NL
        text = text// &
            '        return;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    x->status = FFC_IOSTAT_READ_VALUE;'//NL
        text = text// &
            '    if (!x->list) {'//NL
        text = text// &
            '        snprintf(ffc_read_msg, sizeof ffc_read_msg,'//NL
        text = text// &
            '                 "Bad value during %s read",'//NL
        text = text// &
            '                 what[0] == ''r'' ? "floating point" : what);'//NL
        text = text// &
            '    } else if (what[0] == ''i'') {'//NL
        text = text// &
            '        snprintf(ffc_read_msg, sizeof ffc_read_msg,'//NL
        text = text// &
            '                 "Bad integer for item %d in list input",'//NL
        text = text// &
            '                 x->item);'//NL
        text = text// &
            '    } else {'//NL
        text = text// &
            '        snprintf(ffc_read_msg, sizeof ffc_read_msg,'//NL
        text = text// &
            '                 "Bad %s%s in item %d of list input", what,'//NL
        text = text// &
            '                 what[0] == ''r'' ? " number" : " value", x->item);'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            '/* Loads the next record into x->rec, or sets end of file. */'//NL
        text = text// &
            'static void ffc_rd_record(struct ffc_xfer *x) {'//NL
        text = text// &
            '    x->rlen = 0;'//NL
        text = text// &
            '    x->rpos = 0;'//NL
        text = text// &
            '    if (x->status != 0) {'//NL
        text = text// &
            '        return;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    if (x->ibuf != NULL) {'//NL
        text = text// &
            '        if (x->irec >= x->nrec) {'//NL
        text = text// &
            '            ffc_rd_fail(x, FFC_IOSTAT_END);'//NL
        text = text// &
            '            return;'//NL
        text = text// &
            '        }'//NL
        text = text// &
            '        ffc_rec_reserve(x, x->ilen);'//NL
        text = text// &
            '        memcpy(x->rec, x->ibuf + x->irec * x->ilen,'//NL
        text = text// &
            '               (size_t)x->ilen);'//NL
        text = text// &
            '        x->rlen = x->ilen;'//NL
        text = text// &
            '        x->irec++;'//NL
        text = text// &
            '        return;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    if (x->fp == NULL) {'//NL
        text = text// &
            '        ffc_rd_fail(x, FFC_IOSTAT_NOUNIT);'//NL
        text = text// &
            '        return;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    for (;;) {'//NL
        text = text// &
            '        int c = getc(x->fp);'//NL
        text = text// &
            '        if (c == EOF) {'//NL
        text = text// &
            '            if (x->rlen == 0) {'//NL
        text = text// &
            '                ffc_rd_fail(x, FFC_IOSTAT_END);'//NL
        text = text// &
            '            }'//NL
        text = text// &
            '            return;'//NL
        text = text// &
            '        }'//NL
        text = text// &
            '        if (c == ''\n'') {'//NL
        text = text// &
            '            if (x->rlen > 0 && x->rec[x->rlen - 1] == ''\r'') {'//NL
        text = text// &
            '                x->rlen--;'//NL
        text = text// &
            '            }'//NL
        text = text// &
            '            return;'//NL
        text = text// &
            '        }'//NL
        text = text// &
            '        ffc_rec_reserve(x, x->rlen + 1);'//NL
        text = text// &
            '        x->rec[x->rlen++] = (char)c;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            'static struct ffc_xfer *ffc_rd_push(const char *fmt,'//NL
        text = text// &
            '                                    long long fmt_len,'//NL
        text = text// &
            '                                    int handles) {'//NL
        text = text// &
            '    struct ffc_xfer *x = ffc_xfer_push();'//NL
        text = text// &
            '    ffc_xfer_start(x, fmt, fmt_len);'//NL
        text = text// &
            '    x->input = 1;'//NL
        text = text// &
            '    x->handles = handles;'//NL
        text = text// &
            '    x->ld_slash = 0;'//NL
        text = text// &
            '    x->ld_repeat = 0;'//NL
        text = text// &
            '    x->ld_rep_null = 0;'//NL
        text = text// &
            '    x->ld_rep_quoted = 0;'//NL
        text = text// &
            '    x->tlen = 0;'//NL
        text = text// &
            '    return x;'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            '/* Begins a READ from an external unit. A NULL format, or a'//NL
        text = text// &
            ' * negative length, selects list-directed input. handles is'//NL
        text = text// &
            ' * nonzero when the statement has IOSTAT=, END= or ERR=, and'//NL
        text = text// &
            ' * otherwise an error or end of file stops the program. */'//NL
        text = text// &
            'void _ffc_rd_begin(int unit, const char *fmt, long long fmt_len,'//NL
        text = text// &
            '                   int handles) {'//NL
        text = text// &
            '    struct ffc_xfer *x = ffc_rd_push(fmt, fmt_len, handles);'//NL
        text = text// &
            '    x->unit = unit;'//NL
        text = text// &
            '    x->ibuf = NULL;'//NL
        text = text// &
            '    x->fp = _ffc_unit_file_read(unit);'//NL
        text = text// &
            '    ffc_rd_record(x);'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            '/* Begins a READ from an internal file of nrec records of reclen'//NL
        text = text// &
            ' * characters each. */'//NL
        text = text// &
            'void _ffc_rd_begin_internal(const char *buf, long long reclen,'//NL
        text = text// &
            '                            long long nrec, const char *fmt,'//NL
        text = text// &
            '                            long long fmt_len, int handles) {'//NL
        text = text// &
            '    struct ffc_xfer *x = ffc_rd_push(fmt, fmt_len, handles);'//NL
        text = text// &
            '    x->unit = -1;'//NL
        text = text// &
            '    x->fp = NULL;'//NL
        text = text// &
            '    x->ibuf = (char *)buf;'//NL
        text = text// &
            '    x->ilen = reclen;'//NL
        text = text// &
            '    x->nrec = nrec;'//NL
        text = text// &
            '    x->irec = 0;'//NL
        text = text// &
            '    ffc_rd_record(x);'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            'int _ffc_rd_end(void) {'//NL
        text = text// &
            '    struct ffc_xfer *x = ffc_xfer_top();'//NL
        text = text// &
            '    int status;'//NL
        text = text// &
            '    if (!x->list && x->status == 0) {'//NL
        text = text// &
            '        ffc_fmt_advance(x, 1);'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    status = x->status;'//NL
        text = text// &
            '    ffc_xfer_depth--;'//NL
        text = text// &
            '    ffc_unit_last_status = status;'//NL
        text = text// &
            '    if (status != 0 && !x->handles) {'//NL
        text = text// &
            '        ffc_fmt_fatal(ffc_iostat_text(status));'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    return status;'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            'static int ffc_rd_char_at(struct ffc_xfer *x, long long i) {'//NL
        text = text// &
            '    return i < x->rlen ? (unsigned char)x->rec[i] : '' '';'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            'static void ffc_tok_put(struct ffc_xfer *x, char c) {'//NL
        text = text// &
            '    if (x->tlen + 1 >= x->tcap) {'//NL
        text = text// &
            '        x->tcap = x->tcap ? 2 * x->tcap : 64;'//NL
        text = text// &
            '        x->tok = realloc(x->tok, (size_t)x->tcap);'//NL
        text = text// &
            '        if (x->tok == NULL) {'//NL
        text = text// &
            '            ffc_fmt_fatal("out of memory");'//NL
        text = text// &
            '        }'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    x->tok[x->tlen++] = c;'//NL
        text = text// &
            '    x->tok[x->tlen] = ''\0'';'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            'static int ffc_blank(char c) {'//NL
        text = text// &
            '    return c == '' '' || c == ''\t'';'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            'static int ffc_ld_is_sep(struct ffc_xfer *x, int c) {'//NL
        text = text// &
            '    return c == '' '' || c == ''\t'' || c == ''/'' ||'//NL
        text = text// &
            '           c == (x->dec_comma ? '';'' : '','');'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            '/* Skips blanks, and records while at their end, up to the next'//NL
        text = text// &
            ' * nonblank character. Returns 0 at end of file. */'//NL
        text = text// &
            'static int ffc_ld_skip_blanks(struct ffc_xfer *x) {'//NL
        text = text// &
            '    for (;;) {'//NL
        text = text// &
            '        while (x->rpos < x->rlen && ffc_blank(x->rec[x->rpos])) {'//NL
        text = text// &
            '            x->rpos++;'//NL
        text = text// &
            '        }'//NL
        text = text// &
            '        if (x->rpos < x->rlen) {'//NL
        text = text// &
            '            return 1;'//NL
        text = text// &
            '        }'//NL
        text = text// &
            '        ffc_rd_record(x);'//NL
        text = text// &
            '        if (x->status != 0) {'//NL
        text = text// &
            '            return 0;'//NL
        text = text// &
            '        }'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            '/* After a value: blanks, then at most one value separator, as'//NL
        text = text// &
            ' * long as it lies in the same record. A slash ends the input'//NL
        text = text// &
            ' * list. */'//NL
        text = text// &
            'static void ffc_ld_after_value(struct ffc_xfer *x) {'//NL
        text = text// &
            '    while (x->rpos < x->rlen && ffc_blank(x->rec[x->rpos])) {'//NL
        text = text// &
            '        x->rpos++;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    if (x->rpos >= x->rlen) {'//NL
        text = text// &
            '        return;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    if (x->rec[x->rpos] == (x->dec_comma ? '';'' : '','')) {'//NL
        text = text// &
            '        x->rpos++;'//NL
        text = text// &
            '    } else if (x->rec[x->rpos] == ''/'') {'//NL
        text = text// &
            '        x->rpos++;'//NL
        text = text// &
            '        x->ld_slash = 1;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            '/* The next list-directed value as text in x->tok. Returns 1 for'//NL
        text = text// &
            ' * a value, 0 for a null value or after a slash, which leave the'//NL
        text = text// &
            ' * item unchanged, and -1 on end of file. quoted is set for a'//NL
        text = text// &
            ' * delimited character constant. */'//NL
        text = text// &
            'static int ffc_ld_value(struct ffc_xfer *x, int *quoted) {'//NL
        text = text// &
            '    int c;'//NL
        text = text// &
            '    long long start;'//NL
        text = text// &
            '    *quoted = x->ld_rep_quoted;'//NL
        text = text// &
            '    if (x->ld_slash) {'//NL
        text = text// &
            '        return 0;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    if (x->ld_repeat > 0) {'//NL
        text = text// &
            '        x->ld_repeat--;'//NL
        text = text// &
            '        return x->ld_rep_null ? 0 : 1;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    *quoted = 0;'//NL
        text = text// &
            '    x->ld_rep_quoted = 0;'//NL
        text = text// &
            '    x->tlen = 0;'//NL
        text = text// &
            '    if (x->tcap > 0) {'//NL
        text = text// &
            '        x->tok[0] = ''\0'';'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    if (!ffc_ld_skip_blanks(x)) {'//NL
        text = text// &
            '        return -1;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    c = (unsigned char)x->rec[x->rpos];'//NL
        text = text// &
            '    if (c == (x->dec_comma ? '';'' : '','')) {'//NL
        text = text// &
            '        x->rpos++;'//NL
        text = text// &
            '        return 0;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    if (c == ''/'') {'//NL
        text = text// &
            '        x->rpos++;'//NL
        text = text// &
            '        x->ld_slash = 1;'//NL
        text = text// &
            '        return 0;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    /* r*c and r* repeat forms. */'//NL
        text = text// &
            '    start = x->rpos;'//NL
        text = text// &
            '    while (x->rpos < x->rlen && x->rec[x->rpos] >= ''0'' &&'//NL
        text = text// &
            '           x->rec[x->rpos] <= ''9'') {'//NL
        text = text// &
            '        x->rpos++;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    if (x->rpos > start && x->rpos < x->rlen &&'//NL
        text = text// &
            '        x->rec[x->rpos] == ''*'') {'//NL
        text = text// &
            '        int r = atoi(x->rec + start);'//NL
        text = text// &
            '        x->rpos++;'//NL
        text = text// &
            '        if (r <= 0) {'//NL
        text = text// &
            '            snprintf(ffc_read_msg, sizeof ffc_read_msg,'//NL
        text = text// &
            '                     "Zero repeat count in item %d of list input",'//NL
        text = text// &
            '                     x->item);'//NL
        text = text// &
            '            ffc_rd_fail(x, FFC_IOSTAT_READ_VALUE);'//NL
        text = text// &
            '            return -1;'//NL
        text = text// &
            '        }'//NL
        text = text// &
            '        if (x->rpos >= x->rlen ||'//NL
        text = text// &
            '            ffc_ld_is_sep(x, x->rec[x->rpos])) {'//NL
        text = text// &
            '            x->ld_repeat = r - 1;'//NL
        text = text// &
            '            x->ld_rep_null = 1;'//NL
        text = text// &
            '            ffc_ld_after_value(x);'//NL
        text = text// &
            '            return 0;'//NL
        text = text// &
            '        }'//NL
        text = text// &
            '        x->ld_repeat = r - 1;'//NL
        text = text// &
            '        x->ld_rep_null = 0;'//NL
        text = text// &
            '    } else {'//NL
        text = text// &
            '        x->rpos = start;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    c = (unsigned char)x->rec[x->rpos];'//NL
        text = text// &
            '    if (c == ''\'''' || c == ''"'') {'//NL
        text = text// &
            '        *quoted = 1;'//NL
        text = text// &
            '        x->ld_rep_quoted = 1;'//NL
        text = text// &
            '        x->rpos++;'//NL
        text = text// &
            '        for (;;) {'//NL
        text = text// &
            '            if (x->rpos >= x->rlen) {'//NL
        text = text// &
            '                ffc_rd_record(x);'//NL
        text = text// &
            '                if (x->status != 0) {'//NL
        text = text// &
            '                    return -1;'//NL
        text = text// &
            '                }'//NL
        text = text// &
            '                continue;'//NL
        text = text// &
            '            }'//NL
        text = text// &
            '            if ((unsigned char)x->rec[x->rpos] == c) {'//NL
        text = text// &
            '                if (x->rpos + 1 < x->rlen &&'//NL
        text = text// &
            '                    (unsigned char)x->rec[x->rpos + 1] == c) {'//NL
        text = text// &
            '                    ffc_tok_put(x, (char)c);'//NL
        text = text// &
            '                    x->rpos += 2;'//NL
        text = text// &
            '                    continue;'//NL
        text = text// &
            '                }'//NL
        text = text// &
            '                x->rpos++;'//NL
        text = text// &
            '                break;'//NL
        text = text// &
            '            }'//NL
        text = text// &
            '            ffc_tok_put(x, x->rec[x->rpos++]);'//NL
        text = text// &
            '        }'//NL
        text = text// &
            '    } else if (c == ''('') {'//NL
        text = text// &
            '        /* A complex constant may break across records after'//NL
        text = text// &
            '         * either part. */'//NL
        text = text// &
            '        for (;;) {'//NL
        text = text// &
            '            if (x->rpos >= x->rlen) {'//NL
        text = text// &
            '                ffc_rd_record(x);'//NL
        text = text// &
            '                if (x->status != 0) {'//NL
        text = text// &
            '                    return -1;'//NL
        text = text// &
            '                }'//NL
        text = text// &
            '                continue;'//NL
        text = text// &
            '            }'//NL
        text = text// &
            '            c = (unsigned char)x->rec[x->rpos++];'//NL
        text = text// &
            '            if (c != '' '' && c != ''\t'') {'//NL
        text = text// &
            '                ffc_tok_put(x, (char)c);'//NL
        text = text// &
            '            }'//NL
        text = text// &
            '            if (c == '')'') {'//NL
        text = text// &
            '                break;'//NL
        text = text// &
            '            }'//NL
        text = text// &
            '        }'//NL
        text = text// &
            '    } else {'//NL
        text = text// &
            '        while (x->rpos < x->rlen &&'//NL
        text = text// &
            '               !ffc_ld_is_sep(x, x->rec[x->rpos])) {'//NL
        text = text// &
            '            ffc_tok_put(x, x->rec[x->rpos++]);'//NL
        text = text// &
            '        }'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    if (x->tlen == 0) {'//NL
        text = text// &
            '        ffc_tok_put(x, ''\0'');'//NL
        text = text// &
            '        x->tlen = 0;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    ffc_ld_after_value(x);'//NL
        text = text// &
            '    return 1;'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            '/* Formatted input field of width w at the record position, blank'//NL
        text = text// &
            ' * padded past the record end. A comma ends the field early, as'//NL
        text = text// &
            ' * in other processors. */'//NL
        text = text// &
            'static void ffc_rd_field(struct ffc_xfer *x, long long w) {'//NL
        text = text// &
            '    long long k;'//NL
        text = text// &
            '    x->tlen = 0;'//NL
        text = text// &
            '    ffc_tok_put(x, ''\0'');'//NL
        text = text// &
            '    x->tlen = 0;'//NL
        text = text// &
            '    if (w == 0) {'//NL
        text = text// &
            '        /* Width 0 is invalid on input, and like other processors'//NL
        text = text// &
            '         * this reads the next blank-delimited field. */'//NL
        text = text// &
            '        while (x->rpos < x->rlen && ffc_blank(x->rec[x->rpos])) {'//NL
        text = text// &
            '            x->rpos++;'//NL
        text = text// &
            '        }'//NL
        text = text// &
            '        w = 0;'//NL
        text = text// &
            '        while (x->rpos + w < x->rlen &&'//NL
        text = text// &
            '               !ffc_ld_is_sep(x, x->rec[x->rpos + w])) {'//NL
        text = text// &
            '            w++;'//NL
        text = text// &
            '        }'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    for (k = 0; k < w; k++) {'//NL
        text = text// &
            '        int c = ffc_rd_char_at(x, x->rpos);'//NL
        text = text// &
            '        x->rpos++;'//NL
        text = text// &
            '        if (c == (x->dec_comma ? '';'' : '','')) {'//NL
        text = text// &
            '            break;'//NL
        text = text// &
            '        }'//NL
        text = text// &
            '        ffc_tok_put(x, (char)c);'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            '/* Removes blanks from a numeric field, or turns embedded and'//NL
        text = text// &
            ' * trailing blanks into zeros under BZ editing. */'//NL
        text = text// &
            'static void ffc_rd_blanks(struct ffc_xfer *x) {'//NL
        text = text// &
            '    long long i, j = 0, first = 0;'//NL
        text = text// &
            '    while (first < x->tlen && x->tok[first] == '' '') {'//NL
        text = text// &
            '        first++;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    for (i = first; i < x->tlen; i++) {'//NL
        text = text// &
            '        if (x->tok[i] == '' '' || x->tok[i] == ''\t'') {'//NL
        text = text// &
            '            if (x->blank_zero) {'//NL
        text = text// &
            '                x->tok[j++] = ''0'';'//NL
        text = text// &
            '            }'//NL
        text = text// &
            '        } else {'//NL
        text = text// &
            '            x->tok[j++] = x->tok[i];'//NL
        text = text// &
            '        }'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    x->tlen = j;'//NL
        text = text// &
            '    x->tok[j] = ''\0'';'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            'static int ffc_parse_int(const char *s, int base,'//NL
        text = text// &
            '                         long long *out) {'//NL
        text = text// &
            '    unsigned long long v = 0;'//NL
        text = text// &
            '    int neg = 0;'//NL
        text = text// &
            '    int digits = 0;'//NL
        text = text// &
            '    if (*s == ''+'' || *s == ''-'') {'//NL
        text = text// &
            '        neg = *s == ''-'';'//NL
        text = text// &
            '        s++;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    for (; *s != ''\0''; s++) {'//NL
        text = text// &
            '        int c = toupper((unsigned char)*s);'//NL
        text = text// &
            '        int dv = c >= ''0'' && c <= ''9'' ? c - ''0'''//NL
        text = text// &
            '               : c >= ''A'' && c <= ''F'' ? c - ''A'' + 10 : 99;'//NL
        text = text// &
            '        if (dv >= base) {'//NL
        text = text// &
            '            return 0;'//NL
        text = text// &
            '        }'//NL
        text = text// &
            '        v = v * (unsigned)base + (unsigned)dv;'//NL
        text = text// &
            '        digits++;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    if (digits == 0) {'//NL
        text = text// &
            '        return 0;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    *out = neg ? -(long long)v : (long long)v;'//NL
        text = text// &
            '    return 1;'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            '/* A real field: an optional exponent letter E, D or Q, or a'//NL
        text = text// &
            ' * signed exponent without letter. Without a decimal point the'//NL
        text = text// &
            ' * last d digits are the fraction, and without an exponent the'//NL
        text = text// &
            ' * scale factor divides the value (F2018 13.7.2.3.2). d < 0 is'//NL
        text = text// &
            ' * list-directed input, where neither applies. */'//NL
        text = text// &
            'static int ffc_parse_real(struct ffc_xfer *x, const char *s,'//NL
        text = text// &
            '                          int d, double *out) {'//NL
        text = text// &
            '    char buf[512];'//NL
        text = text// &
            '    char *end;'//NL
        text = text// &
            '    size_t n = 0;'//NL
        text = text// &
            '    int point = 0, expo = 0, digits = 0;'//NL
        text = text// &
            '    char dp = x->dec_comma ? '','' : ''.'';'//NL
        text = text// &
            '    const char *p = s + (s[0] == ''+'' || s[0] == ''-'');'//NL
        text = text// &
            '    double v;'//NL
        text = text// &
            '    if (strlen(s) + 4 >= sizeof buf) {'//NL
        text = text// &
            '        return 0;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    if (toupper((unsigned char)*p) == ''I'' ||'//NL
        text = text// &
            '        toupper((unsigned char)*p) == ''N'') {'//NL
        text = text// &
            '        v = strtod(s, &end);'//NL
        text = text// &
            '        if (end == s || *end != ''\0'') {'//NL
        text = text// &
            '            return 0;'//NL
        text = text// &
            '        }'//NL
        text = text// &
            '        *out = v;'//NL
        text = text// &
            '        return 1;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    p = s;'//NL
        text = text// &
            '    if (*p == ''+'' || *p == ''-'') {'//NL
        text = text// &
            '        buf[n++] = *p++;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    for (; *p != ''\0''; p++) {'//NL
        text = text// &
            '        char c = (char)toupper((unsigned char)*p);'//NL
        text = text// &
            '        if (c >= ''0'' && c <= ''9'') {'//NL
        text = text// &
            '            buf[n++] = c;'//NL
        text = text// &
            '            digits++;'//NL
        text = text// &
            '        } else if (c == dp && !point && !expo) {'//NL
        text = text// &
            '            buf[n++] = ''.'';'//NL
        text = text// &
            '            point = 1;'//NL
        text = text// &
            '        } else if (expo || digits == 0) {'//NL
        text = text// &
            '            return 0;'//NL
        text = text// &
            '        } else if (c == ''E'' || c == ''D'' || c == ''Q'') {'//NL
        text = text// &
            '            buf[n++] = ''E'';'//NL
        text = text// &
            '            expo = 1;'//NL
        text = text// &
            '            if (p[1] == ''+'' || p[1] == ''-'') {'//NL
        text = text// &
            '                buf[n++] = *++p;'//NL
        text = text// &
            '            }'//NL
        text = text// &
            '        } else if (c == ''+'' || c == ''-'') {'//NL
        text = text// &
            '            buf[n++] = ''E'';'//NL
        text = text// &
            '            buf[n++] = c;'//NL
        text = text// &
            '            expo = 1;'//NL
        text = text// &
            '        } else {'//NL
        text = text// &
            '            return 0;'//NL
        text = text// &
            '        }'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    if (digits == 0 || (expo && (buf[n - 1] < ''0'' ||'//NL
        text = text// &
            '                                 buf[n - 1] > ''9''))) {'//NL
        text = text// &
            '        return 0;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    buf[n] = ''\0'';'//NL
        text = text// &
            '    v = strtod(buf, &end);'//NL
        text = text// &
            '    if (*end != ''\0'') {'//NL
        text = text// &
            '        return 0;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    if (d >= 0) {'//NL
        text = text// &
            '        if (!point && d > 0) {'//NL
        text = text// &
            '            v /= ffc_pow10(d);'//NL
        text = text// &
            '        }'//NL
        text = text// &
            '        if (!expo && x->scale != 0) {'//NL
        text = text// &
            '            v /= ffc_pow10(x->scale);'//NL
        text = text// &
            '        }'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    *out = v;'//NL
        text = text// &
            '    return 1;'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            'static void ffc_store_int(void *p, int kind, long long v) {'//NL
        text = text// &
            '    switch (kind) {'//NL
        text = text// &
            '    case 1: {'//NL
        text = text// &
            '        signed char c = (signed char)v;'//NL
        text = text// &
            '        memcpy(p, &c, 1);'//NL
        text = text// &
            '        break;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    case 2: {'//NL
        text = text// &
            '        short h = (short)v;'//NL
        text = text// &
            '        memcpy(p, &h, 2);'//NL
        text = text// &
            '        break;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    case 8:'//NL
        text = text// &
            '        memcpy(p, &v, 8);'//NL
        text = text// &
            '        break;'//NL
        text = text// &
            '    default: {'//NL
        text = text// &
            '        int i = (int)v;'//NL
        text = text// &
            '        memcpy(p, &i, 4);'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            'static void ffc_store_real(void *p, int kind, double v) {'//NL
        text = text// &
            '    if (kind == 4) {'//NL
        text = text// &
            '        float f = (float)v;'//NL
        text = text// &
            '        memcpy(p, &f, 4);'//NL
        text = text// &
            '    } else {'//NL
        text = text// &
            '        memcpy(p, &v, 8);'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            'static int ffc_parse_logical(const char *s, int *out) {'//NL
        text = text// &
            '    while (*s == '' '') {'//NL
        text = text// &
            '        s++;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    if (*s == ''.'') {'//NL
        text = text// &
            '        s++;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    switch (toupper((unsigned char)*s)) {'//NL
        text = text// &
            '    case ''T'':'//NL
        text = text// &
            '        *out = 1;'//NL
        text = text// &
            '        return 1;'//NL
        text = text// &
            '    case ''F'':'//NL
        text = text// &
            '        *out = 0;'//NL
        text = text// &
            '        return 1;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    return 0;'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            '/* The next data edit descriptor for an input item, or NULL once'//NL
        text = text// &
            ' * the transfer has failed. */'//NL
        text = text// &
            'static struct ffc_fnode *ffc_rd_node(struct ffc_xfer *x) {'//NL
        text = text// &
            '    x->item++;'//NL
        text = text// &
            '    if (x->status != 0) {'//NL
        text = text// &
            '        return NULL;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    return ffc_fmt_advance(x, 0);'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            'static long long ffc_rd_width(struct ffc_fnode *n,'//NL
        text = text// &
            '                              long long dflt) {'//NL
        text = text// &
            '    return n->w >= 0 ? n->w : dflt;'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            'void _ffc_rd_int(void *p, int kind) {'//NL
        text = text// &
            '    struct ffc_xfer *x = ffc_xfer_top();'//NL
        text = text// &
            '    long long v;'//NL
        text = text// &
            '    if (x->list) {'//NL
        text = text// &
            '        int quoted;'//NL
        text = text// &
            '        x->item++;'//NL
        text = text// &
            '        if (x->status != 0 || ffc_ld_value(x, &quoted) != 1) {'//NL
        text = text// &
            '            return;'//NL
        text = text// &
            '        }'//NL
        text = text// &
            '        if (quoted || !ffc_parse_int(x->tok, 10, &v)) {'//NL
        text = text// &
            '            ffc_rd_bad(x, "integer");'//NL
        text = text// &
            '            return;'//NL
        text = text// &
            '        }'//NL
        text = text// &
            '    } else {'//NL
        text = text// &
            '        struct ffc_fnode *n = ffc_rd_node(x);'//NL
        text = text// &
            '        int base = 10;'//NL
        text = text// &
            '        if (n == NULL) {'//NL
        text = text// &
            '            return;'//NL
        text = text// &
            '        }'//NL
        text = text// &
            '        switch (n->kind) {'//NL
        text = text// &
            '        case FFC_FK_B: base = 2; break;'//NL
        text = text// &
            '        case FFC_FK_O: base = 8; break;'//NL
        text = text// &
            '        case FFC_FK_Z: base = 16; break;'//NL
        text = text// &
            '        case FFC_FK_I:'//NL
        text = text// &
            '        case FFC_FK_G:'//NL
        text = text// &
            '            break;'//NL
        text = text// &
            '        default:'//NL
        text = text// &
            '            ffc_fmt_type_error(x, n->kind == FFC_FK_L ? "LOGICAL"'//NL
        text = text// &
            '                               : n->kind == FFC_FK_A ? "CHARACTER"'//NL
        text = text// &
            '                               : "REAL", "INTEGER");'//NL
        text = text// &
            '        }'//NL
        text = text// &
            '        ffc_rd_field(x, ffc_rd_width(n, 1));'//NL
        text = text// &
            '        ffc_rd_blanks(x);'//NL
        text = text// &
            '        if (x->tlen == 0) {'//NL
        text = text// &
            '            v = 0;'//NL
        text = text// &
            '        } else if (!ffc_parse_int(x->tok, base, &v)) {'//NL
        text = text// &
            '            ffc_rd_bad(x, "integer");'//NL
        text = text// &
            '            return;'//NL
        text = text// &
            '        }'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    ffc_store_int(p, kind, v);'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            'void _ffc_rd_real(void *p, int kind) {'//NL
        text = text// &
            '    struct ffc_xfer *x = ffc_xfer_top();'//NL
        text = text// &
            '    double v;'//NL
        text = text// &
            '    if (x->list) {'//NL
        text = text// &
            '        int quoted;'//NL
        text = text// &
            '        x->item++;'//NL
        text = text// &
            '        if (x->status != 0 || ffc_ld_value(x, &quoted) != 1) {'//NL
        text = text// &
            '            return;'//NL
        text = text// &
            '        }'//NL
        text = text// &
            '        if (quoted || !ffc_parse_real(x, x->tok, -1, &v)) {'//NL
        text = text// &
            '            ffc_rd_bad(x, "real");'//NL
        text = text// &
            '            return;'//NL
        text = text// &
            '        }'//NL
        text = text// &
            '    } else {'//NL
        text = text// &
            '        struct ffc_fnode *n = ffc_rd_node(x);'//NL
        text = text// &
            '        if (n == NULL) {'//NL
        text = text// &
            '            return;'//NL
        text = text// &
            '        }'//NL
        text = text// &
            '        switch (n->kind) {'//NL
        text = text// &
            '        case FFC_FK_F: case FFC_FK_E: case FFC_FK_EN:'//NL
        text = text// &
            '        case FFC_FK_ES: case FFC_FK_D: case FFC_FK_G:'//NL
        text = text// &
            '            break;'//NL
        text = text// &
            '        default:'//NL
        text = text// &
            '            ffc_fmt_type_error(x, n->kind == FFC_FK_L ? "LOGICAL"'//NL
        text = text// &
            '                               : n->kind == FFC_FK_A ? "CHARACTER"'//NL
        text = text// &
            '                               : "INTEGER", "REAL");'//NL
        text = text// &
            '        }'//NL
        text = text// &
            '        ffc_rd_field(x, ffc_rd_width(n, 1));'//NL
        text = text// &
            '        ffc_rd_blanks(x);'//NL
        text = text// &
            '        if (x->tlen == 0) {'//NL
        text = text// &
            '            v = 0.0;'//NL
        text = text// &
            '        } else if (!ffc_parse_real(x, x->tok, n->d < 0 ? 0 : n->d,'//NL
        text = text// &
            '                                   &v)) {'//NL
        text = text// &
            '            ffc_rd_bad(x, "real");'//NL
        text = text// &
            '            return;'//NL
        text = text// &
            '        }'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    ffc_store_real(p, kind, v);'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            '/* A complex item: one parenthesized pair in list-directed input,'//NL
        text = text// &
            ' * two real edit descriptors in formatted input. */'//NL
        text = text// &
            'void _ffc_rd_complex(void *p, int kind) {'//NL
        text = text// &
            '    struct ffc_xfer *x = ffc_xfer_top();'//NL
        text = text// &
            '    double re, im;'//NL
        text = text// &
            '    char *comma;'//NL
        text = text// &
            '    int quoted;'//NL
        text = text// &
            '    if (!x->list) {'//NL
        text = text// &
            '        _ffc_rd_real(p, kind);'//NL
        text = text// &
            '        x->item--;'//NL
        text = text// &
            '        _ffc_rd_real((char *)p + kind, kind);'//NL
        text = text// &
            '        return;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    x->item++;'//NL
        text = text// &
            '    if (x->status != 0 || ffc_ld_value(x, &quoted) != 1) {'//NL
        text = text// &
            '        return;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    if (quoted || x->tlen < 5 || x->tok[0] != ''('' ||'//NL
        text = text// &
            '        x->tok[x->tlen - 1] != '')'') {'//NL
        text = text// &
            '        ffc_rd_bad(x, "complex");'//NL
        text = text// &
            '        return;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    x->tok[x->tlen - 1] = ''\0'';'//NL
        text = text// &
            '    comma = strchr(x->tok, x->dec_comma ? '';'' : '','');'//NL
        text = text// &
            '    if (comma == NULL) {'//NL
        text = text// &
            '        ffc_rd_bad(x, "complex");'//NL
        text = text// &
            '        return;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    *comma = ''\0'';'//NL
        text = text// &
            '    if (!ffc_parse_real(x, x->tok + 1, -1, &re) ||'//NL
        text = text// &
            '        !ffc_parse_real(x, comma + 1, -1, &im)) {'//NL
        text = text// &
            '        ffc_rd_bad(x, "complex");'//NL
        text = text// &
            '        return;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    ffc_store_real(p, kind, re);'//NL
        text = text// &
            '    ffc_store_real((char *)p + kind, kind, im);'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            'void _ffc_rd_logical(void *p, int kind) {'//NL
        text = text// &
            '    struct ffc_xfer *x = ffc_xfer_top();'//NL
        text = text// &
            '    int v;'//NL
        text = text// &
            '    if (x->list) {'//NL
        text = text// &
            '        int quoted;'//NL
        text = text// &
            '        x->item++;'//NL
        text = text// &
            '        if (x->status != 0 || ffc_ld_value(x, &quoted) != 1) {'//NL
        text = text// &
            '            return;'//NL
        text = text// &
            '        }'//NL
        text = text// &
            '        if (quoted || !ffc_parse_logical(x->tok, &v)) {'//NL
        text = text// &
            '            ffc_rd_bad(x, "logical");'//NL
        text = text// &
            '            return;'//NL
        text = text// &
            '        }'//NL
        text = text// &
            '    } else {'//NL
        text = text// &
            '        struct ffc_fnode *n = ffc_rd_node(x);'//NL
        text = text// &
            '        if (n == NULL) {'//NL
        text = text// &
            '            return;'//NL
        text = text// &
            '        }'//NL
        text = text// &
            '        if (n->kind != FFC_FK_L && n->kind != FFC_FK_G) {'//NL
        text = text// &
            '            ffc_fmt_type_error(x,'//NL
        text = text// &
            '                               n->kind == FFC_FK_A ? "CHARACTER"'//NL
        text = text// &
            '                               : n->kind == FFC_FK_I ? "INTEGER"'//NL
        text = text// &
            '                               : "REAL", "LOGICAL");'//NL
        text = text// &
            '        }'//NL
        text = text// &
            '        ffc_rd_field(x, ffc_rd_width(n, 1));'//NL
        text = text// &
            '        if (!ffc_parse_logical(x->tok, &v)) {'//NL
        text = text// &
            '            ffc_rd_bad(x, "logical");'//NL
        text = text// &
            '            return;'//NL
        text = text// &
            '        }'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    ffc_store_int(p, kind, v);'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            '/* A character item of length len, blank padded. Under Aw with w'//NL
        text = text// &
            ' * greater than len the rightmost len characters of the field are'//NL
        text = text// &
            ' * kept (F2018 13.7.4). */'//NL
        text = text// &
            'void _ffc_rd_char(char *p, long long len) {'//NL
        text = text// &
            '    struct ffc_xfer *x = ffc_xfer_top();'//NL
        text = text// &
            '    long long w, k, from;'//NL
        text = text// &
            '    if (x->list) {'//NL
        text = text// &
            '        int quoted;'//NL
        text = text// &
            '        x->item++;'//NL
        text = text// &
            '        if (x->status != 0 || ffc_ld_value(x, &quoted) != 1) {'//NL
        text = text// &
            '            return;'//NL
        text = text// &
            '        }'//NL
        text = text// &
            '        for (k = 0; k < len; k++) {'//NL
        text = text// &
            '            p[k] = k < x->tlen ? x->tok[k] : '' '';'//NL
        text = text// &
            '        }'//NL
        text = text// &
            '        return;'//NL
        text = text// &
            '    } else {'//NL
        text = text// &
            '        struct ffc_fnode *n = ffc_rd_node(x);'//NL
        text = text// &
            '        if (n == NULL) {'//NL
        text = text// &
            '            return;'//NL
        text = text// &
            '        }'//NL
        text = text// &
            '        if (n->kind != FFC_FK_A && n->kind != FFC_FK_G) {'//NL
        text = text// &
            '            ffc_fmt_type_error(x, n->kind == FFC_FK_L ? "LOGICAL"'//NL
        text = text// &
            '                               : n->kind == FFC_FK_I ? "INTEGER"'//NL
        text = text// &
            '                               : "REAL", "CHARACTER");'//NL
        text = text// &
            '        }'//NL
        text = text// &
            '        w = n->w > 0 ? n->w : len;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    from = x->rpos;'//NL
        text = text// &
            '    if (w > len) {'//NL
        text = text// &
            '        from += w - len;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    for (k = 0; k < len; k++) {'//NL
        text = text// &
            '        p[k] = k < w ? (char)ffc_rd_char_at(x, from + k) : '' '';'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    x->rpos += w;'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            '/* ---- Real model and Bessel intrinsics -------------------- */'//NL
        text = text//NL
        text = text// &
            '/* FRACTION, SPACING, RRSPACING, NEAREST, SCALE, SET_EXPONENT,'//NL
        text = text// &
            ' * DIM, BESSEL_J0, BESSEL_J1, BESSEL_Y0, BESSEL_Y1, BESSEL_JN'//NL
        text = text// &
            ' * and BESSEL_YN (F2018 16.9) are op codes 0 to 12. y is the'//NL
        text = text// &
            ' * second argument: S of NEAREST, I of SCALE and SET_EXPONENT,'//NL
        text = text// &
            ' * Y of DIM, and the order N of BESSEL_JN and BESSEL_YN, all'//NL
        text = text// &
            ' * passed as reals. p is the number of significand digits and'//NL
        text = text// &
            ' * tiny the smallest normal number of the result kind. The'//NL
        text = text// &
            ' * Bessel functions of real(4) are the real(8) ones rounded,'//NL
        text = text// &
            ' * since the float variants are not POSIX. */'//NL
        text = text// &
            '#include <math.h>'//NL
        text = text// &
            '#include <float.h>'//NL
        text = text//NL
        text = text// &
            'static double ffc_real_model(int op, double x, double y, int p,'//NL
        text = text// &
            '                             double tiny) {'//NL
        text = text// &
            '    int e = 0;'//NL
        text = text// &
            '    double m;'//NL
        text = text//NL
        text = text// &
            '    switch (op) {'//NL
        text = text// &
            '    case 0:'//NL
        text = text// &
            '        return frexp(x, &e);'//NL
        text = text// &
            '    case 1:'//NL
        text = text// &
            '        if (x == 0.0) {'//NL
        text = text// &
            '            return tiny;'//NL
        text = text// &
            '        }'//NL
        text = text// &
            '        frexp(x, &e);'//NL
        text = text// &
            '        m = ldexp(1.0, e - p);'//NL
        text = text// &
            '        return m < tiny ? tiny : m;'//NL
        text = text// &
            '    case 2:'//NL
        text = text// &
            '        if (x == 0.0) {'//NL
        text = text// &
            '            return 0.0;'//NL
        text = text// &
            '        }'//NL
        text = text// &
            '        return ldexp(fabs(frexp(x, &e)), p);'//NL
        text = text// &
            '    case 4:'//NL
        text = text// &
            '        return ldexp(x, (int)y);'//NL
        text = text// &
            '    case 5:'//NL
        text = text// &
            '        if (x == 0.0) {'//NL
        text = text// &
            '            return 0.0;'//NL
        text = text// &
            '        }'//NL
        text = text// &
            '        return ldexp(frexp(x, &e), (int)y);'//NL
        text = text// &
            '    case 6:'//NL
        text = text// &
            '        return x > y ? x - y : 0.0;'//NL
        text = text// &
            '    case 7:'//NL
        text = text// &
            '        return j0(x);'//NL
        text = text// &
            '    case 8:'//NL
        text = text// &
            '        return j1(x);'//NL
        text = text// &
            '    case 9:'//NL
        text = text// &
            '        return y0(x);'//NL
        text = text// &
            '    case 10:'//NL
        text = text// &
            '        return y1(x);'//NL
        text = text// &
            '    case 11:'//NL
        text = text// &
            '        return jn((int)y, x);'//NL
        text = text// &
            '    default:'//NL
        text = text// &
            '        return yn((int)y, x);'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            'double _ffc_real8(int op, double x, double y) {'//NL
        text = text// &
            '    if (op == 3) {'//NL
        text = text// &
            '        return nextafter(x, y > 0.0 ? HUGE_VAL : -HUGE_VAL);'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    return ffc_real_model(op, x, y, DBL_MANT_DIG, DBL_MIN);'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            'float _ffc_real4(int op, float x, float y) {'//NL
        text = text// &
            '    if (op == 3) {'//NL
        text = text// &
            '        return nextafterf(x, y > 0.0f ? HUGE_VALF : -HUGE_VALF);'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    return (float)ffc_real_model(op, x, y, FLT_MANT_DIG, FLT_MIN);'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            '/* EXPONENT (16.9.75) of a real of either kind, 0 for zero. */'//NL
        text = text// &
            'int _ffc_exponent(double x) {'//NL
        text = text// &
            '    int e = 0;'//NL
        text = text//NL
        text = text// &
            '    if (x != 0.0) {'//NL
        text = text// &
            '        frexp(x, &e);'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    return e;'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            '/* ---- Whole-array transfer items ---------------------------- */'//NL
        text = text//NL
        text = text// &
            '/* An array in an I/O list stands for its elements in array'//NL
        text = text// &
            ' * element order (F2018 9.5.3.2), which for the contiguous'//NL
        text = text// &
            ' * storage passed here is memory order. type is 0 for integer,'//NL
        text = text// &
            ' * 1 real, 2 logical and 3 complex, each element kind bytes, or'//NL
        text = text// &
            ' * twice that for complex. */'//NL
        text = text// &
            'static long long ffc_load_int(const void *p, int kind) {'//NL
        text = text// &
            '    switch (kind) {'//NL
        text = text// &
            '    case 1: {'//NL
        text = text// &
            '        signed char c;'//NL
        text = text// &
            '        memcpy(&c, p, 1);'//NL
        text = text// &
            '        return c;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    case 2: {'//NL
        text = text// &
            '        short h;'//NL
        text = text// &
            '        memcpy(&h, p, 2);'//NL
        text = text// &
            '        return h;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    case 8: {'//NL
        text = text// &
            '        long long v;'//NL
        text = text// &
            '        memcpy(&v, p, 8);'//NL
        text = text// &
            '        return v;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    default: {'//NL
        text = text// &
            '        int i;'//NL
        text = text// &
            '        memcpy(&i, p, 4);'//NL
        text = text// &
            '        return i;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            'static double ffc_load_real(const void *p, int kind) {'//NL
        text = text// &
            '    if (kind == 4) {'//NL
        text = text// &
            '        float f;'//NL
        text = text// &
            '        memcpy(&f, p, 4);'//NL
        text = text// &
            '        return f;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    {'//NL
        text = text// &
            '        double d;'//NL
        text = text// &
            '        memcpy(&d, p, 8);'//NL
        text = text// &
            '        return d;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            'void _ffc_fmt_array(const void *p, long long n, int type,'//NL
        text = text// &
            '                    int kind) {'//NL
        text = text// &
            '    const char *b = p;'//NL
        text = text// &
            '    long long i;'//NL
        text = text// &
            '    for (i = 0; i < n; i++) {'//NL
        text = text// &
            '        const char *e = b + i * kind * (type == 3 ? 2 : 1);'//NL
        text = text// &
            '        switch (type) {'//NL
        text = text// &
            '        case 0:'//NL
        text = text// &
            '            _ffc_fmt_int(ffc_load_int(e, kind), kind);'//NL
        text = text// &
            '            break;'//NL
        text = text// &
            '        case 1:'//NL
        text = text// &
            '            _ffc_fmt_real(ffc_load_real(e, kind), kind);'//NL
        text = text// &
            '            break;'//NL
        text = text// &
            '        case 2:'//NL
        text = text// &
            '            _ffc_fmt_logical(ffc_load_int(e, kind) != 0);'//NL
        text = text// &
            '            break;'//NL
        text = text// &
            '        default:'//NL
        text = text// &
            '            _ffc_fmt_complex(ffc_load_real(e, kind),'//NL
        text = text// &
            '                             ffc_load_real(e + kind, kind), kind);'//NL
        text = text// &
            '        }'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            'void _ffc_fmt_char_array(const char *p, long long n,'//NL
        text = text// &
            '                         long long len) {'//NL
        text = text// &
            '    long long i;'//NL
        text = text// &
            '    for (i = 0; i < n; i++) {'//NL
        text = text// &
            '        _ffc_fmt_char(p + i * len, len);'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            'void _ffc_rd_array(void *p, long long n, int type, int kind) {'//NL
        text = text// &
            '    char *b = p;'//NL
        text = text// &
            '    long long i;'//NL
        text = text// &
            '    for (i = 0; i < n; i++) {'//NL
        text = text// &
            '        switch (type) {'//NL
        text = text// &
            '        case 0:'//NL
        text = text// &
            '            _ffc_rd_int(b + i * kind, kind);'//NL
        text = text// &
            '            break;'//NL
        text = text// &
            '        case 1:'//NL
        text = text// &
            '            _ffc_rd_real(b + i * kind, kind);'//NL
        text = text// &
            '            break;'//NL
        text = text// &
            '        case 2:'//NL
        text = text// &
            '            _ffc_rd_logical(b + i * kind, kind);'//NL
        text = text// &
            '            break;'//NL
        text = text// &
            '        default:'//NL
        text = text// &
            '            _ffc_rd_complex(b + 2 * i * kind, kind);'//NL
        text = text// &
            '        }'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            'void _ffc_rd_char_array(char *p, long long n, long long len) {'//NL
        text = text// &
            '    long long i;'//NL
        text = text// &
            '    for (i = 0; i < n; i++) {'//NL
        text = text// &
            '        _ffc_rd_char(p + i * len, len);'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            '/* ---- DATE_AND_TIME --------------------------------------- */'//NL
        text = text//NL
        text = text// &
            '/* DATE_AND_TIME (16.9.59) reads the clock once, in'//NL
        text = text// &
            ' * _ffc_dat_snapshot, so that DATE, TIME, ZONE and VALUES of'//NL
        text = text// &
            ' * one call describe the same instant. _ffc_dat_text fills a'//NL
        text = text// &
            ' * character variable of length len with DATE (which 0),'//NL
        text = text// &
            ' * TIME (1) or ZONE (2), blank-padded or truncated, and'//NL
        text = text// &
            ' * _ffc_dat_values the eight VALUES elements. */'//NL
        text = text// &
            '#include <time.h>'//NL
        text = text//NL
        text = text// &
            'static struct tm ffc_dat_tm;'//NL
        text = text// &
            'static int ffc_dat_ms;'//NL
        text = text// &
            'static int ffc_dat_zone_minutes;'//NL
        text = text//NL
        text = text// &
            'void _ffc_dat_snapshot(void) {'//NL
        text = text// &
            '    struct timespec now;'//NL
        text = text// &
            '    struct tm utc;'//NL
        text = text// &
            '    time_t local_as_utc;'//NL
        text = text//NL
        text = text// &
            '    clock_gettime(CLOCK_REALTIME, &now);'//NL
        text = text// &
            '    localtime_r(&now.tv_sec, &ffc_dat_tm);'//NL
        text = text// &
            '    gmtime_r(&now.tv_sec, &utc);'//NL
        text = text// &
            '    utc.tm_isdst = ffc_dat_tm.tm_isdst;'//NL
        text = text// &
            '    local_as_utc = mktime(&utc);'//NL
        text = text// &
            '    ffc_dat_zone_minutes ='//NL
        text = text// &
            '        (int)(difftime(now.tv_sec, local_as_utc) / 60.0);'//NL
        text = text// &
            '    ffc_dat_ms = (int)(now.tv_nsec / 1000000L);'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            'void _ffc_dat_text(int which, char *dest, long long len) {'//NL
        text = text// &
            '    char text[40];'//NL
        text = text// &
            '    int zone = ffc_dat_zone_minutes;'//NL
        text = text// &
            '    long long i, n;'//NL
        text = text//NL
        text = text// &
            '    if (which == 0) {'//NL
        text = text// &
            '        snprintf(text, sizeof text, "%04d%02d%02d",'//NL
        text = text// &
            '                 ffc_dat_tm.tm_year + 1900, ffc_dat_tm.tm_mon + 1,'//NL
        text = text// &
            '                 ffc_dat_tm.tm_mday);'//NL
        text = text// &
            '    } else if (which == 1) {'//NL
        text = text// &
            '        snprintf(text, sizeof text, "%02d%02d%02d.%03d",'//NL
        text = text// &
            '                 ffc_dat_tm.tm_hour, ffc_dat_tm.tm_min,'//NL
        text = text// &
            '                 ffc_dat_tm.tm_sec, ffc_dat_ms);'//NL
        text = text// &
            '    } else {'//NL
        text = text// &
            '        snprintf(text, sizeof text, "%c%02d%02d",'//NL
        text = text// &
            '                 zone < 0 ? ''-'' : ''+'', abs(zone) / 60,'//NL
        text = text// &
            '                 abs(zone) % 60);'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    n = (long long)strlen(text);'//NL
        text = text// &
            '    for (i = 0; i < len; i++) {'//NL
        text = text// &
            '        dest[i] = i < n ? text[i] : '' '';'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            'void _ffc_dat_values(int *values) {'//NL
        text = text// &
            '    values[0] = ffc_dat_tm.tm_year + 1900;'//NL
        text = text// &
            '    values[1] = ffc_dat_tm.tm_mon + 1;'//NL
        text = text// &
            '    values[2] = ffc_dat_tm.tm_mday;'//NL
        text = text// &
            '    values[3] = ffc_dat_zone_minutes;'//NL
        text = text// &
            '    values[4] = ffc_dat_tm.tm_hour;'//NL
        text = text// &
            '    values[5] = ffc_dat_tm.tm_min;'//NL
        text = text// &
            '    values[6] = ffc_dat_tm.tm_sec;'//NL
        text = text// &
            '    values[7] = ffc_dat_ms;'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            '/* ---- Unformatted transfer ---------------------------------- */'//NL
        text = text//NL
        text = text// &
            '/* An unformatted READ or WRITE moves the internal representation'//NL
        text = text// &
            ' * of its items (F2018 12.3.3, 12.6.4.5.3). On a sequential unit'//NL
        text = text// &
            ' * each statement is one record framed by 4-byte length markers'//NL
        text = text// &
            ' * before and after its data, the layout gfortran writes. ACCESS='//NL
        text = text// &
            ' * ''STREAM'' has no framing. A statement runs as _ffc_uf_begin,'//NL
        text = text// &
            ' * one _ffc_uf_item per item and _ffc_uf_end. */'//NL
        text = text//NL
        text = text// &
            '#define FFC_IOSTAT_SHORT_RECORD 5016'//NL
        text = text// &
            '#define FFC_UF_DEPTH 8'//NL
        text = text//NL
        text = text// &
            'struct ffc_uf {'//NL
        text = text// &
            '    FILE *fp;'//NL
        text = text// &
            '    int write;'//NL
        text = text// &
            '    int stream;'//NL
        text = text// &
            '    int handles;'//NL
        text = text// &
            '    int status;'//NL
        text = text// &
            '    char *buf;'//NL
        text = text// &
            '    long long len;'//NL
        text = text// &
            '    long long cap;'//NL
        text = text// &
            '    long long pos;'//NL
        text = text// &
            '};'//NL
        text = text//NL
        text = text// &
            'static struct ffc_uf ffc_ufs[FFC_UF_DEPTH];'//NL
        text = text// &
            'static int ffc_uf_depth = 0;'//NL
        text = text//NL
        text = text// &
            '/* ACCESS=''STREAM'' from OPEN. */'//NL
        text = text// &
            'void _ffc_unit_set_stream(int unit) {'//NL
        text = text// &
            '    if (ffc_unit_valid(unit)) {'//NL
        text = text// &
            '        ffc_units[unit].stream = 1;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            'static struct ffc_uf *ffc_uf_top(void) {'//NL
        text = text// &
            '    if (ffc_uf_depth <= 0) {'//NL
        text = text// &
            '        ffc_fmt_fatal("unformatted transfer item outside I/O");'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    return &ffc_ufs[ffc_uf_depth - 1];'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            'static void ffc_uf_reserve(struct ffc_uf *u, long long n) {'//NL
        text = text// &
            '    if (n <= u->cap) {'//NL
        text = text// &
            '        return;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    while (u->cap < n) {'//NL
        text = text// &
            '        u->cap = u->cap ? 2 * u->cap : 256;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    u->buf = realloc(u->buf, (size_t)u->cap);'//NL
        text = text// &
            '    if (u->buf == NULL) {'//NL
        text = text// &
            '        ffc_fmt_fatal("out of memory");'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            'static void ffc_uf_fail(struct ffc_uf *u, int status) {'//NL
        text = text// &
            '    if (u->status == 0) {'//NL
        text = text// &
            '        u->status = status;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            '/* Reads one framed record of a sequential unit into u->buf. */'//NL
        text = text// &
            'static void ffc_uf_read_record(struct ffc_uf *u) {'//NL
        text = text// &
            '    int head, tail;'//NL
        text = text// &
            '    if (fread(&head, sizeof head, 1, u->fp) != 1) {'//NL
        text = text// &
            '        ffc_uf_fail(u, FFC_IOSTAT_END);'//NL
        text = text// &
            '        return;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    if (head < 0) {'//NL
        text = text// &
            '        ffc_uf_fail(u, FFC_IOSTAT_SHORT_RECORD);'//NL
        text = text// &
            '        return;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    ffc_uf_reserve(u, head);'//NL
        text = text// &
            '    if ((long long)fread(u->buf, 1, (size_t)head, u->fp) !='//NL
        text = text// &
            '            head ||'//NL
        text = text// &
            '        fread(&tail, sizeof tail, 1, u->fp) != 1 ||'//NL
        text = text// &
            '        tail != head) {'//NL
        text = text// &
            '        ffc_uf_fail(u, FFC_IOSTAT_SHORT_RECORD);'//NL
        text = text// &
            '        return;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    u->len = head;'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            'void _ffc_uf_begin(int unit, int write, int handles) {'//NL
        text = text// &
            '    struct ffc_uf *u;'//NL
        text = text// &
            '    if (ffc_uf_depth >= FFC_UF_DEPTH) {'//NL
        text = text// &
            '        ffc_fmt_fatal("unformatted transfers nested too deeply");'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    u = &ffc_ufs[ffc_uf_depth++];'//NL
        text = text// &
            '    u->write = write;'//NL
        text = text// &
            '    u->handles = handles;'//NL
        text = text// &
            '    u->status = 0;'//NL
        text = text// &
            '    u->len = 0;'//NL
        text = text// &
            '    u->pos = 0;'//NL
        text = text// &
            '    u->fp = write ? _ffc_unit_file(unit)'//NL
        text = text// &
            '                  : _ffc_unit_file_read(unit);'//NL
        text = text// &
            '    u->stream = ffc_unit_valid(unit) && ffc_units[unit].stream;'//NL
        text = text// &
            '    if (u->fp == NULL) {'//NL
        text = text// &
            '        ffc_uf_fail(u, ffc_unit_last_status'//NL
        text = text// &
            '                           ? ffc_unit_last_status'//NL
        text = text// &
            '                           : FFC_IOSTAT_NOUNIT);'//NL
        text = text// &
            '        return;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    if (!write && !u->stream) {'//NL
        text = text// &
            '        ffc_uf_read_record(u);'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            '/* n bytes at p: appended to the record on output, taken from it'//NL
        text = text// &
            ' * on input. */'//NL
        text = text// &
            'void _ffc_uf_item(void *p, long long n) {'//NL
        text = text// &
            '    struct ffc_uf *u = ffc_uf_top();'//NL
        text = text// &
            '    if (u->status != 0 || n <= 0) {'//NL
        text = text// &
            '        return;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    if (u->write) {'//NL
        text = text// &
            '        if (u->stream) {'//NL
        text = text// &
            '            if ((long long)fwrite(p, 1, (size_t)n, u->fp) != n) {'//NL
        text = text// &
            '                ffc_uf_fail(u, FFC_IOSTAT_WRITE);'//NL
        text = text// &
            '            }'//NL
        text = text// &
            '            return;'//NL
        text = text// &
            '        }'//NL
        text = text// &
            '        ffc_uf_reserve(u, u->len + n);'//NL
        text = text// &
            '        memcpy(u->buf + u->len, p, (size_t)n);'//NL
        text = text// &
            '        u->len += n;'//NL
        text = text// &
            '        return;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    if (u->stream) {'//NL
        text = text// &
            '        if ((long long)fread(p, 1, (size_t)n, u->fp) != n) {'//NL
        text = text// &
            '            ffc_uf_fail(u, FFC_IOSTAT_END);'//NL
        text = text// &
            '        }'//NL
        text = text// &
            '        return;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    if (u->pos + n > u->len) {'//NL
        text = text// &
            '        ffc_uf_fail(u, FFC_IOSTAT_SHORT_RECORD);'//NL
        text = text// &
            '        return;'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    memcpy(p, u->buf + u->pos, (size_t)n);'//NL
        text = text// &
            '    u->pos += n;'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            'int _ffc_uf_end(void) {'//NL
        text = text// &
            '    struct ffc_uf *u = ffc_uf_top();'//NL
        text = text// &
            '    int status;'//NL
        text = text// &
            '    if (u->write && !u->stream && u->status == 0) {'//NL
        text = text// &
            '        int marker = (int)u->len;'//NL
        text = text// &
            '        if (fwrite(&marker, sizeof marker, 1, u->fp) != 1 ||'//NL
        text = text// &
            '            (long long)fwrite(u->buf, 1, (size_t)u->len, u->fp) !='//NL
        text = text// &
            '                u->len ||'//NL
        text = text// &
            '            fwrite(&marker, sizeof marker, 1, u->fp) != 1) {'//NL
        text = text// &
            '            ffc_uf_fail(u, FFC_IOSTAT_WRITE);'//NL
        text = text// &
            '        }'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    status = u->status;'//NL
        text = text// &
            '    ffc_uf_depth--;'//NL
        text = text// &
            '    ffc_unit_last_status = status;'//NL
        text = text// &
            '    if (status != 0 && !u->handles) {'//NL
        text = text// &
            '        ffc_fmt_fatal(ffc_iostat_text(status));'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '    return status;'//NL
        text = text// &
            '}'//NL
        text = text//NL
        text = text// &
            '/* ---- IEEE_ARITHMETIC inquiries --------------------------- */'//NL
        text = text//NL
        text = text// &
            '/* IEEE_IS_FINITE, IEEE_IS_NEGATIVE, IEEE_IS_NORMAL,'//NL
        text = text// &
            ' * IEEE_SIGNBIT and IEEE_UNORDERED (F2018 17.11) are op codes'//NL
        text = text// &
            ' * 0 to 4. A real(4) argument (kind 4) arrives widened to'//NL
        text = text// &
            ' * double and is classified as a float again, so that its'//NL
        text = text// &
            ' * subnormals stay subnormal. IEEE_IS_NEGATIVE is false for'//NL
        text = text// &
            ' * NaN and true for -0.0. */'//NL
        text = text// &
            'int _ffc_ieee_test(int op, double x, double y, int kind) {'//NL
        text = text// &
            '    int cls = kind == 4 ? fpclassify((float)x) : fpclassify(x);'//NL
        text = text//NL
        text = text// &
            '    switch (op) {'//NL
        text = text// &
            '    case 0:'//NL
        text = text// &
            '        return cls != FP_NAN && cls != FP_INFINITE;'//NL
        text = text// &
            '    case 1:'//NL
        text = text// &
            '        return cls != FP_NAN && signbit(x) != 0;'//NL
        text = text// &
            '    case 2:'//NL
        text = text// &
            '        return cls == FP_NORMAL || cls == FP_ZERO;'//NL
        text = text// &
            '    case 3:'//NL
        text = text// &
            '        return signbit(x) != 0;'//NL
        text = text// &
            '    default:'//NL
        text = text// &
            '        return isnan(x) || isnan(y);'//NL
        text = text// &
            '    }'//NL
        text = text// &
            '}'//NL
    end subroutine ffc_runtime_source_text

end module ffc_runtime_source
