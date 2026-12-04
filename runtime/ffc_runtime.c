/* The runtime states the language level and the feature set it
 * needs, before any include, instead of inheriting whatever the
 * invoking driver happens to default to.
 *
 * Three drivers compile this file: the system C compiler that
 * links every emitted executable, clang in
 * runtime/CMakeLists.txt, and any packager's. random() and
 * srandom() are POSIX, not ISO C, so without this a strict
 * driver reaches them only through an implicit declaration: a
 * warning on a lenient toolchain, a hard error on a strict one
 * or on a C23 default. Declaring the macro makes every driver
 * agree. */
#define _XOPEN_SOURCE 700

/* ffc runtime support library.
 *
 * Single source of truth for the ffc runtime. Two consumers
 * read this file:
 *
 *   - src/ffc_runtime_source.f90 embeds it verbatim in the
 *     compiler, and ffc links it into every executable it
 *     emits (issue #565). Regenerate that module with
 *     scripts/generate_runtime_source.sh after every edit;
 *     test_runtime_link_compiler checks the two agree.
 *   - runtime/CMakeLists.txt packages it into the
 *     backend-qualified LIRIC runtime archives (#374), used
 *     by sessions that resolve runtime calls without a
 *     system linker.
 *
 * Every entry point defined here must also be listed in
 * ffc_runtime_link's FFC_RUNTIME_SYMBOLS, and documented in
 * docs/RUNTIME_ABI.md. Lines stay at or below 66 columns so
 * the generated Fortran embedding fits in 88.
 */

/* Returns 42. The sole purpose is to give a consumer a
 * cheap, unambiguous end-to-end check that the runtime it
 * linked is really present and callable. */
int _ffc_runtime_probe(void) {
    return 42;
}

/* ---- File units (issue #396) ----------------------------- */

/* The runtime owns file-unit state: which units are connected,
 * the FILE* behind each, and the status of the last operation.
 * Before #396 the compiler emitted one stack slot per unit inside
 * the function that opened it, so unit state was scoped to a
 * lowered function and keyed by a compile-time constant. Here it
 * is per process and keyed by the unit number the program
 * computes at run time, which is what Fortran describes.
 *
 * Status codes are stable and are the values IOSTAT= reports:
 *
 *   0                  success
 *   FFC_IOSTAT_BADUNIT unit number outside the supported range
 *   FFC_IOSTAT_NOUNIT  operation on an unconnected unit
 *   FFC_IOSTAT_INUSE   OPEN on an already connected unit
 *   FFC_IOSTAT_OPEN    the file could not be opened
 *   FFC_IOSTAT_NOSPACE no free unit left for NEWUNIT
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include <errno.h>
#include <sys/stat.h>

#define FFC_PATH_MAX 4096
#define FFC_UNIT_MIN 0
#define FFC_UNIT_MAX 2048
#define FFC_NEWUNIT_FIRST 1000

#define FFC_IOSTAT_BADUNIT 5001
#define FFC_IOSTAT_NOUNIT 5002
#define FFC_IOSTAT_INUSE 5003
#define FFC_IOSTAT_OPEN 5004
#define FFC_IOSTAT_NOSPACE 5005
#define FFC_IOSTAT_BADSTATUS 5007

struct ffc_unit {
    FILE *fp;
    int connected;
    int sign_plus;
    int stream;
    char path[FFC_PATH_MAX];
};

static struct ffc_unit ffc_units[FFC_UNIT_MAX + 1];
static int ffc_unit_last_status = 0;

static int ffc_unit_valid(int unit) {
    return unit >= FFC_UNIT_MIN && unit <= FFC_UNIT_MAX;
}

/* Compare a Fortran STATUS= value case-insensitively and ignore
 * fixed-length trailing blanks. */
static int ffc_streq(const char *a, const char *b) {
    int i = 0;
    if (a == NULL || b == NULL) {
        return 0;
    }
    while (a[i] != '\0' && b[i] != '\0' &&
           tolower((unsigned char)a[i]) ==
           tolower((unsigned char)b[i])) {
        i++;
    }
    if (b[i] == '\0') {
        while (a[i] == ' ') {
            i++;
        }
        return a[i] == '\0';
    }
    return a[i] == '\0' && b[i] == '\0';
}

/* Units the process starts with: 5 is standard input, 6 standard
 * output, and 0 standard error. */
static int ffc_unit_standard(int unit) {
    return unit == 0 || unit == 5 || unit == 6;
}

static int ffc_unit_fail(int status) {
    ffc_unit_last_status = status;
    return status;
}

/* Status of the most recent unit operation. */
int _ffc_unit_status(void) {
    return ffc_unit_last_status;
}

/* Lowest free unit at or above FFC_NEWUNIT_FIRST, which is above
 * anything a program is expected to name explicitly. Returns -1
 * on exhaustion, so a caller can store it and let the operation
 * that follows fail on a bad unit number. */
int _ffc_unit_newunit(void) {
    int unit;
    for (unit = FFC_NEWUNIT_FIRST; unit <= FFC_UNIT_MAX; unit++) {
        if (!ffc_units[unit].connected) {
            ffc_unit_last_status = 0;
            return unit;
        }
    }
    ffc_unit_fail(FFC_IOSTAT_NOSPACE);
    return -1;
}

/* Opens the file for a Fortran STATUS= value. Units are readable
 * and writable, so every mode is an update mode: a unit can be
 * written, rewound, and read back. STATUS='UNKNOWN' and an absent
 * STATUS keep an existing file's contents and create the file
 * otherwise, which is what gfortran does; that is why it probes
 * "r+" before falling back to "w+" rather than truncating. */
static FILE *ffc_unit_fopen(const char *path,
                            const char *status) {
    FILE *fp;
    if (ffc_streq(status, "old")) {
        return fopen(path, "r+");
    }
    if (ffc_streq(status, "new") ||
        ffc_streq(status, "replace")) {
        return fopen(path, "w+");
    }
    fp = fopen(path, "r+");
    if (fp != NULL) {
        return fp;
    }
    /* STATUS='UNKNOWN' on an existing file must not be replaced
     * just because the update probe failed: a file that exists
     * but rejects "r+" (permissions, ACL) would be truncated by
     * an unconditional "w+". Create only when the probe says the
     * file is genuinely absent, which is the same invariant
     * _ffc_unit_file_mode holds for fort.<N>. */
    if (errno != ENOENT) {
        return NULL;
    }
    return fopen(path, "w+");
}

/* Connects unit to path with the given Fortran STATUS= value. A
 * null or empty path, or STATUS='SCRATCH', connects a temporary
 * file that disappears when the unit is closed.
 *
 * Connecting a unit that is already connected is an error rather
 * than a silent reconnection, so a leaked unit surfaces where it
 * happens. */
int _ffc_unit_open(int unit, const char *path,
                   int path_len, const char *status) {
    FILE *fp;
    char name[FFC_PATH_MAX];
    int n;
    if (!ffc_unit_valid(unit)) {
        return ffc_unit_fail(FFC_IOSTAT_BADUNIT);
    }
    if (ffc_units[unit].connected) {
        return ffc_unit_fail(FFC_IOSTAT_INUSE);
    }
    /* FILE= carries the whole declared width of a Fortran
     * character value, so trailing blanks are padding and never
     * part of the file name. */
    n = path == NULL ? 0 : path_len;
    if (n < 0) {
        n = 0;
    }
    if (n > (int)sizeof(name) - 1) {
        n = (int)sizeof(name) - 1;
    }
    while (n > 0 &&
           (path[n - 1] == ' ' || path[n - 1] == '\0')) {
        n--;
    }
    if (n > 0) {
        memcpy(name, path, (size_t)n);
    }
    name[n] = '\0';
    /* OPEN on a preconnected unit without FILE= reconfigures
     * that connection rather than replacing it, so unit 6 keeps
     * writing to standard output. */
    if (n == 0 && ffc_unit_standard(unit)) {
        ffc_unit_last_status = 0;
        return 0;
    }
    if (n == 0 || ffc_streq(status, "scratch")) {
        fp = tmpfile();
    } else {
        fp = ffc_unit_fopen(name, status);
    }
    if (fp == NULL) {
        return ffc_unit_fail(FFC_IOSTAT_OPEN);
    }
    ffc_units[unit].fp = fp;
    ffc_units[unit].connected = 1;
    ffc_units[unit].sign_plus = 0;
    ffc_units[unit].stream = 0;
    if (n > 0) {
        memcpy(ffc_units[unit].path, name, (size_t)n + 1);
    } else {
        ffc_units[unit].path[0] = '\0';
    }
    ffc_unit_last_status = 0;
    return 0;
}

/* Whether the unit is currently connected. */
int _ffc_unit_is_open(int unit) {
    if (!ffc_unit_valid(unit)) {
        return 0;
    }
    return ffc_units[unit].connected ? 1 : 0;
}

/* Connect an unconnected numeric unit to its default file
 * fort.<N>. The mode is the caller's I/O intent, because the
 * default connection is made by the first statement that uses
 * the unit, and that statement decides whether existing bytes
 * survive: gfortran truncates fort.<N> when a WRITE creates it
 * (a 40-byte fort.10 is 3 bytes afterwards) and keeps them
 * when a READ creates it ("world" reads back "world"). Opening
 * every default file "w+" destroyed what a READ came for and
 * then reported an empty file. */
static FILE *ffc_unit_file_mode(int unit, const char *mode) {
    char name[32];
    FILE *fp;
    if (!ffc_unit_valid(unit)) {
        ffc_unit_fail(FFC_IOSTAT_BADUNIT);
        return NULL;
    }
    if (ffc_units[unit].connected) {
        ffc_unit_last_status = 0;
        return ffc_units[unit].fp;
    }
    /* Preconnected units. Fortran connects 5 to standard input
     * and 6 to standard output; gfortran also connects 0 to
     * standard error. They are never opened as fort.<N>, and
     * never closed. */
    if (unit == 5) {
        ffc_unit_last_status = 0;
        return stdin;
    }
    if (unit == 6) {
        ffc_unit_last_status = 0;
        return stdout;
    }
    if (unit == 0) {
        ffc_unit_last_status = 0;
        return stderr;
    }
    snprintf(name, sizeof name, "fort.%d", unit);
    fp = fopen(name, mode);
    if (fp == NULL && mode[0] == 'r' && errno == ENOENT) {
        /* Only a genuine ENOENT may create the file. An
         * unconditional "w+" fallback succeeds on a file that
         * exists but is not readable and truncates it, the
         * destruction this function exists to prevent. And
         * gfortran itself refuses a read-only fort.<N> with
         * "Cannot open file 'fort.10': Permission denied" and
         * exit 2, so EACCES stays an error here rather than
         * being routed around via plain "r". Creating the file
         * empty when it truly is absent lets the read reach
         * end of file, which is what gfortran reports. */
        fp = fopen(name, "w+");
    }
    if (fp == NULL) {
        ffc_unit_fail(FFC_IOSTAT_OPEN);
        return NULL;
    }
    ffc_units[unit].fp = fp;
    ffc_units[unit].connected = 1;
    memcpy(ffc_units[unit].path, name, strlen(name) + 1);
    ffc_unit_last_status = 0;
    return fp;
}

/* Write-intent connection: truncates fort.<N>, as gfortran
 * does when a WRITE makes the default connection. */
FILE *_ffc_unit_file(int unit) {
    return ffc_unit_file_mode(unit, "w+");
}

/* Read-intent connection: never truncates, and creates an
 * absent default file empty so the read sees end of file. */
FILE *_ffc_unit_file_read(int unit) {
    return ffc_unit_file_mode(unit, "r+");
}

/* Repositions the unit to its first record. Connects through the
 * read-intent path: REWIND carries no write of its own, so making
 * the default connection here must never truncate. Routing it
 * through the write-intent _ffc_unit_file destroyed fort.<N> for
 * a program that only ever read it (verified: rewind(10) then
 * read(unit=10,fmt='(a)') left a 0-byte file where the source
 * held "PRESERVE"). */
int _ffc_unit_rewind(int unit) {
    FILE *fp = _ffc_unit_file_read(unit);
    if (fp == NULL) {
        return ffc_unit_last_status;
    }
    rewind(fp);
    ffc_unit_last_status = 0;
    return 0;
}

/* Disconnects the unit. CLOSE on a unit that is not connected is
 * not an error in Fortran, so it reports success and leaves the
 * unit free; only a bad unit number fails. STATUS='DELETE'
 * removes a named file after flushing and closing it. */
int _ffc_unit_close_status(int unit, const char *status) {
    int remove_status;
    if (status != NULL && status[0] != '\0' &&
        (!ffc_streq(status, "keep") &&
         !ffc_streq(status, "delete"))) {
        return ffc_unit_fail(FFC_IOSTAT_BADSTATUS);
    }
    if (!ffc_unit_valid(unit)) {
        return ffc_unit_fail(FFC_IOSTAT_BADUNIT);
    }
    if (ffc_units[unit].connected) {
        fclose(ffc_units[unit].fp);
        ffc_units[unit].fp = NULL;
        ffc_units[unit].connected = 0;
        ffc_units[unit].sign_plus = 0;
        remove_status = 0;
        if (ffc_streq(status, "delete") &&
            ffc_units[unit].path[0] != '\0') {
            remove_status = remove(ffc_units[unit].path);
        }
        ffc_units[unit].path[0] = '\0';
        if (remove_status != 0) {
            return ffc_unit_fail(FFC_IOSTAT_OPEN);
        }
    }
    ffc_unit_last_status = 0;
    return 0;
}

int _ffc_unit_close(int unit) {
    return _ffc_unit_close_status(unit, "keep");
}

/* Returns the byte size of a named file, or -1 when the file
 * cannot be inspected. The compiler maps this to
 * INQUIRE(SIZE=). */
long long _ffc_inquire_file_size(const char *path) {
    struct stat info;
    if (path == NULL || stat(path, &info) != 0 ||
        info.st_size < 0) {
        return -1;
    }
    return (long long) info.st_size;
}

/* Returns the current size of a connected unit without changing
 * its position, or -1 when the unit has no seekable stream. */
long long _ffc_inquire_unit_size(int unit) {
    FILE *fp;
    long current;
    long end;

    if (!ffc_unit_valid(unit) || !ffc_units[unit].connected) {
        return -1;
    }
    fp = ffc_units[unit].fp;
    if (fp == NULL || fflush(fp) != 0) {
        return -1;
    }
    current = ftell(fp);
    if (current < 0 || fseek(fp, 0L, SEEK_END) != 0) {
        return -1;
    }
    end = ftell(fp);
    if (fseek(fp, current, SEEK_SET) != 0 || end < 0) {
        return -1;
    }
    ffc_unit_last_status = 0;
    return (long long) end;
}

/* ---- RANDOM_SEED (issue #588) ---------------------------- */

/* RANDOM_NUMBER draws from glibc's random(), whose state is
 * seeded by srandom(). That state is one integer, so the
 * seed array RANDOM_SEED works with has size 1 and only its
 * first element is read or written. The last seed put is
 * kept here because srandom() offers no way to read it back,
 * and RANDOM_SEED(GET=) must report it. */

static int ffc_random_seed_state = 1;

/* RANDOM_SEED(SIZE=n): the seed array size, always 1. */
int _ffc_random_seed_size(void) {
    return 1;
}

/* RANDOM_SEED(PUT=seed): restart the generator from seed[0],
 * so an identical PUT replays an identical sequence. */
void _ffc_random_seed_put(const int *seed) {
    if (seed == NULL) {
        return;
    }
    ffc_random_seed_state = seed[0];
    srandom((unsigned int) seed[0]);
}

/* RANDOM_SEED(GET=seed): report the current seed. */
void _ffc_random_seed_get(int *seed) {
    if (seed == NULL) {
        return;
    }
    seed[0] = ffc_random_seed_state;
}

/* ---- RANDOM_NUMBER ----------------------------------------- */

/* random() yields 31 bits. A float keeps the top 24 and a
 * double combines 53 bits of two draws, so a draw is exactly
 * representable and lies in [0, 1), never rounding up to 1. */
float _ffc_random_f32(void) {
    return (float) (random() >> 7) * 0x1p-24f;
}

double _ffc_random_f64(void) {
    long long hi = random() >> 4;
    long long lo = random() >> 5;
    return (double) ((hi << 26) | lo) * 0x1p-53;
}

/* RANDOM_NUMBER(harvest) for n contiguous elements. */
void _ffc_random_fill_f32(float *harvest, long long n) {
    for (long long i = 0; i < n; i++) {
        harvest[i] = _ffc_random_f32();
    }
}

void _ffc_random_fill_f64(double *harvest, long long n) {
    for (long long i = 0; i < n; i++) {
        harvest[i] = _ffc_random_f64();
    }
}

/* RANDOM_SEED() with no arguments: reset to the processor's
 * default seed, which is glibc's own initial random() state
 * (srandom(1)). Repeatable across runs, as F2018 permits. */
void _ffc_random_seed_default(void) {
    ffc_random_seed_state = 1;
    srandom(1u);
}

/* ---- Scalar formatted output (issue #423) ----------------- */

/* One entry point per scalar type, so the type tag is resolved at
 * compile time and the call is not variadic: a non-variadic ABI
 * is the same on every target, while a variadic one is not.
 *
 * The compiler supplies the unit, the C conversion descriptor it
 * derived from the Fortran edit descriptor, and the value. The
 * runtime owns the stream lookup, the conversion, and the status.
 * Output bytes are unchanged from the printf calls these replace.
 *
 * Each returns 0 on success, or the unit status when the unit is
 * unusable, or FFC_IOSTAT_WRITE when the conversion fails. */

#define FFC_IOSTAT_WRITE 5006

static int ffc_write_failed(int written) {
    if (written < 0) {
        ffc_unit_last_status = FFC_IOSTAT_WRITE;
        return FFC_IOSTAT_WRITE;
    }
    ffc_unit_last_status = 0;
    return 0;
}

int _ffc_write_i32(int unit, const char *fmt, int value) {
    FILE *fp = _ffc_unit_file(unit);
    if (fp == NULL) {
        return ffc_unit_last_status;
    }
    return ffc_write_failed(fprintf(fp, fmt, value));
}

int _ffc_write_i64(int unit, const char *fmt, long long value) {
    FILE *fp = _ffc_unit_file(unit);
    if (fp == NULL) {
        return ffc_unit_last_status;
    }
    return ffc_write_failed(fprintf(fp, fmt, value));
}

static int ffc_write_repeated(FILE *fp, int ch, int count) {
    while (count-- > 0) {
        if (fputc(ch, fp) == EOF) {
            return -1;
        }
    }
    return 0;
}

/* BOZ descriptors render the integer's storage bit pattern.
 * Narrow negatives must be masked before unsigned conversion;
 * overflow stars depend on the resulting digit count. */
int _ffc_write_boz(int unit, int radix, int width,
                   int minimum, int bits, long long value) {
    static const char digits[] = "0123456789ABCDEF";
    char reversed[64];
    unsigned long long pattern = (unsigned long long) value;
    FILE *fp = _ffc_unit_file(unit);
    int count = 0;
    int field;

    if (fp == NULL) {
        return ffc_unit_last_status;
    }
    if ((radix != 2 && radix != 8 && radix != 16) ||
        (bits != 8 && bits != 16 && bits != 32 && bits != 64) ||
        width < 0 || minimum < 0 ||
        (width > 0 && minimum > width)) {
        return ffc_write_failed(-1);
    }
    if (bits < 64) {
        pattern &= (1ULL << bits) - 1ULL;
    }
    if (pattern != 0 || minimum != 0) {
        do {
            reversed[count++] = digits[pattern % radix];
            pattern /= radix;
        } while (pattern != 0);
    }
    field = count > minimum ? count : minimum;
    if (width > 0 && field > width) {
        int status = ffc_write_repeated(fp, '*', width);
        return ffc_write_failed(status);
    }
    if (width == 0) {
        width = field > 0 ? field : 1;
    }
    if (ffc_write_repeated(fp, ' ', width - field) < 0 ||
        ffc_write_repeated(fp, '0', field - count) < 0) {
        return ffc_write_failed(-1);
    }
    while (count > 0) {
        if (fputc(reversed[--count], fp) == EOF) {
            return ffc_write_failed(-1);
        }
    }
    return ffc_write_failed(0);
}

int _ffc_write_f64(int unit, const char *fmt, double value) {
    FILE *fp = _ffc_unit_file(unit);
    if (fp == NULL) {
        return ffc_unit_last_status;
    }
    return ffc_write_failed(fprintf(fp, fmt, value));
}

int _ffc_write_str(int unit, const char *fmt, const char *value) {
    FILE *fp = _ffc_unit_file(unit);
    if (fp == NULL) {
        return ffc_unit_last_status;
    }
    return ffc_write_failed(fprintf(fp, fmt, value));
}

/* Literal record text: the separating blank and the record
 * terminator carry no value to convert. */
int _ffc_write_text(int unit, const char *text) {
    FILE *fp = _ffc_unit_file(unit);
    if (fp == NULL) {
        return ffc_unit_last_status;
    }
    return ffc_write_failed(fputs(text, fp));
}

/* ---- IOSTAT and IOMSG (issue #427) ------------------------ */

/* Fortran reports I/O status through IOSTAT= and IOMSG=. The
 * classes are fixed by the standard and by what programs test
 * for:
 *
 *   0    success
 *   -1   end of file      (gfortran's IOSTAT_END)
 *   -2   end of record    (gfortran's IOSTAT_EOR)
 *   > 0  an error
 *
 * The runtime already records an internal status per unit
 * operation. These map that to the Fortran class and to the
 * message text, in one place, so every statement reports the
 * same value for the same condition. */

#define FFC_IOSTAT_END (-1)
#define FFC_IOSTAT_EOR (-2)
#define FFC_IOSTAT_READ_VALUE 5010

/* Text of the last conversion error of a READ, which names the
 * item. */
static char ffc_read_msg[96];

/* Fortran status of the most recent I/O operation. Internal
 * codes are already positive error numbers, and the end-of-file
 * and end-of-record classes are stored as themselves, so this
 * is the recorded status unchanged. It exists so lowering has
 * one name to call rather than knowing the mapping. */
int _ffc_iostat(void) {
    return ffc_unit_last_status;
}

/* Records an end-of-file condition, so a READ that hits it
 * reports the same -1 every other statement reports. */
void _ffc_iostat_set_end(void) {
    ffc_unit_last_status = FFC_IOSTAT_END;
}

void _ffc_iostat_clear(void) {
    ffc_unit_last_status = 0;
}

static const char *ffc_iostat_text(int status) {
    switch (status) {
    case 0:
        return "";
    case FFC_IOSTAT_END:
        return "End of file";
    case FFC_IOSTAT_EOR:
        return "End of record";
    case FFC_IOSTAT_BADUNIT:
        return "Unit number is out of range";
    case FFC_IOSTAT_NOUNIT:
        return "Unit is not connected";
    case FFC_IOSTAT_INUSE:
        return "Unit is already connected";
    case FFC_IOSTAT_OPEN:
        return "Cannot open file";
    case FFC_IOSTAT_NOSPACE:
        return "No free unit for NEWUNIT";
    case FFC_IOSTAT_BADSTATUS:
        return "Bad STATUS parameter in CLOSE statement";
    case FFC_IOSTAT_WRITE:
        return "Write failed";
    case FFC_IOSTAT_READ_VALUE:
        return ffc_read_msg;
    case 5016:
        return "I/O past end of record on unformatted file";
    default:
        return "I/O error";
    }
}

/* Fatal unhandled end-of-file on stdin: report and exit 2, as
 * gfortran does. read(*, *) lowers to scanf, which reports
 * exhaustion by returning EOF, and the lowering never keeps the
 * value today, so an exhausted stdin prints an undefined number
 * and exits 0. The caller only emits this when the READ has no
 * end=, err= or iostat=, so a handler is never hijacked. */
void _ffc_stdin_require_data(void) {
    if (!feof(stdin)) {
        return;
    }
    fputs("Fortran runtime error: ", stderr);
    fputs(ffc_iostat_text(FFC_IOSTAT_END), stderr);
    fputc('\n', stderr);
    exit(2);
}

/* IOMSG= for the most recent operation, written with Fortran
 * character assignment semantics: the text is truncated to len
 * and the remainder is blank filled, never NUL terminated.
 *
 * The standard defines IOMSG only when an error or end-of-file
 * condition occurs. After a successful operation this leaves the
 * variable all blanks rather than untouched, so the destination
 * is always defined and a program never reads whatever the
 * buffer happened to hold.
 *
 * Writes exactly len characters and a terminating NUL, so dest
 * must have room for len + 1: the compiler's character values
 * are NUL-terminated buffers of the declared length. */
void _ffc_iomsg(char *dest, int len) {
    const char *text;
    int i;
    if (dest == NULL || len <= 0) {
        return;
    }
    text = ffc_iostat_text(ffc_unit_last_status);
    for (i = 0; i < len && text[i] != '\0'; i++) {
        dest[i] = text[i];
    }
    for (; i < len; i++) {
        dest[i] = ' ';
    }
    dest[len] = '\0';
}

/* ---- Descriptor storage allocation (issue #428) ----------- */

/* Allocatable arrays and deferred-length characters used to
 * reach malloc() and free() directly from emitted code, which
 * meant every size computation, every overflow check, and every
 * ownership decision was open-coded at each site. These helpers
 * own that instead: the compiler still decides shape and type,
 * the runtime decides whether a size is representable, whether
 * a pointer may be released, and what the status is.
 *
 * Sizes arrive as a separate element count and element size, not
 * as a product, so the multiplication that can overflow happens
 * here, once, where it is checked. A count of zero is a valid
 * request: Fortran allows a zero-sized array, and the result is
 * a non-null pointer that can be released exactly like any
 * other.
 *
 * Status codes are stable, and follow the IOSTAT ranges:
 *
 *   0                        success
 *   FFC_ALLOC_NEGATIVE       negative count or element size
 *   FFC_ALLOC_OVERFLOW       count * element size is not
 *                            representable
 *   FFC_ALLOC_NOMEM          the allocator refused
 *   FFC_ALLOC_DOUBLE_FREE    release of a pointer that is not
 *                            live
 *   FFC_ALLOC_BORROWED       release of storage the descriptor
 *                            does not own
 */

#include <stdint.h>
#include <string.h>

#define FFC_ALLOC_NEGATIVE 6001
#define FFC_ALLOC_OVERFLOW 6002
#define FFC_ALLOC_NOMEM 6003
#define FFC_ALLOC_DOUBLE_FREE 6004
#define FFC_ALLOC_BORROWED 6005

static int ffc_alloc_last_status = 0;

/* Live allocations handed out by _ffc_alloc, so releasing a
 * pointer twice is reported instead of corrupting the heap.
 * Open addressing, power-of-two capacity, grown before it is
 * half full. Tombstones are not needed: a removed entry is
 * refilled by rehashing its cluster. */
static void **ffc_live;
static size_t ffc_live_cap;
static size_t ffc_live_count;

static size_t ffc_live_slot(void **table, size_t cap, void *p) {
    size_t mask = cap - 1;
    size_t i = (size_t)((uintptr_t)p >> 4) & mask;
    while (table[i] != NULL && table[i] != p) {
        i = (i + 1) & mask;
    }
    return i;
}

static int ffc_live_grow(void) {
    size_t new_cap = ffc_live_cap ? ffc_live_cap * 2 : 64;
    void **fresh = calloc(new_cap, sizeof(*fresh));
    size_t i;
    if (fresh == NULL) {
        return -1;
    }
    for (i = 0; i < ffc_live_cap; i++) {
        if (ffc_live[i] != NULL) {
            fresh[ffc_live_slot(fresh, new_cap, ffc_live[i])]
                = ffc_live[i];
        }
    }
    free(ffc_live);
    ffc_live = fresh;
    ffc_live_cap = new_cap;
    return 0;
}

static int ffc_live_add(void *p) {
    if (ffc_live_count * 2 + 1 >= ffc_live_cap) {
        if (ffc_live_grow() != 0) {
            return -1;
        }
    }
    ffc_live[ffc_live_slot(ffc_live, ffc_live_cap, p)] = p;
    ffc_live_count++;
    return 0;
}

/* Removes p and rehashes the rest of its cluster, so lookups
 * that probed past p still find their entries. */
static int ffc_live_remove(void *p) {
    size_t i, j, mask;
    if (ffc_live_cap == 0) {
        return 0;
    }
    mask = ffc_live_cap - 1;
    i = ffc_live_slot(ffc_live, ffc_live_cap, p);
    if (ffc_live[i] != p) {
        return 0;
    }
    ffc_live[i] = NULL;
    ffc_live_count--;
    j = (i + 1) & mask;
    while (ffc_live[j] != NULL) {
        void *moved = ffc_live[j];
        ffc_live[j] = NULL;
        ffc_live_count--;
        ffc_live_add(moved);
        j = (j + 1) & mask;
    }
    return 1;
}

/* Status of the most recent allocation operation. */
int _ffc_alloc_status(void) {
    return ffc_alloc_last_status;
}

/* count elements of elem_size bytes each. Returns NULL and sets
 * the status on any rejected request. */
void *_ffc_alloc(long long count, long long elem_size) {
    size_t bytes;
    void *p;
    if (count < 0 || elem_size < 0) {
        ffc_alloc_last_status = FFC_ALLOC_NEGATIVE;
        return NULL;
    }
    if (elem_size != 0 &&
        count > (long long)(SIZE_MAX / 2)
                    / elem_size) {
        ffc_alloc_last_status = FFC_ALLOC_OVERFLOW;
        return NULL;
    }
    bytes = (size_t)(count * elem_size);
    /* A zero-sized array still needs a releasable pointer. */
    p = malloc(bytes != 0 ? bytes : 1);
    if (p == NULL) {
        ffc_alloc_last_status = FFC_ALLOC_NOMEM;
        return NULL;
    }
    if (ffc_live_add(p) != 0) {
        free(p);
        ffc_alloc_last_status = FFC_ALLOC_NOMEM;
        return NULL;
    }
    ffc_alloc_last_status = 0;
    return p;
}

/* Like _ffc_alloc, with the storage zeroed. An allocatable
 * array of a derived element type needs this: every element's
 * inline component descriptors must start null. */
void *_ffc_calloc(long long count, long long elem_size) {
    void *p = _ffc_alloc(count, elem_size);
    if (p == NULL) {
        return NULL;
    }
    if (count > 0 && elem_size > 0) {
        memset(p, 0, (size_t)(count * elem_size));
    }
    return p;
}

/* Resizes an allocation, keeping min(old, new) bytes. old may
 * be NULL, which makes this a plain allocation. On failure the
 * old pointer is still live and unchanged. */
void *_ffc_realloc(void *old, long long count,
                   long long elem_size) {
    size_t bytes;
    void *p;
    if (old == NULL) {
        return _ffc_alloc(count, elem_size);
    }
    if (count < 0 || elem_size < 0) {
        ffc_alloc_last_status = FFC_ALLOC_NEGATIVE;
        return NULL;
    }
    if (elem_size != 0 &&
        count > (long long)(SIZE_MAX / 2)
                    / elem_size) {
        ffc_alloc_last_status = FFC_ALLOC_OVERFLOW;
        return NULL;
    }
    /* Drop the old key before realloc, which may free it: a
     * freed pointer must not be read again, even as a hash
     * key. A failed realloc leaves it valid, so it goes back. */
    if (!ffc_live_remove(old)) {
        ffc_alloc_last_status = FFC_ALLOC_DOUBLE_FREE;
        return NULL;
    }
    bytes = (size_t)(count * elem_size);
    p = realloc(old, bytes != 0 ? bytes : 1);
    if (p == NULL) {
        ffc_live_add(old);
        ffc_alloc_last_status = FFC_ALLOC_NOMEM;
        return NULL;
    }
    if (ffc_live_add(p) != 0) {
        ffc_alloc_last_status = FFC_ALLOC_NOMEM;
        return NULL;
    }
    ffc_alloc_last_status = 0;
    return p;
}

/* Releases storage. owns is the descriptor's ownership flag: a
 * borrowed descriptor, such as a section view or a dummy
 * argument, never frees, and says so rather than doing nothing
 * silently.
 *
 * Releasing a null pointer succeeds, matching Fortran's
 * deallocate of an unallocated variable and free(NULL). */
int _ffc_dealloc(void *p, int owns) {
    if (p == NULL) {
        ffc_alloc_last_status = 0;
        return 0;
    }
    if (!owns) {
        ffc_alloc_last_status = FFC_ALLOC_BORROWED;
        return FFC_ALLOC_BORROWED;
    }
    if (!ffc_live_remove(p)) {
        ffc_alloc_last_status = FFC_ALLOC_DOUBLE_FREE;
        return FFC_ALLOC_DOUBLE_FREE;
    }
    free(p);
    ffc_alloc_last_status = 0;
    return 0;
}

/* ---- Elemental complex math intrinsics -------------------- */

/* op selects SIN, COS, TAN, EXP, LOG, SQRT, SINH, COSH, TANH,
 * ASIN, ACOS, ATAN, ASINH, ACOSH, ATANH (1..15), part selects
 * the real (0) or imaginary (1) component of the result. The
 * C99 functions are the ones gfortran calls, so results agree
 * bit for bit. One component per call keeps the ABI to scalar
 * floating-point arguments and results on every target. */
#include <complex.h>

static double complex ffc_cmath(int op, double complex z) {
    switch (op) {
    case 1: return csin(z);
    case 2: return ccos(z);
    case 3: return ctan(z);
    case 4: return cexp(z);
    case 5: return clog(z);
    case 6: return csqrt(z);
    case 7: return csinh(z);
    case 8: return ccosh(z);
    case 9: return ctanh(z);
    case 10: return casin(z);
    case 11: return cacos(z);
    case 12: return catan(z);
    case 13: return casinh(z);
    case 14: return cacosh(z);
    default: return catanh(z);
    }
}

static float complex ffc_cmathf(int op, float complex z) {
    switch (op) {
    case 1: return csinf(z);
    case 2: return ccosf(z);
    case 3: return ctanf(z);
    case 4: return cexpf(z);
    case 5: return clogf(z);
    case 6: return csqrtf(z);
    case 7: return csinhf(z);
    case 8: return ccoshf(z);
    case 9: return ctanhf(z);
    case 10: return casinf(z);
    case 11: return cacosf(z);
    case 12: return catanf(z);
    case 13: return casinhf(z);
    case 14: return cacoshf(z);
    default: return catanhf(z);
    }
}

double _ffc_cmath8(int op, int part, double re, double im) {
    double complex w = ffc_cmath(op, CMPLX(re, im));
    return part ? cimag(w) : creal(w);
}

float _ffc_cmath4(int op, int part, float re, float im) {
    float complex w = ffc_cmathf(op, CMPLXF(re, im));
    return part ? cimagf(w) : crealf(w);
}

/* ---- Integer exponentiation ------------------------------ */

/* base**e for default integers (F2018 10.1.5.2.2). A negative
 * exponent means 1/(base**|e|) in integer division, so only
 * a base of 1 or -1 yields a nonzero result. Products wrap
 * modulo 2**32 through unsigned arithmetic instead of being
 * undefined, as gfortran's results do. */
int _ffc_ipow_i32(int base, int e) {
    unsigned int result = 1u;
    unsigned int factor = (unsigned int)base;

    if (e < 0) {
        if (base == 1) {
            return 1;
        }
        if (base == -1) {
            return (e % 2 == 0) ? 1 : -1;
        }
        return 0;
    }
    while (e > 0) {
        if (e & 1) {
            result *= factor;
        }
        factor *= factor;
        e >>= 1;
    }
    return (int)result;
}

/* The same for integer(8), with products modulo 2**64. */
long long _ffc_ipow_i64(long long base, long long e) {
    unsigned long long result = 1ull;
    unsigned long long factor = (unsigned long long)base;

    if (e < 0) {
        if (base == 1) {
            return 1;
        }
        if (base == -1) {
            return (e % 2 == 0) ? 1 : -1;
        }
        return 0;
    }
    while (e > 0) {
        if (e & 1) {
            result *= factor;
        }
        factor *= factor;
        e >>= 1;
    }
    return (long long)result;
}

/* ---- Formatted output transfer ----------------------------- */

/* Formatted WRITE and PRINT interpret their format at run time
 * (F2018 13), so a format held in a character variable, a
 * FORMAT statement, array items of run-time size and format
 * reversion all share one implementation. A statement runs as
 * _ffc_fmt_begin*, one call per output item, _ffc_fmt_end.
 * Transfers nest because an output item may call a function
 * that performs its own internal WRITE. */

/* The runtime links without libm, so these stand in for the
 * <math.h> classification and magnitude helpers. */
static int ffc_signbit(double v) {
    unsigned long long bits;
    memcpy(&bits, &v, sizeof bits);
    return (int)(bits >> 63);
}

static int ffc_isnan(double v) {
    return v != v;
}

static int ffc_isinf(double v) {
    return v == v && v - v != v - v;
}

static double ffc_fabs(double v) {
    return ffc_signbit(v) ? -v : v;
}

static double ffc_pow10(int k) {
    double r = 1.0;
    while (k > 0) {
        r *= 10.0;
        k--;
    }
    while (k < 0) {
        r /= 10.0;
        k++;
    }
    return r;
}

enum {
    FFC_FK_END, FFC_FK_GSTART, FFC_FK_GEND, FFC_FK_I,
    FFC_FK_B, FFC_FK_O, FFC_FK_Z, FFC_FK_F, FFC_FK_E,
    FFC_FK_EN, FFC_FK_ES, FFC_FK_D, FFC_FK_G, FFC_FK_L,
    FFC_FK_A, FFC_FK_STR, FFC_FK_X, FFC_FK_T, FFC_FK_TL,
    FFC_FK_TR, FFC_FK_SLASH, FFC_FK_COLON, FFC_FK_S,
    FFC_FK_SP, FFC_FK_SS, FFC_FK_P, FFC_FK_BN, FFC_FK_BZ,
    FFC_FK_DC, FFC_FK_DP
};

struct ffc_fnode {
    int kind;
    int rep;
    int w;
    int d;
    int e;
    int str;
    int len;
};

#define FFC_FMT_DEPTH 16
#define FFC_GROUP_DEPTH 64

struct ffc_xfer {
    FILE *fp;
    char *ibuf;
    long long ilen;
    long long nrec;
    long long irec;
    struct ffc_fnode *nodes;
    int nnodes;
    int cap;
    char *pool;
    int pool_len;
    int pool_cap;
    int pc;
    int rep_left;
    int gpc[FFC_GROUP_DEPTH];
    int gcnt[FFC_GROUP_DEPTH];
    int gdepth;
    int rev;
    int pass_items;
    int item;
    int sign_plus;
    int scale;
    int dec_comma;
    int advance;
    char *rec;
    long long rlen;
    long long rcap;
    long long rpos;
    int input;
    int unit;
    int list;
    int handles;
    int status;
    int blank_zero;
    int ld_slash;
    int ld_repeat;
    int ld_rep_null;
    int ld_rep_quoted;
    int lo_char;
    char *tok;
    long long tlen;
    long long tcap;
};

static struct ffc_xfer ffc_xfers[FFC_FMT_DEPTH];
static int ffc_xfer_depth = 0;

static void ffc_fmt_fatal(const char *what) {
    fflush(stdout);
    fputs("Fortran runtime error: ", stderr);
    fputs(what, stderr);
    fputc('\n', stderr);
    exit(2);
}

static struct ffc_xfer *ffc_xfer_top(void) {
    if (ffc_xfer_depth <= 0) {
        ffc_fmt_fatal("formatted transfer item outside I/O");
    }
    return &ffc_xfers[ffc_xfer_depth - 1];
}

static void ffc_fmt_add(struct ffc_xfer *x, int kind, int rep,
                        int w, int d, int e) {
    struct ffc_fnode *n;
    if (x->nnodes == x->cap) {
        x->cap = x->cap ? 2 * x->cap : 32;
        x->nodes = realloc(x->nodes,
                           (size_t)x->cap * sizeof(*x->nodes));
        if (x->nodes == NULL) {
            ffc_fmt_fatal("out of memory");
        }
    }
    n = &x->nodes[x->nnodes++];
    n->kind = kind;
    n->rep = rep;
    n->w = w;
    n->d = d;
    n->e = e;
    n->str = 0;
    n->len = 0;
}

static void ffc_fmt_pool(struct ffc_xfer *x, char c) {
    if (x->pool_len == x->pool_cap) {
        x->pool_cap = x->pool_cap ? 2 * x->pool_cap : 64;
        x->pool = realloc(x->pool, (size_t)x->pool_cap);
        if (x->pool == NULL) {
            ffc_fmt_fatal("out of memory");
        }
    }
    x->pool[x->pool_len++] = c;
}

struct ffc_fmt_src {
    const char *s;
    long long n;
    long long i;
};

static int ffc_fmt_peek(struct ffc_fmt_src *f) {
    while (f->i < f->n && f->s[f->i] == ' ') {
        f->i++;
    }
    if (f->i >= f->n) {
        return -1;
    }
    return toupper((unsigned char)f->s[f->i]);
}

static int ffc_fmt_int(struct ffc_fmt_src *f) {
    int v = -1;
    while (ffc_fmt_peek(f) >= '0' && ffc_fmt_peek(f) <= '9') {
        if (v < 0) {
            v = 0;
        }
        v = 10 * v + (f->s[f->i] - '0');
        f->i++;
    }
    return v;
}

static void ffc_fmt_bad(const char *why) {
    char msg[128];
    snprintf(msg, sizeof msg, "%s in format", why);
    ffc_fmt_fatal(msg);
}

/* w, w.d and w.dEe of a data edit descriptor. need_w and
 * need_d say which parts the descriptor requires. */
static void ffc_fmt_wde(struct ffc_xfer *x,
                        struct ffc_fmt_src *f, int kind,
                        int rep, int need_w, int need_d,
                        int allow_e) {
    int w = ffc_fmt_int(f);
    int d = -1;
    int e = -1;
    if (w < 0 && need_w) {
        ffc_fmt_bad("Nonnegative width required");
    }
    if (ffc_fmt_peek(f) == '.') {
        f->i++;
        d = ffc_fmt_int(f);
        if (d < 0) {
            ffc_fmt_bad("Nonnegative digit count required");
        }
        if (allow_e && ffc_fmt_peek(f) == 'E') {
            f->i++;
            e = ffc_fmt_int(f);
            if (e <= 0) {
                ffc_fmt_bad("Positive exponent width required");
            }
        }
    } else if (need_d && w != 0) {
        ffc_fmt_bad("Period required");
    }
    ffc_fmt_add(x, kind, rep, w, d, e);
}

static void ffc_fmt_parse_list(struct ffc_xfer *x,
                               struct ffc_fmt_src *f,
                               int depth) {
    for (;;) {
        int c = ffc_fmt_peek(f);
        int rep = -1;
        int neg = 0;
        if (c == ',') {
            f->i++;
            continue;
        }
        if (c < 0) {
            ffc_fmt_bad("Missing closing parenthesis");
        }
        if (c == ')') {
            f->i++;
            return;
        }
        if (c == '-' || c == '+') {
            neg = c == '-';
            f->i++;
            rep = ffc_fmt_int(f);
            if (rep < 0 || ffc_fmt_peek(f) != 'P') {
                ffc_fmt_bad("Expected P edit descriptor");
            }
        } else if (c == '*') {
            f->i++;
            if (ffc_fmt_peek(f) != '(') {
                ffc_fmt_bad("Expected '(' after '*'");
            }
            rep = -2;
        } else {
            rep = ffc_fmt_int(f);
        }
        c = ffc_fmt_peek(f);
        if (c < 0) {
            ffc_fmt_bad("Missing closing parenthesis");
        }
        f->i++;
        if (c == '(') {
            int start = x->nnodes;
            if (depth + 1 >= FFC_GROUP_DEPTH) {
                ffc_fmt_bad("Format nested too deeply");
            }
            /* An unlimited group counts down from -1, so it
             * never reaches zero. */
            ffc_fmt_add(x, FFC_FK_GSTART,
                        rep == -2 ? -1 : rep < 0 ? 1 : rep,
                        0, 0, 0);
            ffc_fmt_parse_list(x, f, depth + 1);
            ffc_fmt_add(x, FFC_FK_GEND, 0, 0, 0, 0);
            if (depth == 0) {
                x->rev = start;
            }
            continue;
        }
        if (c == '\'' || c == '"') {
            int q = c;
            int start = x->pool_len;
            for (;;) {
                if (f->i >= f->n) {
                    ffc_fmt_bad("Unterminated string");
                }
                if (f->s[f->i] == q) {
                    if (f->i + 1 < f->n && f->s[f->i + 1] == q) {
                        ffc_fmt_pool(x, (char)q);
                        f->i += 2;
                        continue;
                    }
                    f->i++;
                    break;
                }
                ffc_fmt_pool(x, f->s[f->i++]);
            }
            ffc_fmt_add(x, FFC_FK_STR, 1, 0, 0, 0);
            x->nodes[x->nnodes - 1].str = start;
            x->nodes[x->nnodes - 1].len = x->pool_len - start;
            continue;
        }
        switch (c) {
        case 'H': {
            int start = x->pool_len;
            int k;
            if (rep <= 0) {
                ffc_fmt_bad("Positive count required before H");
            }
            for (k = 0; k < rep; k++) {
                if (f->i >= f->n) {
                    ffc_fmt_bad("H edit descriptor too long");
                }
                ffc_fmt_pool(x, f->s[f->i++]);
            }
            ffc_fmt_add(x, FFC_FK_STR, 1, 0, 0, 0);
            x->nodes[x->nnodes - 1].str = start;
            x->nodes[x->nnodes - 1].len = rep;
            continue;
        }
        case 'P':
            if (rep < 0) {
                ffc_fmt_bad("Scale factor required before P");
            }
            ffc_fmt_add(x, FFC_FK_P, 1, neg ? -rep : rep, 0, 0);
            continue;
        case 'X':
            ffc_fmt_add(x, FFC_FK_X, 1, rep < 0 ? 1 : rep, 0, 0);
            continue;
        case '/':
            ffc_fmt_add(x, FFC_FK_SLASH, rep < 0 ? 1 : rep,
                        0, 0, 0);
            continue;
        case ':':
            ffc_fmt_add(x, FFC_FK_COLON, 1, 0, 0, 0);
            continue;
        }
        if (rep == 0) {
            ffc_fmt_bad("Zero repeat count");
        }
        if (rep < 0) {
            rep = 1;
        }
        switch (c) {
        case 'I':
            ffc_fmt_wde(x, f, FFC_FK_I, rep, 1, 0, 0);
            break;
        case 'O':
            ffc_fmt_wde(x, f, FFC_FK_O, rep, 1, 0, 0);
            break;
        case 'Z':
            ffc_fmt_wde(x, f, FFC_FK_Z, rep, 1, 0, 0);
            break;
        case 'B':
            c = ffc_fmt_peek(f);
            if (c == 'N' || c == 'Z') {
                f->i++;
                ffc_fmt_add(x, c == 'N' ? FFC_FK_BN : FFC_FK_BZ,
                            1, 0, 0, 0);
            } else {
                ffc_fmt_wde(x, f, FFC_FK_B, rep, 1, 0, 0);
            }
            break;
        case 'F':
            ffc_fmt_wde(x, f, FFC_FK_F, rep, 1, 1, 0);
            break;
        case 'E':
            c = ffc_fmt_peek(f);
            if (c == 'N' || c == 'S') {
                f->i++;
                ffc_fmt_wde(x, f,
                            c == 'N' ? FFC_FK_EN : FFC_FK_ES,
                            rep, 1, 1, 1);
            } else if (c == 'X') {
                ffc_fmt_bad("EX edit descriptor not supported");
            } else {
                ffc_fmt_wde(x, f, FFC_FK_E, rep, 1, 1, 1);
            }
            break;
        case 'D':
            c = ffc_fmt_peek(f);
            if (c == 'C' || c == 'P') {
                f->i++;
                ffc_fmt_add(x, c == 'C' ? FFC_FK_DC : FFC_FK_DP,
                            1, 0, 0, 0);
            } else if (c == 'T') {
                ffc_fmt_bad("DT edit descriptor not supported");
            } else {
                ffc_fmt_wde(x, f, FFC_FK_D, rep, 1, 1, 0);
            }
            break;
        case 'G':
            ffc_fmt_wde(x, f, FFC_FK_G, rep, 1, 0, 1);
            break;
        case 'L':
            ffc_fmt_wde(x, f, FFC_FK_L, rep, 0, 0, 0);
            break;
        case 'A':
            ffc_fmt_wde(x, f, FFC_FK_A, rep, 0, 0, 0);
            break;
        case 'T': {
            int k;
            c = ffc_fmt_peek(f);
            k = FFC_FK_T;
            if (c == 'L' || c == 'R') {
                f->i++;
                k = c == 'L' ? FFC_FK_TL : FFC_FK_TR;
            }
            ffc_fmt_add(x, k, 1, ffc_fmt_int(f), 0, 0);
            if (x->nodes[x->nnodes - 1].w < 0 ||
                (k == FFC_FK_T &&
                 x->nodes[x->nnodes - 1].w == 0)) {
                ffc_fmt_bad("Positive width required with T");
            }
            break;
        }
        case 'S':
            c = ffc_fmt_peek(f);
            if (c == 'P') {
                f->i++;
                ffc_fmt_add(x, FFC_FK_SP, 1, 0, 0, 0);
            } else if (c == 'S') {
                f->i++;
                ffc_fmt_add(x, FFC_FK_SS, 1, 0, 0, 0);
            } else {
                ffc_fmt_add(x, FFC_FK_S, 1, 0, 0, 0);
            }
            break;
        case 'R':
            ffc_fmt_bad("Rounding edit descriptor not supported");
            break;
        default:
            ffc_fmt_bad("Unexpected element");
        }
    }
}

static void ffc_fmt_parse(struct ffc_xfer *x, const char *s,
                          long long n) {
    struct ffc_fmt_src f;
    f.s = s;
    f.n = n;
    f.i = 0;
    x->nnodes = 0;
    x->pool_len = 0;
    x->rev = 0;
    if (ffc_fmt_peek(&f) != '(') {
        ffc_fmt_bad("Missing initial left parenthesis");
    }
    f.i++;
    ffc_fmt_parse_list(x, &f, 0);
    ffc_fmt_add(x, FFC_FK_END, 0, 0, 0, 0);
}

static void ffc_rec_reserve(struct ffc_xfer *x, long long n) {
    if (n <= x->rcap) {
        return;
    }
    while (x->rcap < n) {
        x->rcap = x->rcap ? 2 * x->rcap : 256;
    }
    x->rec = realloc(x->rec, (size_t)x->rcap);
    if (x->rec == NULL) {
        ffc_fmt_fatal("out of memory");
    }
}

static void ffc_rec_put(struct ffc_xfer *x, const char *s,
                        long long n) {
    long long end = x->rpos + n;
    if (x->ibuf != NULL && end > x->ilen) {
        ffc_fmt_fatal("End of record");
    }
    ffc_rec_reserve(x, end);
    if (x->rpos > x->rlen) {
        memset(x->rec + x->rlen, ' ',
               (size_t)(x->rpos - x->rlen));
    }
    memcpy(x->rec + x->rpos, s, (size_t)n);
    x->rpos = end;
    if (end > x->rlen) {
        x->rlen = end;
    }
}

static void ffc_rec_fill(struct ffc_xfer *x, char c,
                         long long n) {
    char buf[64];
    memset(buf, c, sizeof buf);
    while (n > 0) {
        long long k = n < 64 ? n : 64;
        ffc_rec_put(x, buf, k);
        n -= k;
    }
}

/* Ends the current record. newline is 0 only for the record a
 * nonadvancing WRITE leaves open. */
static void ffc_rd_record(struct ffc_xfer *x);

static void ffc_rec_emit(struct ffc_xfer *x, int newline) {
    if (x->input) {
        ffc_rd_record(x);
        return;
    }
    if (x->ibuf != NULL) {
        char *dst;
        if (x->irec >= x->nrec) {
            ffc_fmt_fatal("End of file");
        }
        dst = x->ibuf + x->irec * x->ilen;
        memcpy(dst, x->rec, (size_t)x->rlen);
        memset(dst + x->rlen, ' ', (size_t)(x->ilen - x->rlen));
        x->irec++;
    } else if (x->fp != NULL) {
        if (x->rlen > 0) {
            fwrite(x->rec, 1, (size_t)x->rlen, x->fp);
        }
        if (newline) {
            fputc('\n', x->fp);
        }
    }
    x->rlen = 0;
    x->rpos = 0;
}

/* Runs control edit descriptors up to the next data edit
 * descriptor. at_end is set when no output item remains, and
 * then a colon or the end of the format also stops. Returns
 * the data node, or NULL at a stop. */
static struct ffc_fnode *ffc_fmt_advance(struct ffc_xfer *x,
                                         int at_end) {
    for (;;) {
        struct ffc_fnode *n = &x->nodes[x->pc];
        switch (n->kind) {
        case FFC_FK_END:
            if (at_end) {
                return NULL;
            }
            if (x->pass_items == 0) {
                ffc_fmt_fatal("Insufficient data descriptors in "
                              "format after reversion");
            }
            ffc_rec_emit(x, 1);
            x->pc = x->rev;
            x->gdepth = 0;
            x->pass_items = 0;
            continue;
        case FFC_FK_GSTART:
            x->gpc[x->gdepth] = x->pc;
            x->gcnt[x->gdepth] = n->rep;
            x->gdepth++;
            x->pc++;
            continue;
        case FFC_FK_GEND: {
            int g = x->gdepth - 1;
            if (x->gcnt[g] > 0) {
                x->gcnt[g]--;
            }
            if (x->gcnt[g] != 0) {
                if (at_end && x->gcnt[g] < 0) {
                    return NULL;
                }
                x->pc = x->gpc[g] + 1;
            } else {
                x->gdepth--;
                x->pc++;
            }
            continue;
        }
        case FFC_FK_STR:
            if (x->input) {
                x->rpos += n->len;
            } else {
                ffc_rec_put(x, x->pool + n->str, n->len);
            }
            break;
        case FFC_FK_X:
        case FFC_FK_TR:
            x->rpos += n->w;
            break;
        case FFC_FK_TL:
            x->rpos = x->rpos > n->w ? x->rpos - n->w : 0;
            break;
        case FFC_FK_T:
            x->rpos = n->w - 1;
            break;
        case FFC_FK_SLASH: {
            int k;
            for (k = 0; k < n->rep; k++) {
                ffc_rec_emit(x, 1);
            }
            break;
        }
        case FFC_FK_COLON:
            if (at_end) {
                return NULL;
            }
            break;
        case FFC_FK_S:
        case FFC_FK_SS:
            x->sign_plus = 0;
            break;
        case FFC_FK_SP:
            x->sign_plus = 1;
            break;
        case FFC_FK_P:
            x->scale = n->w;
            break;
        case FFC_FK_BN:
            x->blank_zero = 0;
            break;
        case FFC_FK_BZ:
            x->blank_zero = 1;
            break;
        case FFC_FK_DC:
            x->dec_comma = 1;
            break;
        case FFC_FK_DP:
            x->dec_comma = 0;
            break;
        default:
            if (at_end) {
                return NULL;
            }
            if (x->rep_left == 0) {
                x->rep_left = n->rep;
            }
            x->rep_left--;
            if (x->rep_left == 0) {
                x->pc++;
            }
            x->pass_items++;
            return n;
        }
        x->pc++;
    }
}

/* A NULL format, or a negative length, selects list-directed
 * editing. */
static void ffc_xfer_start(struct ffc_xfer *x, const char *fmt,
                           long long fmt_len) {
    x->list = fmt == NULL || fmt_len < 0;
    if (x->list) {
        x->nnodes = 0;
        x->pool_len = 0;
    } else {
        ffc_fmt_parse(x, fmt, fmt_len);
    }
    x->pc = 0;
    x->rep_left = 0;
    x->gdepth = 0;
    x->pass_items = 0;
    x->item = 0;
    x->sign_plus = 0;
    x->scale = 0;
    x->dec_comma = 0;
    x->rlen = 0;
    x->rpos = 0;
    x->input = 0;
    x->status = 0;
    x->lo_char = 0;
    x->blank_zero = 0;
}

static struct ffc_xfer *ffc_xfer_push(void) {
    if (ffc_xfer_depth >= FFC_FMT_DEPTH) {
        ffc_fmt_fatal("formatted transfers nested too deeply");
    }
    return &ffc_xfers[ffc_xfer_depth++];
}

/* SIGN= of an OPEN: plus 1 is SIGN='PLUS', 0 SUPPRESS or
 * PROCESSOR_DEFINED, which print no optional plus sign. */
void _ffc_unit_set_sign(int unit, int plus) {
    if (ffc_unit_valid(unit)) {
        ffc_units[unit].sign_plus = plus;
    }
}

/* Begins a formatted WRITE or PRINT on an external unit. A
 * nonadvancing transfer (advance 0) leaves its last record
 * open. */
void _ffc_fmt_begin(int unit, const char *fmt,
                    long long fmt_len, int advance) {
    struct ffc_xfer *x = ffc_xfer_push();
    x->fp = _ffc_unit_file(unit);
    x->ibuf = NULL;
    x->advance = advance;
    ffc_xfer_start(x, fmt, fmt_len);
    if (ffc_unit_valid(unit)) {
        x->sign_plus = ffc_units[unit].sign_plus;
    }
    ffc_unit_last_status = x->fp == NULL ? FFC_IOSTAT_NOUNIT : 0;
}

/* Begins a formatted WRITE to an internal file of nrec records
 * of reclen characters each, the elements of a character array
 * or a single character variable (nrec 1). */
void _ffc_fmt_begin_internal(char *buf, long long reclen,
                             long long nrec, const char *fmt,
                             long long fmt_len) {
    struct ffc_xfer *x = ffc_xfer_push();
    x->fp = NULL;
    x->ibuf = buf;
    x->ilen = reclen;
    x->nrec = nrec;
    x->irec = 0;
    x->advance = 1;
    ffc_xfer_start(x, fmt, fmt_len);
    ffc_unit_last_status = 0;
}

int _ffc_fmt_end(void) {
    struct ffc_xfer *x = ffc_xfer_top();
    if (!x->list) {
        ffc_fmt_advance(x, 1);
    }
    if (x->ibuf != NULL) {
        if (x->rlen > 0 || x->irec == 0) {
            ffc_rec_emit(x, 1);
        }
    } else {
        /* A nonadvancing record keeps trailing positioning
         * blanks, since later output continues after them. */
        if (!x->advance && x->rpos > x->rlen) {
            ffc_rec_fill(x, ' ', 0);
            ffc_rec_put(x, "", 0);
        }
        ffc_rec_emit(x, x->advance);
    }
    ffc_xfer_depth--;
    return ffc_unit_last_status;
}

static void ffc_fmt_type_error(struct ffc_xfer *x,
                               const char *want,
                               const char *got) {
    char msg[160];
    snprintf(msg, sizeof msg,
             "Expected %s for item %d in formatted transfer, "
             "got %s", want, x->item, got);
    ffc_fmt_fatal(msg);
}

/* Right-justifies text in a field of width w, or fills it with
 * asterisks when the text does not fit. w 0 is the minimal
 * width. */
static void ffc_put_field(struct ffc_xfer *x, const char *s,
                          int n, int w) {
    if (w == 0) {
        ffc_rec_put(x, s, n);
    } else if (n > w) {
        ffc_rec_fill(x, '*', w);
    } else {
        ffc_rec_fill(x, ' ', w - n);
        ffc_rec_put(x, s, n);
    }
}

static void ffc_put_int(struct ffc_xfer *x, struct ffc_fnode *n,
                        long long v, int bits) {
    char digits[80];
    char out[96];
    unsigned long long u;
    int nd = 0;
    int len = 0;
    int k;
    int radix = 10;
    if (n->kind == FFC_FK_B) {
        radix = 2;
    } else if (n->kind == FFC_FK_O) {
        radix = 8;
    } else if (n->kind == FFC_FK_Z) {
        radix = 16;
    }
    if (radix == 10) {
        u = v < 0 ? 0ULL - (unsigned long long)v
                  : (unsigned long long)v;
    } else {
        u = (unsigned long long)v;
        if (bits < 64) {
            u &= (1ULL << bits) - 1ULL;
        }
    }
    while (u != 0) {
        digits[nd++] = "0123456789ABCDEF"[u % radix];
        u /= radix;
    }
    if (n->d < 0 && nd == 0) {
        digits[nd++] = '0';
    }
    /* Zero under Iw.0 has no digits, and a field of width 0
     * then still holds one blank (13.7.2.2). */
    if (nd == 0 && n->d <= 0 && n->w == 0 &&
        !(radix == 10 && x->sign_plus)) {
        ffc_rec_put(x, " ", 1);
        return;
    }
    if (radix == 10 && v < 0) {
        out[len++] = '-';
    } else if (radix == 10 && x->sign_plus) {
        out[len++] = '+';
    }
    for (k = nd; k < n->d && len < 90; k++) {
        out[len++] = '0';
    }
    while (nd > 0) {
        out[len++] = digits[--nd];
    }
    ffc_put_field(x, out, len, n->w);
}

static void ffc_put_special(struct ffc_xfer *x, double v, int w) {
    char out[16];
    int len = 0;
    if (ffc_isnan(v)) {
        ffc_put_field(x, "NaN", 3, w);
        return;
    }
    if (ffc_signbit(v)) {
        out[len++] = '-';
    } else if (x->sign_plus) {
        out[len++] = '+';
    }
    if (w == 0 || w - len >= 8) {
        memcpy(out + len, "Infinity", 8);
        len += 8;
    } else {
        memcpy(out + len, "Inf", 3);
        len += 3;
    }
    ffc_put_field(x, out, len, w);
}

/* Builds the sign prefix and returns its length. */
static int ffc_sign(struct ffc_xfer *x, int neg, char *out) {
    if (neg) {
        out[0] = '-';
        return 1;
    }
    if (x->sign_plus) {
        out[0] = '+';
        return 1;
    }
    return 0;
}

/* Puts digits and a decimal point, dropping an optional leading
 * zero when the field is one character short. */
static void ffc_put_number(struct ffc_xfer *x, char *body,
                           int len, int w) {
    int k;
    if (x->dec_comma) {
        for (k = 0; k < len; k++) {
            if (body[k] == '.') {
                body[k] = ',';
            }
        }
    }
    if (w > 0 && len > w) {
        for (k = 0; k + 1 < len; k++) {
            if (body[k] == '0' &&
                (body[k + 1] == '.' || body[k + 1] == ',')) {
                memmove(body + k, body + k + 1,
                        (size_t)(len - k - 1));
                len--;
                break;
            }
            if (body[k] != '+' && body[k] != '-') {
                break;
            }
        }
    }
    ffc_put_field(x, body, len, w);
}

static void ffc_put_f(struct ffc_xfer *x, double v, int w, int d,
                      int scale) {
    char tmp[400];
    char out[420];
    int neg = ffc_signbit(v) != 0;
    int len;
    int k;
    double a = ffc_fabs(v);
    if (scale != 0) {
        a *= ffc_pow10(scale);
    }
    snprintf(tmp, sizeof tmp, "%.*f", d, a);
    len = ffc_sign(x, neg, out);
    for (k = 0; tmp[k] != '\0' && len < 410; k++) {
        out[len++] = tmp[k];
    }
    if (d == 0) {
        out[len++] = '.';
    }
    ffc_put_number(x, out, len, w);
}

/* Mantissa digits and decimal exponent of |v| rounded to nd
 * significant digits, so that |v| ~ 0.d1d2... * 10**exp. */
static int ffc_sig_digits(double a, int nd, char *digits) {
    char tmp[64];
    int k;
    int j = 0;
    if (nd < 1) {
        nd = 1;
    }
    if (nd > 40) {
        nd = 40;
    }
    snprintf(tmp, sizeof tmp, "%.*e", nd - 1, a);
    for (k = 0; tmp[k] != 'e'; k++) {
        if (tmp[k] != '.') {
            digits[j++] = tmp[k];
        }
    }
    digits[j] = '\0';
    if (a == 0.0) {
        return 0;
    }
    return atoi(tmp + k + 1) + 1;
}

static void ffc_put_exp_field(struct ffc_xfer *x, char *out,
                              int len, int exp, int e,
                              char letter, int w) {
    char ebuf[16];
    int ae = exp < 0 ? -exp : exp;
    int ed = e < 0 ? 2 : e;
    int k;
    int fits = 1;
    snprintf(ebuf, sizeof ebuf, "%d", ae);
    if ((int)strlen(ebuf) > ed) {
        if (e < 0 && ae <= 999) {
            ed = 3;
            letter = 0;
        } else {
            fits = 0;
        }
    }
    if (!fits) {
        ffc_rec_fill(x, '*', w > 0 ? w : len + ed + 2);
        return;
    }
    if (letter) {
        out[len++] = letter;
    }
    out[len++] = exp < 0 ? '-' : '+';
    for (k = (int)strlen(ebuf); k < ed; k++) {
        out[len++] = '0';
    }
    for (k = 0; ebuf[k] != '\0'; k++) {
        out[len++] = ebuf[k];
    }
    ffc_put_number(x, out, len, w);
}

static void ffc_put_e(struct ffc_xfer *x, double v, int w, int d,
                      int e, char letter, int scale) {
    char digits[64];
    char out[128];
    int neg = ffc_signbit(v) != 0;
    double a = ffc_fabs(v);
    int len;
    int nd;
    int exp;
    int k;
    int j = 0;
    if (scale <= -d || scale >= d + 2) {
        ffc_fmt_fatal("Scale factor out of range in format");
    }
    nd = scale > 0 ? d + 1 : d + scale;
    exp = ffc_sig_digits(a, nd, digits);
    if (a == 0.0) {
        exp = 0;
    } else {
        exp -= scale;
    }
    len = ffc_sign(x, neg, out);
    if (scale > 0) {
        for (k = 0; k < scale; k++) {
            out[len++] = digits[j++];
        }
        out[len++] = '.';
        while (digits[j] != '\0') {
            out[len++] = digits[j++];
        }
    } else {
        out[len++] = '0';
        out[len++] = '.';
        for (k = 0; k < -scale; k++) {
            out[len++] = '0';
        }
        while (digits[j] != '\0' && d + scale > 0) {
            out[len++] = digits[j++];
        }
    }
    ffc_put_exp_field(x, out, len, exp, e, letter, w);
}

static void ffc_put_es(struct ffc_xfer *x, double v, int w, int d,
                       int e) {
    char digits[64];
    char out[128];
    int neg = ffc_signbit(v) != 0;
    int len;
    int exp;
    int j = 1;
    exp = ffc_sig_digits(ffc_fabs(v), d + 1, digits) - 1;
    if (v == 0.0) {
        exp = 0;
    }
    len = ffc_sign(x, neg, out);
    out[len++] = digits[0];
    out[len++] = '.';
    while (digits[j] != '\0') {
        out[len++] = digits[j++];
    }
    ffc_put_exp_field(x, out, len, exp, e, 'E', w);
}

static void ffc_put_en(struct ffc_xfer *x, double v, int w, int d,
                       int e) {
    char digits[64];
    char out[128];
    int neg = ffc_signbit(v) != 0;
    double a = ffc_fabs(v);
    int len;
    int exp;
    int lead;
    int j = 0;
    int k;
    exp = ffc_sig_digits(a, d + 3, digits) - 1;
    if (a == 0.0) {
        exp = 0;
    }
    lead = ((exp % 3) + 3) % 3 + 1;
    if (ffc_sig_digits(a, lead + d, digits) - 1 != exp &&
        a != 0.0) {
        exp++;
        lead = ((exp % 3) + 3) % 3 + 1;
        ffc_sig_digits(a, lead + d, digits);
    }
    len = ffc_sign(x, neg, out);
    for (k = 0; k < lead; k++) {
        out[len++] = digits[j] != '\0' ? digits[j++] : '0';
    }
    out[len++] = '.';
    while (digits[j] != '\0') {
        out[len++] = digits[j++];
    }
    ffc_put_exp_field(x, out, len, exp - lead + 1, e, 'E', w);
}

/* Gw.d for a real value (13.7.5.2.3): F editing with n trailing
 * blanks when the value rounded to d digits lies in
 * [0.1, 10**d), E editing otherwise. */
static void ffc_put_g(struct ffc_xfer *x, double v, int w, int d,
                      int e) {
    char digits[64];
    int n = e < 0 ? 4 : e + 2;
    int exp;
    int width = w;
    if (d < 0) {
        d = w == 0 ? 9 : 0;
    }
    if (v == 0.0) {
        exp = 1;
    } else {
        exp = ffc_sig_digits(ffc_fabs(v), d, digits);
    }
    if (exp >= 0 && exp <= d) {
        int fw = w == 0 ? 0 : w - n;
        int fd = d - exp;
        if (v == 0.0) {
            fd = d - 1;
        }
        ffc_put_f(x, v, fw, fd, 0);
        if (w > 0) {
            ffc_rec_fill(x, ' ', n);
        }
        return;
    }
    (void)width;
    ffc_put_e(x, v, w, d, e, 'E', x->scale);
}

static void ffc_put_real(struct ffc_xfer *x, struct ffc_fnode *n,
                         double v, int kind) {
    int w = n->w;
    if (ffc_isnan(v) || ffc_isinf(v)) {
        ffc_put_special(x, v, w);
        return;
    }
    switch (n->kind) {
    case FFC_FK_F:
        ffc_put_f(x, v, w, n->d, x->scale);
        break;
    case FFC_FK_E:
        ffc_put_e(x, v, w, n->d, n->e, 'E', x->scale);
        break;
    case FFC_FK_D:
        ffc_put_e(x, v, w, n->d, -1, 'D', x->scale);
        break;
    case FFC_FK_ES:
        ffc_put_es(x, v, w, n->d, n->e);
        break;
    case FFC_FK_EN:
        ffc_put_en(x, v, w, n->d, n->e);
        break;
    case FFC_FK_G:
        if (w == 0) {
            ffc_put_g(x, v, 0, kind == 8 ? 17 : 9, -1);
        } else {
            ffc_put_g(x, v, w, n->d, n->e);
        }
        break;
    default:
        ffc_fmt_type_error(x, n->kind == FFC_FK_L ? "LOGICAL"
                           : n->kind == FFC_FK_A ? "CHARACTER"
                           : "INTEGER", "REAL");
    }
}

/* List-directed output (F2018 13.10.4) in gfortran's layout:
 * a blank starts each record and separates items, except
 * between two character items. Integers are right-justified
 * in 4, 6, 11 or 20 columns by kind, and reals take 9 or 17
 * significant digits under G editing with a 1P exponent form,
 * in 16 or 25 columns. */
static void ffc_lo_sep(struct ffc_xfer *x, int is_char) {
    if (x->item == 1 || !(is_char && x->lo_char)) {
        ffc_rec_put(x, " ", 1);
    }
    x->lo_char = is_char;
}

static void ffc_lo_int(struct ffc_xfer *x, long long v,
                       int kind) {
    char buf[32];
    int w = kind == 1 ? 4 : kind == 2 ? 6 : kind == 8 ? 20 : 11;
    int n = snprintf(buf, sizeof buf, "%lld", v);
    ffc_lo_sep(x, 0);
    ffc_put_field(x, buf, n, w);
}

static void ffc_lo_real(struct ffc_xfer *x, double v,
                        int kind) {
    int d = kind == 8 ? 17 : 9;
    int w = kind == 8 ? 25 : 16;
    int e = kind == 8 ? 3 : 2;
    char digits[64];
    int exp;
    ffc_lo_sep(x, 0);
    if (ffc_isnan(v) || ffc_isinf(v)) {
        ffc_put_special(x, v, w);
        return;
    }
    exp = v == 0.0 ? 1 : ffc_sig_digits(ffc_fabs(v), d, digits);
    if (exp >= 0 && exp <= d) {
        ffc_put_g(x, v, w, d, e);
    } else {
        ffc_put_e(x, v, w, d - 1, e, 'E', 1);
    }
}

void _ffc_fmt_int(long long v, int kind) {
    struct ffc_xfer *x = ffc_xfer_top();
    struct ffc_fnode *n;
    x->item++;
    if (x->list) {
        ffc_lo_int(x, v, kind);
        return;
    }
    n = ffc_fmt_advance(x, 0);
    switch (n->kind) {
    case FFC_FK_I:
    case FFC_FK_B:
    case FFC_FK_O:
    case FFC_FK_Z:
        ffc_put_int(x, n, v, 8 * kind);
        break;
    case FFC_FK_G: {
        struct ffc_fnode in = *n;
        in.kind = FFC_FK_I;
        in.d = -1;
        ffc_put_int(x, &in, v, 8 * kind);
        break;
    }
    default:
        ffc_fmt_type_error(x, n->kind == FFC_FK_L ? "LOGICAL"
                           : n->kind == FFC_FK_A ? "CHARACTER"
                           : "REAL", "INTEGER");
    }
}

void _ffc_fmt_real(double v, int kind) {
    struct ffc_xfer *x = ffc_xfer_top();
    struct ffc_fnode *n;
    x->item++;
    if (x->list) {
        ffc_lo_real(x, v, kind);
        return;
    }
    n = ffc_fmt_advance(x, 0);
    if (n->kind == FFC_FK_B || n->kind == FFC_FK_O ||
        n->kind == FFC_FK_Z) {
        long long bits;
        if (kind == 4) {
            float f = (float)v;
            int i;
            memcpy(&i, &f, sizeof i);
            bits = (unsigned int)i;
        } else {
            memcpy(&bits, &v, sizeof bits);
        }
        ffc_put_int(x, n, bits, 8 * kind);
        return;
    }
    ffc_put_real(x, n, v, kind);
}

void _ffc_fmt_complex(double re, double im, int kind) {
    _ffc_fmt_real(re, kind);
    _ffc_fmt_real(im, kind);
}

void _ffc_fmt_logical(int v) {
    struct ffc_xfer *x = ffc_xfer_top();
    struct ffc_fnode *n;
    int w;
    x->item++;
    if (x->list) {
        ffc_lo_sep(x, 0);
        ffc_rec_put(x, v ? "T" : "F", 1);
        return;
    }
    n = ffc_fmt_advance(x, 0);
    if (n->kind != FFC_FK_L && n->kind != FFC_FK_G) {
        ffc_fmt_type_error(x, n->kind == FFC_FK_A ? "CHARACTER"
                           : n->kind == FFC_FK_I ? "INTEGER"
                           : "REAL", "LOGICAL");
    }
    w = n->w <= 0 ? 1 : n->w;
    ffc_rec_fill(x, ' ', w - 1);
    ffc_rec_put(x, v ? "T" : "F", 1);
}

void _ffc_fmt_char(const char *s, long long len) {
    struct ffc_xfer *x = ffc_xfer_top();
    struct ffc_fnode *n;
    long long w;
    x->item++;
    if (x->list) {
        ffc_lo_sep(x, 1);
        ffc_rec_put(x, s, len);
        return;
    }
    n = ffc_fmt_advance(x, 0);
    if (n->kind != FFC_FK_A && n->kind != FFC_FK_G) {
        ffc_fmt_type_error(x, n->kind == FFC_FK_L ? "LOGICAL"
                           : n->kind == FFC_FK_I ? "INTEGER"
                           : "REAL", "CHARACTER");
    }
    w = n->w <= 0 ? len : n->w;
    if (w > len) {
        ffc_rec_fill(x, ' ', w - len);
        ffc_rec_put(x, s, len);
    } else {
        ffc_rec_put(x, s, w);
    }
}

/* ---- Bit model intrinsics -------------------------------- */

/* POPCNT, POPPAR, LEADZ, TRAILZ, SHIFTL, SHIFTR, SHIFTA, MASKL
 * and MASKR (F2018 16.3, 16.9) of an integer of `bits` bits
 * that i holds sign-extended. Op codes follow that order from
 * 0. The result is sign-extended from `bits` again, so it is
 * the Fortran value of that kind. Shifts by `bits` or more
 * are defined here although the standard forbids them, the
 * same way gfortran folds them. */
long long _ffc_bits(int op, long long i, long long n, int bits) {
    unsigned long long width =
        bits >= 64 ? ~0ull : (1ull << bits) - 1ull;
    unsigned long long u = (unsigned long long)i & width;
    unsigned long long r;

    switch (op) {
    case 0:
        return __builtin_popcountll(u);
    case 1:
        return __builtin_popcountll(u) & 1;
    case 2:
        return u ? __builtin_clzll(u) - (64 - bits) : bits;
    case 3:
        return u ? __builtin_ctzll(u) : bits;
    case 4:
        r = n >= bits ? 0ull : u << n;
        break;
    case 5:
        r = n >= bits ? 0ull : u >> n;
        break;
    case 6:
        r = (unsigned long long)(i >> (n < bits ? n : bits - 1));
        break;
    case 7:
        r = i <= 0 ? 0ull : (width << (bits - i)) & width;
        break;
    default:
        r = i >= bits ? width : (1ull << i) - 1ull;
        break;
    }
    r &= width;
    if (bits < 64 && (r >> (bits - 1)) & 1ull) {
        r |= ~width;
    }
    return (long long)r;
}

/* ---- Formatted and list-directed input transfer ------------ */

/* READ interprets its format, or the list-directed rules of
 * F2018 13.10.3, at run time on whole records, the input mirror
 * of the output transfer above. A statement runs as
 * _ffc_rd_begin*, one _ffc_rd_<type> call per input item and
 * _ffc_rd_end, which returns the IOSTAT= value. After the first
 * error or end-of-file condition the remaining items are left
 * unchanged. Records shorter than a field are blank padded,
 * which is PAD='YES'. */


static void ffc_rd_fail(struct ffc_xfer *x, int status) {
    if (x->status == 0) {
        x->status = status;
    }
}

/* A value that does not convert, with gfortran's message for
 * IOMSG= and for the error stop. what is "integer", "real",
 * "logical" or "complex". */
static void ffc_rd_bad(struct ffc_xfer *x, const char *what) {
    if (x->status != 0) {
        return;
    }
    x->status = FFC_IOSTAT_READ_VALUE;
    if (!x->list) {
        snprintf(ffc_read_msg, sizeof ffc_read_msg,
                 "Bad value during %s read",
                 what[0] == 'r' ? "floating point" : what);
    } else if (what[0] == 'i') {
        snprintf(ffc_read_msg, sizeof ffc_read_msg,
                 "Bad integer for item %d in list input",
                 x->item);
    } else {
        snprintf(ffc_read_msg, sizeof ffc_read_msg,
                 "Bad %s%s in item %d of list input", what,
                 what[0] == 'r' ? " number" : " value", x->item);
    }
}

/* Loads the next record into x->rec, or sets end of file. */
static void ffc_rd_record(struct ffc_xfer *x) {
    x->rlen = 0;
    x->rpos = 0;
    if (x->status != 0) {
        return;
    }
    if (x->ibuf != NULL) {
        if (x->irec >= x->nrec) {
            ffc_rd_fail(x, FFC_IOSTAT_END);
            return;
        }
        ffc_rec_reserve(x, x->ilen);
        memcpy(x->rec, x->ibuf + x->irec * x->ilen,
               (size_t)x->ilen);
        x->rlen = x->ilen;
        x->irec++;
        return;
    }
    if (x->fp == NULL) {
        ffc_rd_fail(x, FFC_IOSTAT_NOUNIT);
        return;
    }
    for (;;) {
        int c = getc(x->fp);
        if (c == EOF) {
            if (x->rlen == 0) {
                ffc_rd_fail(x, FFC_IOSTAT_END);
            }
            return;
        }
        if (c == '\n') {
            if (x->rlen > 0 && x->rec[x->rlen - 1] == '\r') {
                x->rlen--;
            }
            return;
        }
        ffc_rec_reserve(x, x->rlen + 1);
        x->rec[x->rlen++] = (char)c;
    }
}

static struct ffc_xfer *ffc_rd_push(const char *fmt,
                                    long long fmt_len,
                                    int handles) {
    struct ffc_xfer *x = ffc_xfer_push();
    ffc_xfer_start(x, fmt, fmt_len);
    x->input = 1;
    x->handles = handles;
    x->ld_slash = 0;
    x->ld_repeat = 0;
    x->ld_rep_null = 0;
    x->ld_rep_quoted = 0;
    x->tlen = 0;
    return x;
}

/* Begins a READ from an external unit. A NULL format, or a
 * negative length, selects list-directed input. handles is
 * nonzero when the statement has IOSTAT=, END= or ERR=, and
 * otherwise an error or end of file stops the program. */
void _ffc_rd_begin(int unit, const char *fmt, long long fmt_len,
                   int handles) {
    struct ffc_xfer *x = ffc_rd_push(fmt, fmt_len, handles);
    x->unit = unit;
    x->ibuf = NULL;
    x->fp = _ffc_unit_file_read(unit);
    ffc_rd_record(x);
}

/* Begins a READ from an internal file of nrec records of reclen
 * characters each. */
void _ffc_rd_begin_internal(const char *buf, long long reclen,
                            long long nrec, const char *fmt,
                            long long fmt_len, int handles) {
    struct ffc_xfer *x = ffc_rd_push(fmt, fmt_len, handles);
    x->unit = -1;
    x->fp = NULL;
    x->ibuf = (char *)buf;
    x->ilen = reclen;
    x->nrec = nrec;
    x->irec = 0;
    ffc_rd_record(x);
}

int _ffc_rd_end(void) {
    struct ffc_xfer *x = ffc_xfer_top();
    int status;
    if (!x->list && x->status == 0) {
        ffc_fmt_advance(x, 1);
    }
    status = x->status;
    ffc_xfer_depth--;
    ffc_unit_last_status = status;
    if (status != 0 && !x->handles) {
        ffc_fmt_fatal(ffc_iostat_text(status));
    }
    return status;
}

static int ffc_rd_char_at(struct ffc_xfer *x, long long i) {
    return i < x->rlen ? (unsigned char)x->rec[i] : ' ';
}

static void ffc_tok_put(struct ffc_xfer *x, char c) {
    if (x->tlen + 1 >= x->tcap) {
        x->tcap = x->tcap ? 2 * x->tcap : 64;
        x->tok = realloc(x->tok, (size_t)x->tcap);
        if (x->tok == NULL) {
            ffc_fmt_fatal("out of memory");
        }
    }
    x->tok[x->tlen++] = c;
    x->tok[x->tlen] = '\0';
}

static int ffc_blank(char c) {
    return c == ' ' || c == '\t';
}

static int ffc_ld_is_sep(struct ffc_xfer *x, int c) {
    return c == ' ' || c == '\t' || c == '/' ||
           c == (x->dec_comma ? ';' : ',');
}

/* Skips blanks, and records while at their end, up to the next
 * nonblank character. Returns 0 at end of file. */
static int ffc_ld_skip_blanks(struct ffc_xfer *x) {
    for (;;) {
        while (x->rpos < x->rlen && ffc_blank(x->rec[x->rpos])) {
            x->rpos++;
        }
        if (x->rpos < x->rlen) {
            return 1;
        }
        ffc_rd_record(x);
        if (x->status != 0) {
            return 0;
        }
    }
}

/* After a value: blanks, then at most one value separator, as
 * long as it lies in the same record. A slash ends the input
 * list. */
static void ffc_ld_after_value(struct ffc_xfer *x) {
    while (x->rpos < x->rlen && ffc_blank(x->rec[x->rpos])) {
        x->rpos++;
    }
    if (x->rpos >= x->rlen) {
        return;
    }
    if (x->rec[x->rpos] == (x->dec_comma ? ';' : ',')) {
        x->rpos++;
    } else if (x->rec[x->rpos] == '/') {
        x->rpos++;
        x->ld_slash = 1;
    }
}

/* The next list-directed value as text in x->tok. Returns 1 for
 * a value, 0 for a null value or after a slash, which leave the
 * item unchanged, and -1 on end of file. quoted is set for a
 * delimited character constant. */
static int ffc_ld_value(struct ffc_xfer *x, int *quoted) {
    int c;
    long long start;
    *quoted = x->ld_rep_quoted;
    if (x->ld_slash) {
        return 0;
    }
    if (x->ld_repeat > 0) {
        x->ld_repeat--;
        return x->ld_rep_null ? 0 : 1;
    }
    *quoted = 0;
    x->ld_rep_quoted = 0;
    x->tlen = 0;
    if (x->tcap > 0) {
        x->tok[0] = '\0';
    }
    if (!ffc_ld_skip_blanks(x)) {
        return -1;
    }
    c = (unsigned char)x->rec[x->rpos];
    if (c == (x->dec_comma ? ';' : ',')) {
        x->rpos++;
        return 0;
    }
    if (c == '/') {
        x->rpos++;
        x->ld_slash = 1;
        return 0;
    }
    /* r*c and r* repeat forms. */
    start = x->rpos;
    while (x->rpos < x->rlen && x->rec[x->rpos] >= '0' &&
           x->rec[x->rpos] <= '9') {
        x->rpos++;
    }
    if (x->rpos > start && x->rpos < x->rlen &&
        x->rec[x->rpos] == '*') {
        int r = atoi(x->rec + start);
        x->rpos++;
        if (r <= 0) {
            snprintf(ffc_read_msg, sizeof ffc_read_msg,
                     "Zero repeat count in item %d of list input",
                     x->item);
            ffc_rd_fail(x, FFC_IOSTAT_READ_VALUE);
            return -1;
        }
        if (x->rpos >= x->rlen ||
            ffc_ld_is_sep(x, x->rec[x->rpos])) {
            x->ld_repeat = r - 1;
            x->ld_rep_null = 1;
            ffc_ld_after_value(x);
            return 0;
        }
        x->ld_repeat = r - 1;
        x->ld_rep_null = 0;
    } else {
        x->rpos = start;
    }
    c = (unsigned char)x->rec[x->rpos];
    if (c == '\'' || c == '"') {
        *quoted = 1;
        x->ld_rep_quoted = 1;
        x->rpos++;
        for (;;) {
            if (x->rpos >= x->rlen) {
                ffc_rd_record(x);
                if (x->status != 0) {
                    return -1;
                }
                continue;
            }
            if ((unsigned char)x->rec[x->rpos] == c) {
                if (x->rpos + 1 < x->rlen &&
                    (unsigned char)x->rec[x->rpos + 1] == c) {
                    ffc_tok_put(x, (char)c);
                    x->rpos += 2;
                    continue;
                }
                x->rpos++;
                break;
            }
            ffc_tok_put(x, x->rec[x->rpos++]);
        }
    } else if (c == '(') {
        /* A complex constant may break across records after
         * either part. */
        for (;;) {
            if (x->rpos >= x->rlen) {
                ffc_rd_record(x);
                if (x->status != 0) {
                    return -1;
                }
                continue;
            }
            c = (unsigned char)x->rec[x->rpos++];
            if (c != ' ' && c != '\t') {
                ffc_tok_put(x, (char)c);
            }
            if (c == ')') {
                break;
            }
        }
    } else {
        while (x->rpos < x->rlen &&
               !ffc_ld_is_sep(x, x->rec[x->rpos])) {
            ffc_tok_put(x, x->rec[x->rpos++]);
        }
    }
    if (x->tlen == 0) {
        ffc_tok_put(x, '\0');
        x->tlen = 0;
    }
    ffc_ld_after_value(x);
    return 1;
}

/* Formatted input field of width w at the record position, blank
 * padded past the record end. A comma ends the field early, as
 * in other processors. */
static void ffc_rd_field(struct ffc_xfer *x, long long w) {
    long long k;
    x->tlen = 0;
    ffc_tok_put(x, '\0');
    x->tlen = 0;
    if (w == 0) {
        /* Width 0 is invalid on input, and like other processors
         * this reads the next blank-delimited field. */
        while (x->rpos < x->rlen && ffc_blank(x->rec[x->rpos])) {
            x->rpos++;
        }
        w = 0;
        while (x->rpos + w < x->rlen &&
               !ffc_ld_is_sep(x, x->rec[x->rpos + w])) {
            w++;
        }
    }
    for (k = 0; k < w; k++) {
        int c = ffc_rd_char_at(x, x->rpos);
        x->rpos++;
        if (c == (x->dec_comma ? ';' : ',')) {
            break;
        }
        ffc_tok_put(x, (char)c);
    }
}

/* Removes blanks from a numeric field, or turns embedded and
 * trailing blanks into zeros under BZ editing. */
static void ffc_rd_blanks(struct ffc_xfer *x) {
    long long i, j = 0, first = 0;
    while (first < x->tlen && x->tok[first] == ' ') {
        first++;
    }
    for (i = first; i < x->tlen; i++) {
        if (x->tok[i] == ' ' || x->tok[i] == '\t') {
            if (x->blank_zero) {
                x->tok[j++] = '0';
            }
        } else {
            x->tok[j++] = x->tok[i];
        }
    }
    x->tlen = j;
    x->tok[j] = '\0';
}

static int ffc_parse_int(const char *s, int base,
                         long long *out) {
    unsigned long long v = 0;
    int neg = 0;
    int digits = 0;
    if (*s == '+' || *s == '-') {
        neg = *s == '-';
        s++;
    }
    for (; *s != '\0'; s++) {
        int c = toupper((unsigned char)*s);
        int dv = c >= '0' && c <= '9' ? c - '0'
               : c >= 'A' && c <= 'F' ? c - 'A' + 10 : 99;
        if (dv >= base) {
            return 0;
        }
        v = v * (unsigned)base + (unsigned)dv;
        digits++;
    }
    if (digits == 0) {
        return 0;
    }
    *out = neg ? -(long long)v : (long long)v;
    return 1;
}

/* A real field: an optional exponent letter E, D or Q, or a
 * signed exponent without letter. Without a decimal point the
 * last d digits are the fraction, and without an exponent the
 * scale factor divides the value (F2018 13.7.2.3.2). d < 0 is
 * list-directed input, where neither applies. */
static int ffc_parse_real(struct ffc_xfer *x, const char *s,
                          int d, double *out) {
    char buf[512];
    char *end;
    size_t n = 0;
    int point = 0, expo = 0, digits = 0;
    char dp = x->dec_comma ? ',' : '.';
    const char *p = s + (s[0] == '+' || s[0] == '-');
    double v;
    if (strlen(s) + 4 >= sizeof buf) {
        return 0;
    }
    if (toupper((unsigned char)*p) == 'I' ||
        toupper((unsigned char)*p) == 'N') {
        v = strtod(s, &end);
        if (end == s || *end != '\0') {
            return 0;
        }
        *out = v;
        return 1;
    }
    p = s;
    if (*p == '+' || *p == '-') {
        buf[n++] = *p++;
    }
    for (; *p != '\0'; p++) {
        char c = (char)toupper((unsigned char)*p);
        if (c >= '0' && c <= '9') {
            buf[n++] = c;
            digits++;
        } else if (c == dp && !point && !expo) {
            buf[n++] = '.';
            point = 1;
        } else if (expo || digits == 0) {
            return 0;
        } else if (c == 'E' || c == 'D' || c == 'Q') {
            buf[n++] = 'E';
            expo = 1;
            if (p[1] == '+' || p[1] == '-') {
                buf[n++] = *++p;
            }
        } else if (c == '+' || c == '-') {
            buf[n++] = 'E';
            buf[n++] = c;
            expo = 1;
        } else {
            return 0;
        }
    }
    if (digits == 0 || (expo && (buf[n - 1] < '0' ||
                                 buf[n - 1] > '9'))) {
        return 0;
    }
    buf[n] = '\0';
    v = strtod(buf, &end);
    if (*end != '\0') {
        return 0;
    }
    if (d >= 0) {
        if (!point && d > 0) {
            v /= ffc_pow10(d);
        }
        if (!expo && x->scale != 0) {
            v /= ffc_pow10(x->scale);
        }
    }
    *out = v;
    return 1;
}

static void ffc_store_int(void *p, int kind, long long v) {
    switch (kind) {
    case 1: {
        signed char c = (signed char)v;
        memcpy(p, &c, 1);
        break;
    }
    case 2: {
        short h = (short)v;
        memcpy(p, &h, 2);
        break;
    }
    case 8:
        memcpy(p, &v, 8);
        break;
    default: {
        int i = (int)v;
        memcpy(p, &i, 4);
    }
    }
}

static void ffc_store_real(void *p, int kind, double v) {
    if (kind == 4) {
        float f = (float)v;
        memcpy(p, &f, 4);
    } else {
        memcpy(p, &v, 8);
    }
}

static int ffc_parse_logical(const char *s, int *out) {
    while (*s == ' ') {
        s++;
    }
    if (*s == '.') {
        s++;
    }
    switch (toupper((unsigned char)*s)) {
    case 'T':
        *out = 1;
        return 1;
    case 'F':
        *out = 0;
        return 1;
    }
    return 0;
}

/* The next data edit descriptor for an input item, or NULL once
 * the transfer has failed. */
static struct ffc_fnode *ffc_rd_node(struct ffc_xfer *x) {
    x->item++;
    if (x->status != 0) {
        return NULL;
    }
    return ffc_fmt_advance(x, 0);
}

static long long ffc_rd_width(struct ffc_fnode *n,
                              long long dflt) {
    return n->w >= 0 ? n->w : dflt;
}

void _ffc_rd_int(void *p, int kind) {
    struct ffc_xfer *x = ffc_xfer_top();
    long long v;
    if (x->list) {
        int quoted;
        x->item++;
        if (x->status != 0 || ffc_ld_value(x, &quoted) != 1) {
            return;
        }
        if (quoted || !ffc_parse_int(x->tok, 10, &v)) {
            ffc_rd_bad(x, "integer");
            return;
        }
    } else {
        struct ffc_fnode *n = ffc_rd_node(x);
        int base = 10;
        if (n == NULL) {
            return;
        }
        switch (n->kind) {
        case FFC_FK_B: base = 2; break;
        case FFC_FK_O: base = 8; break;
        case FFC_FK_Z: base = 16; break;
        case FFC_FK_I:
        case FFC_FK_G:
            break;
        default:
            ffc_fmt_type_error(x, n->kind == FFC_FK_L ? "LOGICAL"
                               : n->kind == FFC_FK_A ? "CHARACTER"
                               : "REAL", "INTEGER");
        }
        ffc_rd_field(x, ffc_rd_width(n, 1));
        ffc_rd_blanks(x);
        if (x->tlen == 0) {
            v = 0;
        } else if (!ffc_parse_int(x->tok, base, &v)) {
            ffc_rd_bad(x, "integer");
            return;
        }
    }
    ffc_store_int(p, kind, v);
}

void _ffc_rd_real(void *p, int kind) {
    struct ffc_xfer *x = ffc_xfer_top();
    double v;
    if (x->list) {
        int quoted;
        x->item++;
        if (x->status != 0 || ffc_ld_value(x, &quoted) != 1) {
            return;
        }
        if (quoted || !ffc_parse_real(x, x->tok, -1, &v)) {
            ffc_rd_bad(x, "real");
            return;
        }
    } else {
        struct ffc_fnode *n = ffc_rd_node(x);
        if (n == NULL) {
            return;
        }
        switch (n->kind) {
        case FFC_FK_F: case FFC_FK_E: case FFC_FK_EN:
        case FFC_FK_ES: case FFC_FK_D: case FFC_FK_G:
            break;
        default:
            ffc_fmt_type_error(x, n->kind == FFC_FK_L ? "LOGICAL"
                               : n->kind == FFC_FK_A ? "CHARACTER"
                               : "INTEGER", "REAL");
        }
        ffc_rd_field(x, ffc_rd_width(n, 1));
        ffc_rd_blanks(x);
        if (x->tlen == 0) {
            v = 0.0;
        } else if (!ffc_parse_real(x, x->tok, n->d < 0 ? 0 : n->d,
                                   &v)) {
            ffc_rd_bad(x, "real");
            return;
        }
    }
    ffc_store_real(p, kind, v);
}

/* A complex item: one parenthesized pair in list-directed input,
 * two real edit descriptors in formatted input. */
void _ffc_rd_complex(void *p, int kind) {
    struct ffc_xfer *x = ffc_xfer_top();
    double re, im;
    char *comma;
    int quoted;
    if (!x->list) {
        _ffc_rd_real(p, kind);
        x->item--;
        _ffc_rd_real((char *)p + kind, kind);
        return;
    }
    x->item++;
    if (x->status != 0 || ffc_ld_value(x, &quoted) != 1) {
        return;
    }
    if (quoted || x->tlen < 5 || x->tok[0] != '(' ||
        x->tok[x->tlen - 1] != ')') {
        ffc_rd_bad(x, "complex");
        return;
    }
    x->tok[x->tlen - 1] = '\0';
    comma = strchr(x->tok, x->dec_comma ? ';' : ',');
    if (comma == NULL) {
        ffc_rd_bad(x, "complex");
        return;
    }
    *comma = '\0';
    if (!ffc_parse_real(x, x->tok + 1, -1, &re) ||
        !ffc_parse_real(x, comma + 1, -1, &im)) {
        ffc_rd_bad(x, "complex");
        return;
    }
    ffc_store_real(p, kind, re);
    ffc_store_real((char *)p + kind, kind, im);
}

void _ffc_rd_logical(void *p, int kind) {
    struct ffc_xfer *x = ffc_xfer_top();
    int v;
    if (x->list) {
        int quoted;
        x->item++;
        if (x->status != 0 || ffc_ld_value(x, &quoted) != 1) {
            return;
        }
        if (quoted || !ffc_parse_logical(x->tok, &v)) {
            ffc_rd_bad(x, "logical");
            return;
        }
    } else {
        struct ffc_fnode *n = ffc_rd_node(x);
        if (n == NULL) {
            return;
        }
        if (n->kind != FFC_FK_L && n->kind != FFC_FK_G) {
            ffc_fmt_type_error(x,
                               n->kind == FFC_FK_A ? "CHARACTER"
                               : n->kind == FFC_FK_I ? "INTEGER"
                               : "REAL", "LOGICAL");
        }
        ffc_rd_field(x, ffc_rd_width(n, 1));
        if (!ffc_parse_logical(x->tok, &v)) {
            ffc_rd_bad(x, "logical");
            return;
        }
    }
    ffc_store_int(p, kind, v);
}

/* A character item of length len, blank padded. Under Aw with w
 * greater than len the rightmost len characters of the field are
 * kept (F2018 13.7.4). */
void _ffc_rd_char(char *p, long long len) {
    struct ffc_xfer *x = ffc_xfer_top();
    long long w, k, from;
    if (x->list) {
        int quoted;
        x->item++;
        if (x->status != 0 || ffc_ld_value(x, &quoted) != 1) {
            return;
        }
        for (k = 0; k < len; k++) {
            p[k] = k < x->tlen ? x->tok[k] : ' ';
        }
        return;
    } else {
        struct ffc_fnode *n = ffc_rd_node(x);
        if (n == NULL) {
            return;
        }
        if (n->kind != FFC_FK_A && n->kind != FFC_FK_G) {
            ffc_fmt_type_error(x, n->kind == FFC_FK_L ? "LOGICAL"
                               : n->kind == FFC_FK_I ? "INTEGER"
                               : "REAL", "CHARACTER");
        }
        w = n->w > 0 ? n->w : len;
    }
    from = x->rpos;
    if (w > len) {
        from += w - len;
    }
    for (k = 0; k < len; k++) {
        p[k] = k < w ? (char)ffc_rd_char_at(x, from + k) : ' ';
    }
    x->rpos += w;
}

/* ---- Real model and Bessel intrinsics -------------------- */

/* FRACTION, SPACING, RRSPACING, NEAREST, SCALE, SET_EXPONENT,
 * DIM, BESSEL_J0, BESSEL_J1, BESSEL_Y0, BESSEL_Y1, BESSEL_JN
 * and BESSEL_YN (F2018 16.9) are op codes 0 to 12. y is the
 * second argument: S of NEAREST, I of SCALE and SET_EXPONENT,
 * Y of DIM, and the order N of BESSEL_JN and BESSEL_YN, all
 * passed as reals. p is the number of significand digits and
 * tiny the smallest normal number of the result kind. The
 * Bessel functions of real(4) are the real(8) ones rounded,
 * since the float variants are not POSIX. */
#include <math.h>
#include <float.h>

static double ffc_real_model(int op, double x, double y, int p,
                             double tiny) {
    int e = 0;
    double m;

    switch (op) {
    case 0:
        return frexp(x, &e);
    case 1:
        if (x == 0.0) {
            return tiny;
        }
        frexp(x, &e);
        m = ldexp(1.0, e - p);
        return m < tiny ? tiny : m;
    case 2:
        if (x == 0.0) {
            return 0.0;
        }
        return ldexp(fabs(frexp(x, &e)), p);
    case 4:
        return ldexp(x, (int)y);
    case 5:
        if (x == 0.0) {
            return 0.0;
        }
        return ldexp(frexp(x, &e), (int)y);
    case 6:
        return x > y ? x - y : 0.0;
    case 7:
        return j0(x);
    case 8:
        return j1(x);
    case 9:
        return y0(x);
    case 10:
        return y1(x);
    case 11:
        return jn((int)y, x);
    default:
        return yn((int)y, x);
    }
}

double _ffc_real8(int op, double x, double y) {
    if (op == 3) {
        return nextafter(x, y > 0.0 ? HUGE_VAL : -HUGE_VAL);
    }
    return ffc_real_model(op, x, y, DBL_MANT_DIG, DBL_MIN);
}

float _ffc_real4(int op, float x, float y) {
    if (op == 3) {
        return nextafterf(x, y > 0.0f ? HUGE_VALF : -HUGE_VALF);
    }
    return (float)ffc_real_model(op, x, y, FLT_MANT_DIG, FLT_MIN);
}

/* EXPONENT (16.9.75) of a real of either kind, 0 for zero. */
int _ffc_exponent(double x) {
    int e = 0;

    if (x != 0.0) {
        frexp(x, &e);
    }
    return e;
}

/* ---- Whole-array transfer items ---------------------------- */

/* An array in an I/O list stands for its elements in array
 * element order (F2018 9.5.3.2), which for the contiguous
 * storage passed here is memory order. type is 0 for integer,
 * 1 real, 2 logical and 3 complex, each element kind bytes, or
 * twice that for complex. */
static long long ffc_load_int(const void *p, int kind) {
    switch (kind) {
    case 1: {
        signed char c;
        memcpy(&c, p, 1);
        return c;
    }
    case 2: {
        short h;
        memcpy(&h, p, 2);
        return h;
    }
    case 8: {
        long long v;
        memcpy(&v, p, 8);
        return v;
    }
    default: {
        int i;
        memcpy(&i, p, 4);
        return i;
    }
    }
}

static double ffc_load_real(const void *p, int kind) {
    if (kind == 4) {
        float f;
        memcpy(&f, p, 4);
        return f;
    }
    {
        double d;
        memcpy(&d, p, 8);
        return d;
    }
}

void _ffc_fmt_array(const void *p, long long n, int type,
                    int kind) {
    const char *b = p;
    long long i;
    for (i = 0; i < n; i++) {
        const char *e = b + i * kind * (type == 3 ? 2 : 1);
        switch (type) {
        case 0:
            _ffc_fmt_int(ffc_load_int(e, kind), kind);
            break;
        case 1:
            _ffc_fmt_real(ffc_load_real(e, kind), kind);
            break;
        case 2:
            _ffc_fmt_logical(ffc_load_int(e, kind) != 0);
            break;
        default:
            _ffc_fmt_complex(ffc_load_real(e, kind),
                             ffc_load_real(e + kind, kind), kind);
        }
    }
}

void _ffc_fmt_char_array(const char *p, long long n,
                         long long len) {
    long long i;
    for (i = 0; i < n; i++) {
        _ffc_fmt_char(p + i * len, len);
    }
}

void _ffc_rd_array(void *p, long long n, int type, int kind) {
    char *b = p;
    long long i;
    for (i = 0; i < n; i++) {
        switch (type) {
        case 0:
            _ffc_rd_int(b + i * kind, kind);
            break;
        case 1:
            _ffc_rd_real(b + i * kind, kind);
            break;
        case 2:
            _ffc_rd_logical(b + i * kind, kind);
            break;
        default:
            _ffc_rd_complex(b + 2 * i * kind, kind);
        }
    }
}

void _ffc_rd_char_array(char *p, long long n, long long len) {
    long long i;
    for (i = 0; i < n; i++) {
        _ffc_rd_char(p + i * len, len);
    }
}

/* ---- DATE_AND_TIME --------------------------------------- */

/* DATE_AND_TIME (16.9.59) reads the clock once, in
 * _ffc_dat_snapshot, so that DATE, TIME, ZONE and VALUES of
 * one call describe the same instant. _ffc_dat_text fills a
 * character variable of length len with DATE (which 0),
 * TIME (1) or ZONE (2), blank-padded or truncated, and
 * _ffc_dat_values the eight VALUES elements. */
#include <time.h>

static struct tm ffc_dat_tm;
static int ffc_dat_ms;
static int ffc_dat_zone_minutes;

void _ffc_dat_snapshot(void) {
    struct timespec now;
    struct tm utc;
    time_t local_as_utc;

    clock_gettime(CLOCK_REALTIME, &now);
    localtime_r(&now.tv_sec, &ffc_dat_tm);
    gmtime_r(&now.tv_sec, &utc);
    utc.tm_isdst = ffc_dat_tm.tm_isdst;
    local_as_utc = mktime(&utc);
    ffc_dat_zone_minutes =
        (int)(difftime(now.tv_sec, local_as_utc) / 60.0);
    ffc_dat_ms = (int)(now.tv_nsec / 1000000L);
}

void _ffc_dat_text(int which, char *dest, long long len) {
    char text[40];
    int zone = ffc_dat_zone_minutes;
    long long i, n;

    if (which == 0) {
        snprintf(text, sizeof text, "%04d%02d%02d",
                 ffc_dat_tm.tm_year + 1900, ffc_dat_tm.tm_mon + 1,
                 ffc_dat_tm.tm_mday);
    } else if (which == 1) {
        snprintf(text, sizeof text, "%02d%02d%02d.%03d",
                 ffc_dat_tm.tm_hour, ffc_dat_tm.tm_min,
                 ffc_dat_tm.tm_sec, ffc_dat_ms);
    } else {
        snprintf(text, sizeof text, "%c%02d%02d",
                 zone < 0 ? '-' : '+', abs(zone) / 60,
                 abs(zone) % 60);
    }
    n = (long long)strlen(text);
    for (i = 0; i < len; i++) {
        dest[i] = i < n ? text[i] : ' ';
    }
}

void _ffc_dat_values(int *values) {
    values[0] = ffc_dat_tm.tm_year + 1900;
    values[1] = ffc_dat_tm.tm_mon + 1;
    values[2] = ffc_dat_tm.tm_mday;
    values[3] = ffc_dat_zone_minutes;
    values[4] = ffc_dat_tm.tm_hour;
    values[5] = ffc_dat_tm.tm_min;
    values[6] = ffc_dat_tm.tm_sec;
    values[7] = ffc_dat_ms;
}

/* ---- Unformatted transfer ---------------------------------- */

/* An unformatted READ or WRITE moves the internal representation
 * of its items (F2018 12.3.3, 12.6.4.5.3). On a sequential unit
 * each statement is one record framed by 4-byte length markers
 * before and after its data, the layout gfortran writes. ACCESS=
 * 'STREAM' has no framing. A statement runs as _ffc_uf_begin,
 * one _ffc_uf_item per item and _ffc_uf_end. */

#define FFC_IOSTAT_SHORT_RECORD 5016
#define FFC_UF_DEPTH 8

struct ffc_uf {
    FILE *fp;
    int write;
    int stream;
    int handles;
    int status;
    char *buf;
    long long len;
    long long cap;
    long long pos;
};

static struct ffc_uf ffc_ufs[FFC_UF_DEPTH];
static int ffc_uf_depth = 0;

/* ACCESS='STREAM' from OPEN. */
void _ffc_unit_set_stream(int unit) {
    if (ffc_unit_valid(unit)) {
        ffc_units[unit].stream = 1;
    }
}

static struct ffc_uf *ffc_uf_top(void) {
    if (ffc_uf_depth <= 0) {
        ffc_fmt_fatal("unformatted transfer item outside I/O");
    }
    return &ffc_ufs[ffc_uf_depth - 1];
}

static void ffc_uf_reserve(struct ffc_uf *u, long long n) {
    if (n <= u->cap) {
        return;
    }
    while (u->cap < n) {
        u->cap = u->cap ? 2 * u->cap : 256;
    }
    u->buf = realloc(u->buf, (size_t)u->cap);
    if (u->buf == NULL) {
        ffc_fmt_fatal("out of memory");
    }
}

static void ffc_uf_fail(struct ffc_uf *u, int status) {
    if (u->status == 0) {
        u->status = status;
    }
}

/* Reads one framed record of a sequential unit into u->buf. */
static void ffc_uf_read_record(struct ffc_uf *u) {
    int head, tail;
    if (fread(&head, sizeof head, 1, u->fp) != 1) {
        ffc_uf_fail(u, FFC_IOSTAT_END);
        return;
    }
    if (head < 0) {
        ffc_uf_fail(u, FFC_IOSTAT_SHORT_RECORD);
        return;
    }
    ffc_uf_reserve(u, head);
    if ((long long)fread(u->buf, 1, (size_t)head, u->fp) !=
            head ||
        fread(&tail, sizeof tail, 1, u->fp) != 1 ||
        tail != head) {
        ffc_uf_fail(u, FFC_IOSTAT_SHORT_RECORD);
        return;
    }
    u->len = head;
}

void _ffc_uf_begin(int unit, int write, int handles) {
    struct ffc_uf *u;
    if (ffc_uf_depth >= FFC_UF_DEPTH) {
        ffc_fmt_fatal("unformatted transfers nested too deeply");
    }
    u = &ffc_ufs[ffc_uf_depth++];
    u->write = write;
    u->handles = handles;
    u->status = 0;
    u->len = 0;
    u->pos = 0;
    u->fp = write ? _ffc_unit_file(unit)
                  : _ffc_unit_file_read(unit);
    u->stream = ffc_unit_valid(unit) && ffc_units[unit].stream;
    if (u->fp == NULL) {
        ffc_uf_fail(u, ffc_unit_last_status
                           ? ffc_unit_last_status
                           : FFC_IOSTAT_NOUNIT);
        return;
    }
    if (!write && !u->stream) {
        ffc_uf_read_record(u);
    }
}

/* n bytes at p: appended to the record on output, taken from it
 * on input. */
void _ffc_uf_item(void *p, long long n) {
    struct ffc_uf *u = ffc_uf_top();
    if (u->status != 0 || n <= 0) {
        return;
    }
    if (u->write) {
        if (u->stream) {
            if ((long long)fwrite(p, 1, (size_t)n, u->fp) != n) {
                ffc_uf_fail(u, FFC_IOSTAT_WRITE);
            }
            return;
        }
        ffc_uf_reserve(u, u->len + n);
        memcpy(u->buf + u->len, p, (size_t)n);
        u->len += n;
        return;
    }
    if (u->stream) {
        if ((long long)fread(p, 1, (size_t)n, u->fp) != n) {
            ffc_uf_fail(u, FFC_IOSTAT_END);
        }
        return;
    }
    if (u->pos + n > u->len) {
        ffc_uf_fail(u, FFC_IOSTAT_SHORT_RECORD);
        return;
    }
    memcpy(p, u->buf + u->pos, (size_t)n);
    u->pos += n;
}

int _ffc_uf_end(void) {
    struct ffc_uf *u = ffc_uf_top();
    int status;
    if (u->write && !u->stream && u->status == 0) {
        int marker = (int)u->len;
        if (fwrite(&marker, sizeof marker, 1, u->fp) != 1 ||
            (long long)fwrite(u->buf, 1, (size_t)u->len, u->fp) !=
                u->len ||
            fwrite(&marker, sizeof marker, 1, u->fp) != 1) {
            ffc_uf_fail(u, FFC_IOSTAT_WRITE);
        }
    }
    status = u->status;
    ffc_uf_depth--;
    ffc_unit_last_status = status;
    if (status != 0 && !u->handles) {
        ffc_fmt_fatal(ffc_iostat_text(status));
    }
    return status;
}

/* ---- IEEE_ARITHMETIC inquiries --------------------------- */

/* IEEE_IS_FINITE, IEEE_IS_NEGATIVE, IEEE_IS_NORMAL,
 * IEEE_SIGNBIT and IEEE_UNORDERED (F2018 17.11) are op codes
 * 0 to 4. A real(4) argument (kind 4) arrives widened to
 * double and is classified as a float again, so that its
 * subnormals stay subnormal. IEEE_IS_NEGATIVE is false for
 * NaN and true for -0.0. */
int _ffc_ieee_test(int op, double x, double y, int kind) {
    int cls = kind == 4 ? fpclassify((float)x) : fpclassify(x);

    switch (op) {
    case 0:
        return cls != FP_NAN && cls != FP_INFINITE;
    case 1:
        return cls != FP_NAN && signbit(x) != 0;
    case 2:
        return cls == FP_NORMAL || cls == FP_ZERO;
    case 3:
        return signbit(x) != 0;
    default:
        return isnan(x) || isnan(y);
    }
}
