/* Files and streams (N1570, 7.21). All files are in memory. If the input of the program is an archive in the tar format, its first file
   holds the arguments, separated by blanks or line ends, and the others are the files that the program finds. Its output is then an
   archive of all files that it wrote, "-" being the standard output. Any other input is the standard input, and the standard output is
   the output of the program. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <fcntl.h>
#include <unistd.h>
#include <dirent.h>
#include <utime.h>
#include <sys/stat.h>
#include "files.h"

#define MOST_STREAMS 64
static struct file *files, *last_file;
static FILE streams[MOST_STREAMS];
static int with_archive;
FILE *stdin = &streams[0], *stdout = &streams[1], *stderr = &streams[2];

static struct file *new_file(const char *name)
{
  struct file *file = calloc(1, sizeof *file);
  file->name = strdup(name);
  if (last_file) last_file->next = file; else files = file;
  last_file = file;
  return file;
}

static const char *plain(const char *name)       /* without ., .. and double / */
{
  static char result[FILENAME_MAX];
  int n = 0, start, length;
  while (*name && n < FILENAME_MAX - 300) {
    for (length = 0; name[length] && name[length] != '/'; length++) ;
    if (length == 2 && name[0] == '.' && name[1] == '.' && n > 0 && strcmp(result, "..")) {
      for (start = n; start > 0 && result[start] != '/'; start--) ;
      n = start == 0 && result[0] == '/' ? 1 : start;
    } else if (length > 0 && !(length == 1 && name[0] == '.')) {
      if (n > 0 && result[n - 1] != '/') result[n++] = '/';
      memcpy(result + n, name, length);
      n += length;
    } else if (length == 0 && n == 0) result[n++] = '/';
    result[n] = 0;
    name += length;
    if (*name) name++;
  }
  result[n] = 0;
  return result;
}

struct file *__file(const char *name)
{
  struct file *file;
  name = plain(name);
  if (!*name) return 0;
  for (file = files; file; file = file->next)
    if (!file->removed && !strcmp(file->name, name)) return file;
  return 0;
}

static void make_room(struct file *file, long length)
{
  if (length <= file->room) return;
  file->room = length + length / 2 + 1000;
  file->bytes = realloc(file->bytes, file->room);
}

/* ------ The archive */

static long octal(const char *text, int length)
{
  long value = 0;
  for (; length > 0; length--, text++)
    if (*text >= '0' && *text <= '7') value = 8 * value + (*text - '0');
  return value;
}

int __read_files(char **arguments, int most)
{
  struct file *input = new_file("standard input"), *file;
  char name[260], *bytes, *end;
  long at, length;
  int byte, count = 0, first = 1;
  while ((byte = _ffc_read_byte()) >= 0) {
    make_room(input, input->length + 1);
    input->bytes[input->length++] = byte;
  }
  streams[0].file = input;
  streams[0].used = streams[0].reads = 1;
  streams[1].used = streams[1].writes = 1;
  streams[2].used = streams[2].writes = 1;
  streams[1].number = 1;
  streams[2].number = 2;
  bytes = input->bytes;
  if (input->length < 512 || memcmp(bytes + 257, "ustar", 5)) {
    arguments[0] = "program";
    return 1;
  }
  with_archive = 1;
  input->removed = 1;
  for (at = 0; at + 512 <= input->length && bytes[at]; at += 512 + (length + 511) / 512 * 512) {
    length = octal(bytes + at + 124, 12);
    if (bytes[at + 156] != '0' && bytes[at + 156] != 0) { length = bytes[at + 156] == '5' ? 0 : length; continue; }
    name[0] = 0;
    if (bytes[at + 345]) sprintf(name, "%.155s/", bytes + at + 345);
    sprintf(name + strlen(name), "%.100s", bytes + at);
    if (first) {
      char *text = malloc(length + 1);
      memcpy(text, bytes + at + 512, length);
      end = text + length;
      *end = 0;
      while (text < end) {
        while (text < end && (*text == ' ' || *text == '\n')) *text++ = 0;
        if (text < end && count < most) arguments[count++] = text;
        while (text < end && *text != ' ' && *text != '\n') text++;
      }
      first = 0;
    } else {
      file = new_file(plain(name));
      file->bytes = bytes + at + 512;            /* room stays 0, so the first change copies it */
      file->length = length;
    }
  }
  streams[0].file = new_file("");
  streams[1].file = new_file("-");
  streams[1].file->changed = 1;
  return count;
}

static void write_bytes(const char *bytes, long count)
{
  while (count-- > 0) _ffc_write_byte(*bytes++ & 255);
}

void __write_files(void)
{
  static char head[512];
  struct file *file;
  int i, sum, length;
  const char *name;
  if (!with_archive) return;
  for (file = files; file; file = file->next) {
    if (!file->changed || file->removed) continue;
    memset(head, 0, 512);
    name = file->name;
    length = strlen(name);
    if (length > 100) {                          /* the first folders stand apart */
      for (i = length - 100; name[i] && name[i] != '/'; i++) ;
      memcpy(head + 345, name, i);
      name += i + 1;
    }
    strncpy(head, name, 100);
    sprintf(head + 100, "0000644");
    sprintf(head + 108, "0000000");
    sprintf(head + 116, "0000000");
    sprintf(head + 124, "%011lo", file->length);
    sprintf(head + 136, "00000000000");
    head[156] = '0';
    memcpy(head + 257, "ustar\00000", 8);
    memset(head + 148, ' ', 8);
    for (i = sum = 0; i < 512; i++) sum += head[i] & 255;
    sprintf(head + 148, "%06o", sum);
    write_bytes(head, 512);
    write_bytes(file->bytes, file->length);
    memset(head, 0, 512);
    write_bytes(head, -file->length & 511);
  }
  memset(head, 0, 512);
  write_bytes(head, 512);
  write_bytes(head, 512);
}

/* ------ Streams */

static FILE *open_stream(const char *name, int reads, int writes, int appends, int empty)
{
  struct file *file = __file(name);
  FILE *stream;
  int i;
  for (i = 0; i < MOST_STREAMS && streams[i].used; i++) ;
  if (i == MOST_STREAMS) return 0;
  if (!file) {
    if (reads && !empty && !appends) {
      errno = ENOENT;
      return 0;
    }
    file = new_file(plain(name));
    file->changed = 1;
  }
  if (empty) {
    file->length = 0;
    file->changed = 1;
  }
  stream = &streams[i];
  memset(stream, 0, sizeof *stream);
  stream->file = file;
  stream->number = i;
  stream->reads = reads;
  stream->writes = writes;
  stream->appends = appends;
  stream->used = 1;
  return stream;
}

FILE *fopen(const char *name, const char *mode)
{
  int both = strchr(mode, '+') != 0;
  if (mode[0] == 'r') return open_stream(name, 1, both, 0, 0);
  if (mode[0] == 'w') return open_stream(name, both, 1, 0, 1);
  if (mode[0] == 'a') return open_stream(name, both, 1, 1, 0);
  errno = EINVAL;
  return 0;
}

FILE *freopen(const char *name, const char *mode, FILE *stream)
{
  FILE *other;
  int number = stream->number;
  if (!name) return stream;
  other = fopen(name, mode);
  if (!other) return 0;
  *stream = *other;
  stream->number = number;
  other->used = 0;
  return stream;
}

FILE *fdopen(int number, const char *mode)
{
  if (number < 0 || number >= MOST_STREAMS || !streams[number].used) return 0;
  return &streams[number];
}

int fclose(FILE *stream)
{
  stream->used = 0;
  return 0;
}

int fflush(FILE *stream) { return 0; }
int fileno(FILE *stream) { return stream->number; }

int getc(FILE *stream)
{
  struct file *file = stream->file;
  if (stream->pushed) {
    int c = stream->pushed - 1;
    stream->pushed = 0;
    return c;
  }
  if (!stream->reads || stream->place >= file->length) {
    stream->ended = 1;
    return EOF;
  }
  return file->bytes[stream->place++] & 255;
}

int fgetc(FILE *stream) { return getc(stream); }
int getchar(void) { return getc(stdin); }

int ungetc(int c, FILE *stream)
{
  struct file *file = stream->file;
  if (c == EOF || stream->pushed) return EOF;
  stream->ended = 0;
  if (stream->place > 0 && (file->bytes[stream->place - 1] & 255) == (c & 255)) stream->place--;
  else stream->pushed = (c & 255) + 1;
  return c & 255;
}

char *fgets(char *line, int room, FILE *stream)
{
  int c = 0, n = 0;
  while (n < room - 1 && c != '\n' && (c = getc(stream)) != EOF) line[n++] = c;
  if (n == 0) return 0;
  line[n] = 0;
  return line;
}

void __put(FILE *stream, const char *bytes, long count)
{
  struct file *file = stream->file;
  if (count <= 0) return;
  if (!file) {
    while (count-- > 0) {
      if (stream->number == 2) _ffc_write_error_byte(*bytes++ & 255);
      else _ffc_write_byte(*bytes++ & 255);
    }
    return;
  }
  if (!stream->writes) {
    stream->failed = 1;
    return;
  }
  if (stream->appends) stream->place = file->length;
  if (file->room == 0 && file->length > 0) {
    char *old = file->bytes;
    file->bytes = 0;
    make_room(file, file->length);
    memcpy(file->bytes, old, file->length);
  }
  make_room(file, stream->place + count);
  if (stream->place > file->length) memset(file->bytes + file->length, 0, stream->place - file->length);
  memcpy(file->bytes + stream->place, bytes, count);
  stream->place += count;
  if (stream->place > file->length) file->length = stream->place;
  file->changed = 1;
}

int putc(int c, FILE *stream)
{
  char byte = c;
  __put(stream, &byte, 1);
  return c & 255;
}

int fputc(int c, FILE *stream) { return putc(c, stream); }
int putchar(int c) { return putc(c, stdout); }

int fputs(const char *text, FILE *stream)
{
  __put(stream, text, strlen(text));
  return 0;
}

int puts(const char *text)
{
  fputs(text, stdout);
  putchar('\n');
  return 0;
}

size_t fread(void *to, size_t bytes, size_t count, FILE *stream)
{
  long wanted = bytes * count, pushed = 0, rest;
  if (wanted == 0 || !stream->reads) return 0;
  if (stream->pushed) {
    *(char *)to = getc(stream);
    pushed = 1;
  }
  wanted -= pushed;
  rest = stream->file->length - stream->place;
  if (rest < 0) rest = 0;
  if (wanted > rest) {
    wanted = rest;
    stream->ended = 1;
  }
  memcpy((char *)to + pushed, stream->file->bytes + stream->place, wanted);
  stream->place += wanted;
  return (wanted + pushed) / bytes;
}

size_t fwrite(const void *from, size_t bytes, size_t count, FILE *stream)
{
  __put(stream, from, bytes * count);
  return count;
}

int fseek(FILE *stream, long place, int origin)
{
  if (!stream->file) return -1;
  if (origin == SEEK_CUR) place += ftell(stream);
  if (origin == SEEK_END) place += stream->file->length;
  if (place < 0) return -1;
  stream->place = place;
  stream->pushed = 0;
  stream->ended = 0;
  return 0;
}

long ftell(FILE *stream) { return stream->file ? stream->place - (stream->pushed != 0) : -1; }
void rewind(FILE *stream) { fseek(stream, 0, SEEK_SET); }
int feof(FILE *stream) { return stream->ended; }
int ferror(FILE *stream) { return stream->failed; }
void clearerr(FILE *stream) { stream->ended = stream->failed = 0; }
void setbuf(FILE *stream, char *buffer) { }
int setvbuf(FILE *stream, char *buffer, int mode, size_t bytes) { return 0; }

char *tmpnam(char *name)
{
  static char own[L_tmpnam];
  static int count;
  if (!name) name = own;
  sprintf(name, "temporary%d", ++count);
  return name;
}

FILE *tmpfile(void)
{
  FILE *stream = fopen(tmpnam(0), "w+");
  if (stream) stream->file->removed = 1;
  return stream;
}

int remove(const char *name)
{
  struct file *file = __file(name);
  if (!file) {
    errno = ENOENT;
    return -1;
  }
  file->removed = 1;
  return 0;
}

int rename(const char *old, const char *new)
{
  struct file *file = __file(old);
  if (!file) {
    errno = ENOENT;
    return -1;
  }
  if (__file(new)) remove(new);
  file->name = strdup(plain(new));
  file->changed = 1;
  return 0;
}

void perror(const char *text) { fprintf(stderr, "%s: %s\n", text, strerror(errno)); }

/* ------ The same with numbers instead of streams (POSIX) */

int open(const char *name, int way, ...)
{
  FILE *stream;
  int access = way & 3;
  if (!(way & O_CREAT) && !__file(name)) {
    errno = ENOENT;
    return -1;
  }
  if ((way & O_CREAT) && (way & O_EXCL) && __file(name)) {
    errno = EEXIST;
    return -1;
  }
  stream = open_stream(name, access != O_WRONLY, access != O_RDONLY, (way & O_APPEND) != 0,
                       (way & O_TRUNC) != 0 || !__file(name));
  return stream ? stream->number : -1;
}

ssize_t read(int number, void *to, size_t bytes) { return fread(to, 1, bytes, &streams[number]); }
ssize_t write(int number, const void *from, size_t bytes) { return fwrite(from, 1, bytes, &streams[number]); }
int close(int number) { return fclose(&streams[number]); }
int unlink(const char *name) { return remove(name); }
int chmod(const char *name, mode_t mode) { return __file(name) ? 0 : -1; }
mode_t umask(mode_t mask) { return 022; }
int chown(const char *name, uid_t user, gid_t group) { return 0; }
int utime(const char *name, const struct utimbuf *times) { return 0; }

off_t lseek(int number, off_t place, int origin)
{
  if (fseek(&streams[number], place, origin)) return -1;
  return streams[number].place;
}

static int describe(struct file *file, struct stat *result)
{
  memset(result, 0, sizeof *result);
  result->st_mode = S_IFREG | 0644;
  result->st_nlink = 1;
  if (file) {
    struct file *other;
    result->st_size = file->length;
    for (other = files; other != file; other = other->next) result->st_ino++;
  }
  return 0;
}

/* A folder exists if a file is in it. The result is a number of its own, or 0 */
static long folder_number(const char *name)
{
  struct file *file;
  long length, number = 1;
  name = plain(name);
  length = strlen(name);
  while (length > 0 && name[length - 1] == '/') length--;
  if (length == 0) return 1000000;
  for (file = files; file; file = file->next, number++)
    if (!file->removed && !strncmp(file->name, name, length) && file->name[length] == '/') return 1000000 * (length + 1) + number;
  return 0;
}

int stat(const char *name, struct stat *result)
{
  struct file *file = __file(name);
  long number;
  if (file) return describe(file, result);
  number = folder_number(name);
  if (number) {
    describe(0, result);
    result->st_mode = S_IFDIR | 0755;
    result->st_ino = number;
    return 0;
  }
  errno = ENOENT;
  return -1;
}

int fstat(int number, struct stat *result) { return describe(streams[number].file, result); }

int access(const char *name, int rights)
{
  struct stat result;
  return stat(name, &result);
}

char *getcwd(char *name, size_t room)
{
  if (!name) name = malloc(2);
  return strcpy(name, "/");
}

/* XXXXXX in a name becomes a number that no file has. behind: characters after it */
static char *number_name(char *name, int behind)
{
  char *place = name + strlen(name) - behind - 6;
  int number = 0, i, n;
  do {
    n = ++number;
    for (i = 5; i >= 0; i--, n /= 10) place[i] = '0' + n % 10;
  } while (__file(name));
  return name;
}

char *mktemp(char *name) { return number_name(name, 0); }
int mkstemps(char *name, int behind) { return open(number_name(name, behind), O_RDWR | O_CREAT); }
int mkstemp(char *name) { return mkstemps(name, 0); }

/* The content of a folder is not known */
DIR *opendir(const char *name) { errno = ENOENT; return 0; }
struct dirent *readdir(DIR *folder) { return 0; }
int closedir(DIR *folder) { return 0; }
