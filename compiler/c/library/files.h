/* Files of a program: they exist in memory only, see files.c */
#ifndef FILES_H
#define FILES_H
#include <stdio.h>

struct file {
  char *name;
  char *bytes;
  long length, room;
  int changed;                  /* belongs to the output */
  int removed;
  struct file *next;
};

struct __stream {
  struct file *file;            /* 0: standard output or error output of a program without files */
  long place;
  int pushed;                   /* by ungetc: character + 1 */
  int number;
  int reads, writes, appends, ended, failed;
  int used;
};

int __read_files(char **arguments, int most);
void __write_files(void);
void __run_exit_actions(void);
void __put(FILE *stream, const char *bytes, long count);
struct file *__file(const char *name);

int _ffc_read_byte(void);
void _ffc_write_byte(int byte);
void _ffc_write_error_byte(int byte);
void *_ffc_get_memory(long bytes);
void _ffc_stop_program(int status);
#endif
