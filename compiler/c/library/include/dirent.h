#ifndef DIRENT_H
#define DIRENT_H
#include <sys/types.h>
typedef struct { int unused; } DIR;
struct dirent { ino_t d_ino; char d_name[256]; };
DIR *opendir(const char *name);
struct dirent *readdir(DIR *folder);
int closedir(DIR *folder);
#endif
