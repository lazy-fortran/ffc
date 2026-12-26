#ifndef SYS_STAT_H
#define SYS_STAT_H
#include <sys/types.h>
struct stat { dev_t st_dev; ino_t st_ino; mode_t st_mode; int st_nlink; uid_t st_uid; gid_t st_gid; off_t st_size; time_t st_atime, st_mtime, st_ctime; };
#define S_IFMT 0170000
#define S_IFREG 0100000
#define S_IFDIR 0040000
#define S_IFBLK 0060000
#define S_IFCHR 0020000
#define S_IFIFO 0010000
#define S_ISBLK(mode) (((mode) & S_IFMT) == S_IFBLK)
#define S_ISCHR(mode) (((mode) & S_IFMT) == S_IFCHR)
#define S_ISFIFO(mode) (((mode) & S_IFMT) == S_IFIFO)
#define S_ISREG(mode) (((mode) & S_IFMT) == S_IFREG)
#define S_ISDIR(mode) (((mode) & S_IFMT) == S_IFDIR)
#define S_IRUSR 0400
#define S_IWUSR 0200
#define S_IXUSR 0100
#define S_IRGRP 0040
#define S_IWGRP 0020
#define S_IXGRP 0010
#define S_IROTH 0004
#define S_IWOTH 0002
#define S_IXOTH 0001
#define S_ISUID 04000
#define S_ISGID 02000
#define S_ISVTX 01000
#define S_IRWXU 0700
#define S_IRWXG 0070
#define S_IRWXO 0007
int stat(const char *name, struct stat *result);
int fstat(int number, struct stat *result);
int chmod(const char *name, mode_t mode);
mode_t umask(mode_t mask);
#endif
