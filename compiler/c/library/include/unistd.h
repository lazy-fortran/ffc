#ifndef UNISTD_H
#define UNISTD_H
#include <sys/types.h>
#define STDIN_FILENO 0
#define STDOUT_FILENO 1
#define STDERR_FILENO 2
#define F_OK 0
#define X_OK 1
#define W_OK 2
#define R_OK 4
#ifndef SEEK_SET
#define SEEK_SET 0
#define SEEK_CUR 1
#define SEEK_END 2
#endif
ssize_t read(int number, void *to, size_t bytes);
ssize_t write(int number, const void *from, size_t bytes);
off_t lseek(int number, off_t place, int origin);
int close(int number);
int unlink(const char *name);
int chown(const char *name, uid_t user, gid_t group);
int access(const char *name, int rights);
char *getcwd(char *name, size_t room);
int isatty(int number);
pid_t getpid(void);
uid_t getuid(void);
gid_t getgid(void);
int getpagesize(void);
int mkstemp(char *name);
int mkstemps(char *name, int behind);
#endif
