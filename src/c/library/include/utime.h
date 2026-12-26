#ifndef UTIME_H
#define UTIME_H
#include <sys/types.h>
struct utimbuf { time_t actime, modtime; };
int utime(const char *name, const struct utimbuf *times);
#endif
