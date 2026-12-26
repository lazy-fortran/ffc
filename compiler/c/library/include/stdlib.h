#ifndef STDLIB_H
#define STDLIB_H
#include <stddef.h>
#define EXIT_SUCCESS 0
#define EXIT_FAILURE 1
#define RAND_MAX 2147483647
#define MB_CUR_MAX 1
typedef struct { int quot, rem; } div_t;
typedef struct { long quot, rem; } ldiv_t;
void *malloc(size_t bytes);
void *calloc(size_t count, size_t bytes);
void *realloc(void *old, size_t bytes);
void free(void *old);
void exit(int status);
void _exit(int status);
void abort(void);
int atexit(void (*action)(void));
char *getenv(const char *name);
int system(const char *command);
int abs(int x);
long labs(long x);
div_t div(int a, int b);
ldiv_t ldiv(long a, long b);
int atoi(const char *text);
long atol(const char *text);
double atof(const char *text);
long strtol(const char *text, char **end, int base);
unsigned long strtoul(const char *text, char **end, int base);
long long strtoll(const char *text, char **end, int base);
unsigned long long strtoull(const char *text, char **end, int base);
double strtod(const char *text, char **end);
char *mktemp(char *name);
int mkstemp(char *name);
int rand(void);
void srand(unsigned seed);
void qsort(void *list, size_t count, size_t bytes, int (*compare)(const void *, const void *));
void *bsearch(const void *key, const void *list, size_t count, size_t bytes, int (*compare)(const void *, const void *));
#endif
