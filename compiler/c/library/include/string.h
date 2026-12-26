#ifndef STRING_H
#define STRING_H
#include <stddef.h>
void *memcpy(void *to, const void *from, size_t n);
void *memmove(void *to, const void *from, size_t n);
void *memset(void *to, int value, size_t n);
int memcmp(const void *a, const void *b, size_t n);
void *memchr(const void *a, int value, size_t n);
size_t strlen(const char *a);
char *strcpy(char *to, const char *from);
char *strncpy(char *to, const char *from, size_t n);
char *strcat(char *to, const char *from);
char *strncat(char *to, const char *from, size_t n);
int strcmp(const char *a, const char *b);
int strncmp(const char *a, const char *b, size_t n);
int strcoll(const char *a, const char *b);
char *strchr(const char *a, int c);
char *strrchr(const char *a, int c);
char *strstr(const char *a, const char *b);
char *strpbrk(const char *a, const char *set);
size_t strspn(const char *a, const char *set);
size_t strcspn(const char *a, const char *set);
char *strtok(char *a, const char *set);
char *strdup(const char *a);
char *strerror(int number);
char *strsignal(int number);
#endif
