/* Bytes, texts and characters (N1570, 7.24 and 7.4). */
#include <string.h>
#include <strings.h>
#include <ctype.h>
#include <stdlib.h>
#include <errno.h>

struct block { long part[64]; };                 /* its assignment is one operation of the compiler */

void *memcpy(void *to, const void *from, size_t n)
{
  char *a = to;
  const char *b = from;
  for (; n >= sizeof(struct block); n -= sizeof(struct block), a += sizeof(struct block), b += sizeof(struct block))
    *(struct block *)a = *(const struct block *)b;
  for (; n >= 8; n -= 8, a += 8, b += 8) *(long *)a = *(const long *)b;
  while (n-- > 0) *a++ = *b++;
  return to;
}

void *memmove(void *to, const void *from, size_t n)
{
  char *a = to;
  const char *b = from;
  if (a + 8 <= b || a >= b + n) return memcpy(to, from, n);
  if (a <= b) {
    while (n-- > 0) *a++ = *b++;
    return to;
  }
  while (n-- > 0) a[n] = b[n];
  return to;
}

void *memset(void *to, int value, size_t n)
{
  char *a = to;
  unsigned long eight = (value & 255) * 0x0101010101010101UL;
  for (; n >= 8; n -= 8, a += 8) *(unsigned long *)a = eight;
  while (n-- > 0) *a++ = value;
  return to;
}

int memcmp(const void *a, const void *b, size_t n)
{
  const unsigned char *x = a, *y = b;
  for (; n >= 8 && *(long *)x == *(long *)y; n -= 8) x += 8, y += 8;
  for (; n > 0; n--, x++, y++) if (*x != *y) return *x - *y;
  return 0;
}

void *memchr(const void *a, int value, size_t n)
{
  const unsigned char *x = a;
  for (; n > 0; n--, x++) if (*x == (value & 255)) return (void *)x;
  return 0;
}

size_t strlen(const char *a)
{
  const char *end = a;
  while (*end) end++;
  return end - a;
}

char *strcpy(char *to, const char *from) { memcpy(to, from, strlen(from) + 1); return to; }

char *strncpy(char *to, const char *from, size_t n)
{
  size_t i;
  for (i = 0; i < n && from[i]; i++) to[i] = from[i];
  for (; i < n; i++) to[i] = 0;
  return to;
}

char *strcat(char *to, const char *from) { strcpy(to + strlen(to), from); return to; }

char *strncat(char *to, const char *from, size_t n)
{
  char *end = to + strlen(to);
  while (n-- > 0 && *from) *end++ = *from++;
  *end = 0;
  return to;
}

int strcmp(const char *a, const char *b)
{
  while (*a && *a == *b) a++, b++;
  return (*a & 255) - (*b & 255);
}

int strncmp(const char *a, const char *b, size_t n)
{
  for (; n > 0; n--, a++, b++) if (*a != *b || !*a) return (*a & 255) - (*b & 255);
  return 0;
}

int strcoll(const char *a, const char *b) { return strcmp(a, b); }

int strcasecmp(const char *a, const char *b) { return strncasecmp(a, b, -1); }

int strncasecmp(const char *a, const char *b, size_t n)
{
  for (; n > 0; n--, a++, b++) if (tolower(*a & 255) != tolower(*b & 255) || !*a) return tolower(*a & 255) - tolower(*b & 255);
  return 0;
}

char *strchr(const char *a, int c)
{
  for (; *a != (char)c; a++) if (!*a) return 0;
  return (char *)a;
}

char *strrchr(const char *a, int c)
{
  const char *last = 0;
  do if (*a == (char)c) last = a; while (*a++);
  return (char *)last;
}

size_t strspn(const char *a, const char *set)
{
  size_t n = 0;
  while (a[n] && strchr(set, a[n])) n++;
  return n;
}

size_t strcspn(const char *a, const char *set)
{
  size_t n = 0;
  while (a[n] && !strchr(set, a[n])) n++;
  return n;
}

char *strpbrk(const char *a, const char *set)
{
  a += strcspn(a, set);
  return *a ? (char *)a : 0;
}

char *strstr(const char *a, const char *b)
{
  size_t length = strlen(b);
  for (; ; a++) {
    if (!strncmp(a, b, length)) return (char *)a;
    if (!*a) return 0;
  }
}

char *strtok(char *a, const char *set)
{
  static char *rest;
  char *part;
  if (!a) a = rest;
  if (!a) return 0;
  part = a + strspn(a, set);
  if (!*part) return rest = 0;
  rest = part + strcspn(part, set);
  if (*rest) *rest++ = 0; else rest = 0;
  return part;
}

char *strdup(const char *a) { return strcpy(malloc(strlen(a) + 1), a); }

char *strerror(int number)
{
  switch (number) {
  case 0: return "no error";
  case ENOENT: return "No such file or directory";
  case EINVAL: return "Invalid argument";
  case ERANGE: return "Numerical result out of range";
  case EDOM: return "Numerical argument out of domain";
  case ENOMEM: return "Cannot allocate memory";
  case EEXIST: return "File exists";
  }
  return "other error";
}

char *strsignal(int number) { return "signal"; }

int isdigit(int c) { return c >= '0' && c <= '9'; }
int islower(int c) { return c >= 'a' && c <= 'z'; }
int isupper(int c) { return c >= 'A' && c <= 'Z'; }
int isalpha(int c) { return islower(c) || isupper(c); }
int isalnum(int c) { return isalpha(c) || isdigit(c); }
int isxdigit(int c) { return isdigit(c) || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F'); }
int isspace(int c) { return c == ' ' || (c >= 9 && c <= 13); }
int isprint(int c) { return c >= 32 && c < 127; }
int isgraph(int c) { return c > 32 && c < 127; }
int ispunct(int c) { return isgraph(c) && !isalnum(c); }
int iscntrl(int c) { return (c >= 0 && c < 32) || c == 127; }
int isascii(int c) { return c >= 0 && c < 128; }
int tolower(int c) { return isupper(c) ? c + 32 : c; }
int toupper(int c) { return islower(c) ? c - 32 : c; }

int ffs(int x)                                   /* place of the lowest bit from 1, 0 if there is none */
{
  int n = 1;
  if (x == 0) return 0;
  while (!(x & 1)) x = (unsigned)x >> 1, n++;
  return n;
}
