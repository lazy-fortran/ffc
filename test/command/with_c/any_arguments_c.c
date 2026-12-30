#include <stdio.h>

void describe_(const char *kind, const void *value, const int *number, long kind_length, long length) {
  if (*kind == 't') printf("%.*s %d %ld\n", (int)length, (const char *)value, *number, kind_length);
  if (*kind == 'i') printf("%d %d %ld\n", *(const int *)value, *number, kind_length);
  if (*kind == 'a') printf("%d %d %ld\n", value != 0, *number, length);
}
