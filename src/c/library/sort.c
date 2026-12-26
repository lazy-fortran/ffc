/* Sorts by merging (N1570, 7.22.5.2). Equal elements keep their order, so programs that depend on it write the same with every compiler and
   every C library that uses this file. */
#include <stdlib.h>
#include <string.h>

static void sort(char *list, char *work, size_t count, size_t bytes, int (*compare)(const void *, const void *))
{
  size_t half = count / 2, a = 0, b = half, to = 0;
  if (count < 2) return;
  sort(list, work, half, bytes, compare);
  sort(list + half * bytes, work, count - half, bytes, compare);
  memcpy(work, list, half * bytes);
  while (a < half)
    if (b < count && compare(list + b * bytes, work + a * bytes) < 0) memcpy(list + to++ * bytes, list + b++ * bytes, bytes);
    else memcpy(list + to++ * bytes, work + a++ * bytes, bytes);
}

void qsort(void *list, size_t count, size_t bytes, int (*compare)(const void *, const void *))
{
  char *work = malloc(count / 2 * bytes + 1);
  sort(list, work, count, bytes, compare);
  free(work);
}
