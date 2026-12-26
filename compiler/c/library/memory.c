/* Memory (N1570, 7.22.3). Each piece has 16 bytes in front of it with its size, a power of two or three quarters of one. Free pieces of a
   size form a list. */
#include <stdlib.h>
#include <string.h>
#include "files.h"

#define PART (1L << 20)
static void **free_list[128];
static char *next, *end;

static int size_class(size_t bytes)              /* 2 classes for each power of two from 32 */
{
  int class = 0;
  size_t size = 32;
  while (size < bytes) {
    if (size + size / 2 >= bytes) return class + 1;
    size *= 2;
    class += 2;
  }
  return class;
}

static size_t class_size(int class)
{
  size_t size = 32UL << (class / 2);
  return class % 2 ? size + size / 2 : size;
}

void *malloc(size_t bytes)
{
  int class = size_class(bytes);
  size_t size = class_size(class) + 16;
  char *piece = (char *)free_list[class];
  if (piece) {
    free_list[class] = *(void ***)piece;
    return piece;
  }
  if (size > (size_t)(end - next)) {
    size_t part = size > PART ? size : PART;
    char *new = _ffc_get_memory(part);
    if (size > PART) {
      *(long *)new = class;
      return new + 16;
    }
    next = new;
    end = new + part;
  }
  piece = next;
  next += size;
  *(long *)piece = class;
  return piece + 16;
}

void free(void *old)
{
  long class;
  if (!old) return;
  class = ((long *)old)[-2];
  *(void ***)old = free_list[class];
  free_list[class] = old;
}

void *calloc(size_t count, size_t bytes)
{
  void *new = malloc(count * bytes);
  return memset(new, 0, count * bytes);
}

void *realloc(void *old, size_t bytes)
{
  size_t size;
  void *new;
  if (!old) return malloc(bytes);
  size = class_size(((long *)old)[-2]);
  if (bytes <= size && (size <= 32 || bytes > size / 2)) return old;
  new = malloc(bytes);
  memcpy(new, old, bytes < size ? bytes : size);
  free(old);
  return new;
}

/* Sorts by merging, so equal elements keep their order */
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

void *bsearch(const void *key, const void *list, size_t count, size_t bytes, int (*compare)(const void *, const void *))
{
  size_t low = 0, high = count, middle;
  int order;
  while (low < high) {
    middle = (low + high) / 2;
    order = compare(key, (const char *)list + middle * bytes);
    if (order == 0) return (char *)list + middle * bytes;
    if (order < 0) high = middle; else low = middle + 1;
  }
  return 0;
}
