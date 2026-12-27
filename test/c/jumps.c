#include <stdio.h>
#include <setjmp.h>
static jmp_buf jb, outer;
static double half(double x) { return x / 2; }
static void thrower(int n) { if (n == 0) longjmp(jb, 42); thrower(n - 1); }
static int inner(int n) {                        /* its own place, and one of the caller behind it */
  jmp_buf here;
  volatile int count = 0;
  int value = setjmp(here);
  count++;
  if (value < n) longjmp(here, value + 1);
  if (n > 3) longjmp(outer, count);
  return count;
}
static int nested(int n) { return inner(n) + 100; }
int main(void) {
  volatile int i, k, sum = 0;
  if ((i = setjmp(jb)) == 0) thrower(5); else printf("caught %d\n", i);
  for (k = 0; k < 6; k++) {                      /* in a loop, jumped to again after the block has ended */
    if (k & 1) { if (setjmp(jb) == 0) { sum += 10; if (k == 3) thrower(2); } else sum += 1000; }
    switch (setjmp(outer)) {
    case 0: printf("nested %d\n", nested(k)); break;
    default: printf("out of %d\n", k); continue;
    }
    sum += k;
  }
  printf("%d\n", sum);
  k = 0;
  while (setjmp(jb) < 3) if (++k < 9) longjmp(jb, k);
  printf("%d %g\n", k, half(3));
  if (!setjmp(jb)) longjmp(jb, 0);
  printf("end\n");
  return 0; }
