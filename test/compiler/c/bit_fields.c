#include <stdio.h>
struct b { unsigned s:1, t:31, w:32; unsigned long l:33, m:3; int i:4; enum { A, B, C } e:2; _Bool q:1; } x = { 1, 2, 3, 4, 5, -6, 2, 1 };
int main(void) {
  unsigned long u = x.s << 31; printf("%lx %d %d %d %d\n", u, x.s - 2 < 0, x.t - 3 < 0, x.w - 4 < 0, x.m - 6 < 0);
  printf("%d %d %d %d %d\n", x.i, x.e, x.q, (x.s = 3) - 2 < 0, x.i < 0u);
  x.q = 8; x.i = 9; x.e++; x.m += 9; printf("%d %d %d %d %lx\n", x.q, x.i, x.e, x.m, (unsigned long)x.l);
  return x.t; }
