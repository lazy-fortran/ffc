#include <stdio.h>
extern int a, bb, c, d[3], large[2000], cc;
extern double plain_;
void change(void) { printf("%d %d %d %d %d %d %g\n", a, bb, c, d[2], large[1999], cc, plain_); fflush(stdout);
  a++; bb++; c++; d[0] = 40; d[2]++; large[1999] = 9; cc++; plain_ *= 2; }
