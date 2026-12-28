#include <stdio.h>
int a = 7, bb, c, d[3], large[2000]; struct {int e;} cc;
double plain_;
struct {int k[3];} __BLNK__;
void change(void) { printf("%d %d %d %d %d %d %g %d\n", a, bb, c, d[2], large[1999], cc.e, plain_, __BLNK__.k[2]); fflush(stdout);
  a++; bb++; c++; d[0] = 40; d[2]++; large[1999] = 9; cc.e++; plain_ *= 2; __BLNK__.k[2]=77;}
