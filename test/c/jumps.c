#include <stdio.h>
#include <setjmp.h>
static jmp_buf jb;
static void thrower(int n) { if (n == 0) longjmp(jb, 42); thrower(n - 1); }
int main(void) {
  int i;
  if ((i = setjmp(jb)) == 0) thrower(5); else printf("caught %d\n", i);
  return 0; }
