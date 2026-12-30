#include <stdio.h>
#include <complex.h>
typedef struct {int i; long double x;} pair;
typedef struct {long double x;} single;
long double half(int i, long double x, double d, long double y) { printf("%d %d %g %Lg\n", i, x > 1, d, y); fflush(stdout); return x/2; }
long double complex turn(long double complex z) { return z*I; }
pair next(pair p, long double x) { p.i++; p.x += x; return p; }
single one(single s) { s.x *= 2; return s; }
signed char low(int i) { return i; }
short cut(int i) { return i; }
long double many(int a, int b, int c, int d, int e, int f, int g, long double x) { return x + g; }
long double f_half(int i, long double x, double d, long double y);
long double complex f_turn(long double complex z);
single f_one(single s);
long double f_many(int a, int b, int c, int d, int e, int f, int g, long double x);
void back(void) {
  long double x = 1 + 0x1p-63L; long double complex z = f_turn(1 + 2*I); single s = {3};
  printf("back %d", f_half(7, x, 1.5, 8)*2 == x);
  printf(" %Lg %Lg", creall(z), cimagl(z));
  printf(" %Lg %Lg\n", f_one(s).x, f_many(1, 2, 3, 4, 5, 6, 7, 0.5L)); fflush(stdout); }
