#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <stdarg.h>
#include <setjmp.h>
struct bits { unsigned a:3; int b:5; unsigned c:24; unsigned long d:40; int e:1; };
struct point { int x, y; };
struct big { char name[20]; struct point p[3]; double w; };
union u { int i; float f; unsigned char c[8]; };
enum color { red, green = 5, blue };
static struct big table[] = { { "one", { {1,2}, {3,4} }, 1.5 }, { .w = 2.5, .p[1] = { 7, 8 }, .name = "two" }, { "three", 1, 2, 3, 4, 5, 6, 3.5 } };
static const char *names[] = { [2] = "c", [0] = "a", "b", };
char text[] = "abc" "def";
int matrix[][3] = { 1, 2, 3, 4, 5, 6, 7 };
int (*ops[3])(int, int);
extern int later; int *plater = &later; int later = 77;
static int add(int a, int b) { return a + b; }
static int sub(a, b) int a, b; { return a - b; }
static struct big change(struct big b, int n) { b.p[0].x += n; b.w *= 2; return b; }
static struct point mk(int x, int y) { struct point p; p.x = x; p.y = y; return p; }
static double sum(int n, ...) { va_list l; double s = 0; va_start(l, n); while (n--) { s += va_arg(l, double); s += va_arg(l, int); } va_end(l); return s; }
static int sw(int x) { int r = 0; switch (x) { case 1: r += 1; case 2: r += 2; break; case -5: return 99; default: r = 50; case 1000: r++; } return r; }
static int sideeffects; static int f(int x) { sideeffects = sideeffects * 10 + x; return x; }
static jmp_buf jb; static void thrower(int n) { if (n == 0) longjmp(jb, 42); thrower(n - 1); }
int main(void) {
  struct bits b = { 5, -3, 0xabcdef, 0x123456789aUL, -1 }; union u u; int i, j; struct big g;
  printf("%d %d %x %lx %d %d\n", b.a, b.b, b.c, (unsigned long)b.d, b.e, (int)sizeof b);
  b.a += 6; b.b--; b.c <<= 4; b.d = b.d * 3; printf("%d %d %x %lx %d\n", b.a, b.b, b.c, (unsigned long)b.d, b.a++);
  for (i = 0; i < 3; i++) printf("%s %d %d %d %d %g\n", table[i].name, table[i].p[0].x, table[i].p[0].y, table[i].p[1].x, table[i].p[1].y, table[i].w);
  printf("%s%s%s %d %d %d\n", names[0], names[1], names[2], (int)(sizeof names / sizeof *names), (int)sizeof text, (int)(sizeof matrix / sizeof matrix[0]));
  printf("%d %d\n", *plater, matrix[2][0]);
  ops[0] = add; ops[1] = &sub; ops[2] = ops[0]; printf("%d %d %d\n", ops[0](3, 4), (*ops[1])(3, 4), (**ops[2])(5, 6));
  g = change(table[0], 10); printf("%s %d %g %d %d\n", g.name, g.p[0].x, g.w, table[0].p[0].x, change(g, 5).p[0].x);
  printf("%d\n", mk(3, 4).y + mk(5, 6).x);
  printf("%g\n", sum(3, 1.5, 2, 2.5f, 3, 1e3, 4));
  for (i = -6; i < 4; i++) printf("%d ", sw(i)); printf("%d\n", sw(1000));
  u.f = 1.5f; printf("%x %d\n", u.i, u.c[3]);
  printf("%d %d %d\n", red, green, blue);
  { unsigned char c = 250; signed char s = 127; unsigned short h = 65535; c += 10; s++; h++; printf("%d %d %d\n", c, s, h); }
  { int a = -7; unsigned ua = -7; printf("%d %d %d %u %u %d\n", a / 2, a % 2, a >> 1, ua / 2, ua >> 1, a < 5u); }
  { long l = 1L << 40; int t = l; char c = 300; printf("%ld %d %d %d\n", l, t, c, (int)(char)200); }
  { double d = -3.99; float q = 0.1f; printf("%d %u %ld %.10f %d\n", (int)d, (unsigned)3e9, (long)1e18, q, q == 0.1); }
  { unsigned long m = ~0UL; double d = m; printf("%g %lu %f\n", d, (unsigned long)1.5e19, (double)(1UL << 63)); }
  printf("%d %d\n", f(1) && f(0) || f(3), (f(4), f(5))); printf("%d\n", sideeffects);
  i = 0; j = i++; printf("%d %d\n", i, j);
  { int k = 0; again: if (k < 5) { k++; if (k == 3) goto again; printf("%d", k); goto again; } printf("\n"); }
  for (i = 0; i < 10; i++) { if (i == 2) continue; if (i == 6) break; do { j = i; } while (0); switch (i) { case 3: continue; } printf("%d ", j); } printf("\n");
  if ((i = setjmp(jb)) == 0) thrower(5); else printf("caught %d\n", i);
  { char loc[] = { 'x', 'y', 0 }; char pad[10] = "hi"; struct point ps[] = { {1}, {2, 3} }; int un = sizeof ps / sizeof *ps; printf("%s %s %d %d %d %d\n", loc, pad, pad[9], ps[0].y, ps[1].y, un); }
  { char *p = text; p += 2; printf("%c %c %ld %d\n", *p++, *p, (long)(p - text), p > text); printf("%c\n", 2[text]); }
  { int x = 5; x <<= 2; x |= 3; x ^= 1; x %= 7; x = -x; x = ~x; printf("%d %d\n", x, !x); }
  { static int count; int k; for (k = 0; k < 3; k++) { static int c2 = 10; count += c2++; } printf("%d\n", count); }
  { const char *s = i ? "yes" : 0; void *v = i ? (void *)s : 0; printf("%s %d\n", s, v == s); }
  { float fl = 3; double dd = fl++; fl /= 2; dd -= 0.5; printf("%g %g %d\n", fl, dd, (int)(fl * 100)); i = 7; i *= 1.5; printf("%d\n", i); }
  { long long ll = -9223372036854775807LL - 1; printf("%lld %llu\n", ll, 18446744073709551615ULL); printf("%d %d\n", 'a', '\377'); }
  { struct { int n; struct { int a, b; }; union { int q; char r; }; } an = { 1, { 2, 3 }, { 65 } }; printf("%d %d %c\n", an.a, an.b, an.r); }
  printf("%5d|%-5d|%05d|%+d|%x|%#x|%o|%#o|%5s|%-5s|%.2s|%c|%%|%p\n", 42, 42, 42, 42, 255, 255, 8, 8, "ab", "ab", "abcdef", 'z', (void *)16);
  printf("%f %e %g %G %.0f %.3e %10.2f|%-10.1f|%g %g %g\n", 1.0/3, 12345.678, 1e-5, 1e20, 2.5, 0.0, 3.14159, 2.25, 100000.0, 1000000.0, 0.0001);
  printf("%.17g %.17g %g %g %a\n", 0.1, 1e23, 5e-324, 1.7976931348623157e308, 1.5);
  printf("%.17g %.17g %.17g\n", strtod("0.1", 0), strtod("123456789012345678901234567890", 0), strtod("4.9e-324", 0));
  return 0; }
