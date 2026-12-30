#include <complex.h>
#include <stdint.h>
#include <stdio.h>
typedef struct { float x, y; } two_floats;
typedef struct { float x[3]; } three_floats;
typedef struct { double x, y; } pair;
typedef struct { pair a, b; } four_doubles;
typedef struct { float x; int i; double y; } mixed;
typedef struct { long i[3]; float x; } large;
typedef struct { int8_t a, b, c; } small;
long many_in_c(int a, int b, int c, int d, int e, int f, int g, int h, int8_t i, int16_t j, int k, int16_t l, long m) {
  return a + 2*b + 3*c + 4*d + 5*e + 6*f + 7*g + 8*h + 9*i + 10*j + 11*k + 12*l + 13*m; }
double reals_in_c(float a, double b, float c, double d, float e, double f, float g, double h, float i, double j, float k, int n) {
  return a + 2*b + 3*c + 4*d + 5*e + 6*f + 7*g + 8*h + 9*i + 10*j + 11*k + 12*n; }
three_floats groups_in_c(two_floats a, three_floats b, four_doubles c, mixed d, three_floats e, large f, int8_t n) {
  three_floats r = {{a.x + 10*a.y + b.x[0] + b.x[1] + b.x[2], c.a.x + c.b.y + d.y + d.i, e.x[0] + 3*e.x[2] + f.i[2] + f.x + n}};
  f.i[0] = 0; return r; }
large whole_in_c(long a, small s, long b, mixed m, small t, long c) {
  large r = {{a + s.a, b + s.c + m.i, c + t.b}, m.x}; return r; }
four_doubles quadruple_in_c(four_doubles a, float complex z, double complex w) {
  four_doubles r = {{a.b.y, crealf(z)}, {cimag(w), a.a.x + cimagf(z)}}; return r; }
two_floats pair_in_c(int8_t i, float complex z) { two_floats r = {cimagf(z), crealf(z) + i}; return r; }
int16_t letters_in_c(char a, char b, char c, char d, char e, char f, char g, char h, char i, char j, char k) {
  return -(a + b + c + d + e + f + g + h + 2*i + 3*j + 5*k); }
void call_all(long (*f1)(int, int, int, int, int, int, int, int, int8_t, int16_t, int, int16_t, long),
              double (*f2)(float, double, float, double, float, double, float, double, float, double, float, int),
              three_floats (*f3)(two_floats, three_floats, four_doubles, mixed, three_floats, large, int8_t),
              large (*f4)(long, small, long, mixed, small, long), four_doubles (*f5)(four_doubles, float complex, double complex),
              two_floats (*f6)(int8_t, float complex), int16_t (*f7)(char, char, char, char, char, char, char, char, char, char, char)) {
  printf("C %ld\n", f1(1, 2, 3, 4, 5, 6, 7, 8, -9, 10, 11, -12, 13));
  printf("C %g\n", f2(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12));
  two_floats a = {1, 2}; three_floats b = {{3, 4, 5}}, e = {{7, 8, 9}}; four_doubles c = {{1, 2}, {3, 4}}; mixed d = {1.5f, 6, 2.5};
  large f = {{7, 8, 9}, 1.5f};
  three_floats t = f3(a, b, c, d, e, f, -3); printf("C %g %g %g %ld\n", t.x[0], t.x[1], t.x[2], f.i[0]);
  small s = {2, 3, 4}, u = {-8, -9, -10}; mixed m = {0.5f, 6, 7};
  large l = f4(1, s, 5, m, u, 11); printf("C %ld %ld %ld %g\n", l.i[0], l.i[1], l.i[2], l.x);
  four_doubles q = f5(c, 5 + 6*I, 7 + 8*I); printf("C %g %g %g %g\n", q.a.x, q.a.y, q.b.x, q.b.y);
  two_floats p = f6(-4, 1.5f + 2.5f*I); printf("C %g %g\n", p.x, p.y);
  printf("C %d\n", f7('a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j', 'k'));
  fflush(stdout); }
