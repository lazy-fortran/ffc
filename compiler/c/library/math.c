/* The few functions for real numbers that compilers and small programs need. pow is exact for small integer powers and otherwise
   good to about 1e-15 of its value. */
#include <math.h>

union real {
  double value;
  unsigned long bits;
};

double fabs(double x) { return x < 0 ? -x : x == 0 ? 0 : x; }

double floor(double x)
{
  double whole;
  if (!(fabs(x) < 4503599627370496.0) || x == 0) return x;
  whole = (long)x;
  if (whole > x) return whole - 1;
  return whole == 0 && x < 0 ? -0.0 : whole;
}

double ceil(double x) { return -floor(-x); }

double frexp(double x, int *n)
{
  union real r;
  int exponent;
  r.value = x;
  exponent = r.bits >> 52 & 2047;
  *n = 0;
  if (x == 0 || exponent == 2047) return x;
  if (exponent == 0) {
    r.value = x * 18014398509481984.0;           /* 2^54 */
    exponent = (int)(r.bits >> 52 & 2047) - 54;
  }
  *n = exponent - 1022;
  r.bits = (r.bits & ~(2047UL << 52)) | 1022UL << 52;
  return r.value;
}

double ldexp(double x, int n)
{
  union real r;
  if (n > 2200) n = 2200;
  if (n < -2200) n = -2200;
  for (; n > 1000; n -= 1000) x *= 1.0715086071862673e301;           /* 2^1000 */
  if (n < -1000) {                               /* one step only may round */
    int m;
    x = frexp(x, &m);
    n += m;
    if (n < -1080) return x * 0;
    if (n < -1000) {
      r.bits = (unsigned long)(1023 + n + 500) << 52;
      x *= r.value;
      r.bits = (unsigned long)(1023 - 500) << 52;
      return x * r.value;
    }
  }
  r.bits = (unsigned long)(1023 + n) << 52;
  return x * r.value;
}

double fmod(double x, double y)
{
  double a = fabs(x), b = fabs(y), part;
  int n, m;
  if (!(b > 0) || a - a != 0) return (x * y) / (x * y);
  if (b - b != 0) return x;
  frexp(b, &m);
  while (a >= b) {
    frexp(a, &n);
    part = ldexp(b, n - m);
    if (part > a) part = ldexp(b, n - m - 1);
    a -= part;
  }
  return x < 0 ? -a : a;
}

double sqrt(double x)
{
  double r, old;
  int n;
  if (!(x > 0) || x - x != 0) return x < 0 ? (x - x) / (x - x) : x;
  frexp(x, &n);
  r = ldexp(1, (n + 1) / 2);
  do {
    old = r;
    r = (r + x / r) / 2;
  } while (r < old);
  return old;
}

static double logarithm(double x)                /* natural */
{
  double term, square, sum = 0;
  int n, k;
  x = frexp(x, &n);
  if (x < 0.70710678118654752) x *= 2, n--;
  x = (x - 1) / (x + 1);
  square = x * x;
  for (term = x, k = 1; k < 40; k += 2, term *= square) sum += term / k;
  return 2 * sum + n * 0.69314718055994531;
}

static double exponential(double x)
{
  double term = 1, sum = 1;
  int n, k;
  if (x > 710) return HUGE_VAL;
  if (x < -750) return 0;
  n = floor(x / 0.69314718055994531 + 0.5);
  x = x - n * 0.693145751953125 - n * 1.4286068203094173e-06;
  for (k = 1; k < 20; k++) sum += term *= x / k;
  return ldexp(sum, n);
}

double pow(double x, double y)
{
  double r = 1, base = x;
  long n;
  if (y == 0 || x == 1) return 1;
  if (floor(y) == y && fabs(y) < 1024) {
    for (n = fabs(y); n; n >>= 1, base *= base) if (n & 1) r *= base;
    return y < 0 ? 1 / r : r;
  }
  if (x == 0) return y > 0 ? 0 : HUGE_VAL;
  if (x < 0) {
    if (floor(y) != y) return (x - x) / (x - x);
    r = exponential(y * logarithm(-x));
    return fmod(y, 2) == 0 ? r : -r;
  }
  return exponential(y * logarithm(x));
}
