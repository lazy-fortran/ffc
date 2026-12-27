#include <stdio.h>
#include <math.h>
int main(void) {
  static const double points[] = { 0, 0.3, -0.7, 0.99, 1.5, -2.6, 9.4, -31, 700.25, 1e5 };
  double x, whole;
  int i;
  for (i = 0; i < sizeof points / sizeof *points; i++) {
    x = points[i];
    printf("%g: %.13g %.13g %.13g %.13g\n", x, sin(x), cos(x), tan(x), atan(x));
    printf("  %.13g %.13g %.13g\n", atan2(x, 0.4), atan2(x, -0.4), tanh(x));
    if (fabs(x) < 1) printf("  %.13g %.13g\n", asin(x), acos(x));
    if (x > 0) printf("  %.13g %.13g\n", log2(x), log10(x));
    if (fabs(x) < 700) printf("  %.13g %.13g\n", sinh(x), cosh(x));
    x = modf(x, &whole);
    printf("  %.13g %.13g\n", x, whole);
  }
  printf("%g %g %g %.17g\n", log2(1024), log10(1000), log2(0.125), log10(1e22));
  return 0;
}
