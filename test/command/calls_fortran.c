#include <stdio.h>

void add_(const int *n, const double *x, double *sum);
double twice_as_much_(const double *x);
void show_(const char *text, const int *n, long length);

int main(void) {
  int n = 2;
  double x = 1.5, sum;
  add_(&n, &x, &sum);
  show_("from C", &n, 6);
  return sum == 3.5 && twice_as_much_(&x) == 3.0 ? 0 : 1;
}
