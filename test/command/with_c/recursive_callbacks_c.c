#include <stdio.h>

typedef double (*term)(double, int, int, int, int, int, int, int, int, int);

static term kept[8];

void keep(int place, term f) { kept[place] = f; }

/* calls the innermost first: each must still see the variables of its own host */
void call_kept(int n) {
    for (int i = 0; i < n; i++) printf("host %d gives %.1f\n", i, kept[i](1.5, 2, 3, 4, 5, 6, 7, 8, 9, 10));
    fflush(stdout);
}

double call_once(term f) { return f(0.5, 1, 1, 1, 1, 1, 1, 1, 1, 1); }
